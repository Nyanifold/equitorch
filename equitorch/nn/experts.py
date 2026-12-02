"""共享稠密专家混合与显式连续系统执行计划。"""

from dataclasses import dataclass
import copy
import math

import torch
from torch import nn
from torch.nn.utils import parametrize
from torch.nn import functional as F

from ..core._execution import clear_execution_caches
from ..core.o2.linear import SO2Linear
from ..core.scalar_functions import scalar_linear
from .scalar_network import ScalarAffine


class _WeightView(nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.shape = tuple(shape)

    def forward(self, value):
        return value.reshape(self.shape)


class ExpertCoefficientNorm(nn.Module):
    r"""按显式公式归一化不变路由对数权重。

    数学定义为

    $$
    \begin{gathered}
    a_{bp}=\begin{cases}\operatorname{softmax}_p(z_b)+0.005,&\mathrm{softmax\_floor},\\ \dfrac{|z_{bp}|+2/B}{\sum_q(|z_{bq}|+2/B)},&\mathrm{absolute\_l1}.\end{cases}
    \end{gathered}
    $$

    B 为传入 logits 的系统数，P 为专家数。

    Args:
        mode (str): softmax_floor 在 softmax 后加 0.005 并保留原和；absolute_l1
            对 abs(logits)+2/B 作 L1 归一化，B 为系统行数。

    Shape: 形状
        (B,P) 对数权重映射为 (B,P) 系数，absolute_l1 的偏移由系统数 B 决定。
    """

    def __init__(self, mode):
        super().__init__()
        if mode not in ("softmax_floor", "absolute_l1"):
            raise ValueError("Unknown expert coefficient normalization")
        self.mode = mode

    def forward(self, logits):
        r"""按输入计算精度返回系数。"""
        if logits.ndim != 2 or logits.shape[0] < 1 or logits.shape[1] < 1:
            raise ValueError("Router logits require positive (B,P) dimensions")
        if self.mode == "softmax_floor":
            return torch.softmax(logits, dim=1) + 0.005
        return F.normalize(logits.abs() + 2 / logits.shape[0], p=1.0, dim=1)


@dataclass(frozen=True)
class SegmentPartition:
    r"""用于系统共享参数与检查点分块的不可变行切片。

    数学定义为

    $$
    \begin{gathered}
    \mathcal S=\{(b,s_b,t_b)\},\qquad [s_b,t_b)\subseteq[0,N),\quad\bigcup_b[s_b,t_b)=[0,N)
    \end{gathered}
    $$

    Args:
        num_systems: 正整数系数行数，包含空系统，布尔和浮点值无效。
        num_rows: 当前输入块的非负整数行数。
        segments: 相对当前块的不可变整数 (system,start,stop) 元组序列。

    Note: 说明
        在编译张量计算之外使用 from_sizes 构造。计数显式描述连续系统顺序。
    """

    num_systems: int
    num_rows: int
    segments: tuple[tuple[int, int, int], ...]

    def __post_init__(self):
        if (
            any(
                isinstance(value, bool) or not isinstance(value, int)
                for value in (self.num_systems, self.num_rows)
            )
            or self.num_systems < 1
            or self.num_rows < 0
            or not isinstance(self.segments, tuple)
            or not self.segments
        ):
            raise ValueError("A partition requires systems and a complete row plan")
        cursor, last_system = 0, -1
        for segment in self.segments:
            if (
                not isinstance(segment, tuple)
                or len(segment) != 3
                or any(
                    isinstance(value, bool) or not isinstance(value, int)
                    for value in segment
                )
            ):
                raise ValueError("Partition slices must be immutable integer triples")
            system, start, stop = segment
            if (
                not last_system < system < self.num_systems
                or start != cursor
                or not start <= stop <= self.num_rows
            ):
                raise ValueError("Partition slices must cover rows in system order")
            cursor, last_system = stop, system
        if cursor != self.num_rows:
            raise ValueError("Partition does not cover the input rows")

    @classmethod
    def from_sizes(cls, sizes, *, start=0, rows=None):
        r"""计算连续系统行域与指定当前块的交集。

        Args:
            sizes (typing.Sequence[int] | torch.Tensor): 非空非负行数序列，Tensor 须为
                一维 INT32 或 INT64，并在构造时读取为 Python 值。
            start (int): 当前块在完整行域中的非负起点。
            rows (int | None): 块行数，None 使用起点之后的全部行。

        Returns:
            SegmentPartition: 相对当前块的切片，包含与块边界相交的零长度段。
        """
        if isinstance(sizes, torch.Tensor):
            if sizes.ndim != 1 or sizes.dtype not in (torch.int32, torch.int64):
                raise ValueError(
                    "System sizes must be a one-dimensional integer tensor"
                )
            sizes = sizes.tolist()
        sizes = tuple(sizes)
        if not sizes or any(
            isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in sizes
        ):
            raise ValueError(
                "System sizes must be nonnegative integers with at least one system"
            )
        rows = sum(sizes) - start if rows is None else rows
        if any(
            isinstance(n, bool) or not isinstance(n, int) or n < 0
            for n in (start, rows)
        ) or start + rows > sum(sizes):
            raise ValueError("Input chunk is outside the declared system partition")
        segments = []
        offset = 0
        for system, size in enumerate(sizes):
            lo, hi = max(start, offset), min(start + rows, offset + size)
            if lo <= hi:
                segments.append((system, lo - start, hi - start))
            offset += size
        return cls(len(sizes), rows, tuple(segments))


def mix_expert_weights(weights, coefficients):
    r"""按系统混合专家参数，并保留路由系数的导数。

    $$
     \Theta_b=\sum_pa_{bp}\Theta_p.
    $$

    Args:
        weights (torch.Tensor): 专家参数 (P,*parameter_shape)，至少二维。
        coefficients (torch.Tensor): 与参数收缩兼容的 (B,P) 不变系数。

    Returns:
        torch.Tensor: 混合参数 (B,*parameter_shape)。此阶段关闭参数设备类型的
            autocast，输入的设备和 dtype 兼容性由调用方保证。
    """
    if (
        weights.ndim < 2
        or coefficients.ndim != 2
        or weights.shape[0] != coefficients.shape[1]
    ):
        raise ValueError("Expert and coefficient axes differ")
    with torch.autocast(device_type=weights.device.type, enabled=False):
        return torch.einsum("e...,be->b...", weights, coefficients)


class ExpertLinear(nn.Module):
    r"""混合稠密专家矩阵，并对各连续行段应用对应矩阵。

    数学定义为

    $$
    \begin{gathered}
    W_b=\sum_p a_{bp}W_p,\qquad y_n=W_{b(n)}x_n+b_0
    \end{gathered}
    $$

    Args:
        num_experts (int): 专家数量 P。
        in_features (int): 输入标量宽度 I。
        out_features (int): 输出标量宽度 O。
        bias (bool): 独立于专家系数的共享输出偏置。
        execution (str): linear 在各段内使用带融合偏置的 F.linear，matmul 使用输出优先混合矩阵的转置，
            乘法后添加偏置。
        dtype (torch.dtype | None): 参数精度。
        device (torch.device | str | int | None): 参数设备。

    Shape: 形状
        输入 (N,...,I)、系数 (B,P) 及显式 SegmentPartition 生成 (N,...,O)。
        权重为 (P,O,I)，偏置为 (O,)，独立中间轴共享系统矩阵，系统行域由声明确定。
    """

    def __init__(
        self,
        num_experts,
        in_features,
        out_features,
        *,
        bias=True,
        execution="linear",
        dtype=None,
        device=None,
    ):
        super().__init__()
        if any(
            isinstance(n, bool) or not isinstance(n, int) or n < 1
            for n in (num_experts, in_features, out_features)
        ):
            raise ValueError("Expert matrix dimensions must be positive integers")
        if execution not in ("linear", "matmul"):
            raise ValueError("Unknown segmented matrix execution")
        self.num_experts, self.in_features, self.out_features = (
            num_experts,
            in_features,
            out_features,
        )
        self.execution = execution
        bound = math.sqrt(1 / in_features)
        self.weights = nn.Parameter(
            torch.empty(
                num_experts, out_features, in_features, dtype=dtype, device=device
            )
        )
        self.bias = (
            nn.Parameter(torch.empty(out_features, dtype=dtype, device=device))
            if bias
            else None
        )
        nn.init.uniform_(self.weights, -bound, bound)
        if self.bias is not None:
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x, coefficients, partition):
        r"""应用显式混合的系统矩阵，按系统共享存储。"""
        if (
            x.ndim < 2
            or x.shape[0] != partition.num_rows
            or x.shape[-1] != self.in_features
            or coefficients.shape != (partition.num_systems, self.num_experts)
        ):
            raise ValueError("Expert linear input/partition/coefficient axes differ")
        weights = mix_expert_weights(self.weights, coefficients)
        pieces = []
        for system, start, stop in partition.segments:
            value = x[start:stop]
            pieces.append(
                scalar_linear(value, weights[system], self.bias, execution="linear")
                if self.execution == "linear"
                else scalar_linear(value, weights[system], execution="matmul")
            )
        result = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=0)
        if self.execution == "matmul" and self.bias is not None:
            result = result + self.bias
        return result

    def merged_linear_layer(self, coefficients, *, system):
        r"""导出选定系统并保留实际矩阵与偏置执行规则。

        导出保留参数精度、设备与可训练性。参数空间变为合并后坐标，路由和专家轴
        的导数适用于合并前模型。多个系数行时须显式选择系统。linear 执行返回
        nn.Linear，matmul 执行返回含真实线性子层的共享 ScalarAffine，保留乘法后
        偏置精度。构造导出模块保留调用方 CPU 和设备随机状态。
        """
        if (
            coefficients.ndim != 2
            or isinstance(system, bool)
            or not isinstance(system, int)
            or not 0 <= system < coefficients.shape[0]
        ):
            raise ValueError("Select a valid coefficient system for merge")
        weight = mix_expert_weights(self.weights, coefficients)[system].detach()
        if not torch.isfinite(weight).all() or (
            self.bias is not None and not torch.isfinite(self.bias).all()
        ):
            raise ValueError("Cannot merge nonfinite expert weights or bias")
        devices = [self.weights.device.index] if self.weights.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            layer = (
                nn.Linear(
                    self.in_features,
                    self.out_features,
                    bias=self.bias is not None,
                    dtype=self.weights.dtype,
                    device=self.weights.device,
                )
                if self.execution == "linear"
                else ScalarAffine(
                    self.in_features,
                    self.out_features,
                    bias=self.bias is not None,
                    matrix_execution="matmul",
                    dtype=self.weights.dtype,
                    device=self.weights.device,
                )
            )
        owner = layer if self.execution == "linear" else layer.linear
        with torch.no_grad():
            owner.weight.copy_(weight)
            if self.bias is not None:
                owner.bias.copy_(self.bias)
        owner.weight.requires_grad_(self.weights.requires_grad)
        if self.bias is not None:
            owner.bias.requires_grad_(self.bias.requires_grad)
        layer.train(self.training)
        return layer


class ExpertSO2Linear(nn.Module):
    r"""混合专家扁平权重并逐系统切片应用共享 SO2Linear。

    数学定义为

    $$
    \begin{gathered}
    W_b^{(m)}=\sum_p a_{bp}W_p^{(m)},\qquad y_n=\operatorname{SO2Linear}(x_n;W_{b(n)})
    \end{gathered}
    $$

    Args:
        irreps_in (equitorch.irreps.SO2RealIrreps | equitorch.irreps.ChanneledIrreps | str | tuple): 显式输入表示与通道。
        irreps_out (equitorch.irreps.SO2RealIrreps | equitorch.irreps.ChanneledIrreps | str | tuple): 显式输出表示与通道。
        num_experts (int): 专家数量 P。
        mixing (str): complex 或结构受约束的 real SO(2) 矩阵。

    Shape: 形状
        输入遵循 SO2Linear，首批次轴为 N，系数 (B,P) 和 SegmentPartition
        选择共享矩阵。其余批次轴共享所属系统参数。
    """

    def __init__(self, irreps_in, irreps_out, num_experts, *, mixing="complex"):
        super().__init__()
        if (
            isinstance(num_experts, bool)
            or not isinstance(num_experts, int)
            or num_experts < 1
        ):
            raise ValueError("Expert count must be a positive integer")
        self.num_experts = num_experts
        self.linear = SO2Linear(
            irreps_in, irreps_out, bias=False, mixing=mixing, internal_weights=False
        )
        self.weight_numel = self.linear.weight_numel
        self.in_features, self.out_features = self.linear.C_in, self.linear.C_out
        self.expert_weights = nn.Parameter(torch.empty(num_experts, self.weight_numel))
        nn.init.normal_(self.expert_weights, 0.0, 1 / max(1, self.in_features))

    def forward(self, x, coefficients, partition):
        r"""对各路由段应用既有受约束 SO(2) 运算。"""
        if x.shape[0] != partition.num_rows or coefficients.shape != (
            partition.num_systems,
            self.num_experts,
        ):
            raise ValueError("SO2 expert input/partition/coefficient axes differ")
        weights = mix_expert_weights(self.expert_weights, coefficients).reshape(
            partition.num_systems, self.weight_numel
        )
        pieces = [
            self.linear(x[start:stop], weight=weights[system])
            for system, start, stop in partition.segments
        ]
        return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=0)

    def merged_linear_layer(self, coefficients, *, system):
        r"""将一个系统导出为持有内部权重的 SO2Linear。"""
        if (
            coefficients.ndim != 2
            or isinstance(system, bool)
            or not isinstance(system, int)
            or not 0 <= system < coefficients.shape[0]
        ):
            raise ValueError("Select a valid coefficient system for merge")
        weight = (
            mix_expert_weights(self.expert_weights, coefficients)[system]
            .reshape(self.weight_numel)
            .detach()
            .clone()
        )
        if not torch.isfinite(weight).all():
            raise ValueError("Cannot merge nonfinite expert weights")
        result = copy.deepcopy(self.linear)
        result.internal_weights = True
        result.weights = nn.Parameter(
            weight, requires_grad=self.expert_weights.requires_grad
        )
        result.train(self.training)
        return result


def merge_expert_layers(module, coefficients, *, system):
    r"""在模型副本中导出选定系统的全部稠密及 SO(2) 专家层。

    数学定义为

    $$
    \begin{gathered}
    W_{\rm merged}^{(k)}=\sum_pa_{b,p}W_p^{(k)}
    \end{gathered}
    $$

    Args:
        module (torch.nn.Module): 包含共享专家组合的原生模块树。
        coefficients (torch.Tensor): 显式不变系数矩阵 (B,P)。
        system (int): 显式选择的图系数行。

    Returns:
        torch.nn.Module: 使用 Linear、ScalarAffine 和 SO2Linear 的独立副本，
            保留模块及参数共享、精度、设备和合并坐标下的可训练性。
    """
    if (
        coefficients.ndim != 2
        or isinstance(system, bool)
        or not isinstance(system, int)
        or not 0 <= system < coefficients.shape[0]
    ):
        raise ValueError("Select a valid coefficient system for merge")
    if not torch.isfinite(coefficients).all():
        raise ValueError("Cannot merge nonfinite expert coefficients")
    states = list(module.parameters())
    devices = sorted({p.device.index for p in states if p.is_cuda})
    with torch.random.fork_rng(devices=devices):
        result = copy.deepcopy(module)
        modules, parameters = {}, {}

        def export(child):
            if id(child) in modules:
                return modules[id(child)]
            if isinstance(child, ExpertLinear):
                value = ExpertLinear.merged_linear_layer(
                    child, coefficients, system=system
                )
                owner = value if child.execution == "linear" else value.linear
                pairs = [(child.weights, owner, "weight")]
                if child.bias is not None:
                    pairs.append((child.bias, owner, "bias"))
            else:
                value = ExpertSO2Linear.merged_linear_layer(
                    child, coefficients, system=system
                )
                pairs = [(child.expert_weights, value, "weights")]
            for original, owner, name in pairs:
                if id(original) in parameters:
                    shared = parameters[id(original)]
                    if shared.shape == getattr(owner, name).shape:
                        setattr(owner, name, shared)
                    else:
                        # Dense matrices and SO2 flat weights may share one
                        # independent coordinate. A view parametrization keeps
                        # the actual Parameter tied across those storage plans.
                        shape = getattr(owner, name).shape
                        parametrize.register_parametrization(
                            owner, name, _WeightView(shape), unsafe=True
                        )
                        getattr(owner.parametrizations, name).original = shared
                else:
                    parameters[id(original)] = getattr(owner, name)
            modules[id(child)] = value
            return value

        if isinstance(result, (ExpertLinear, ExpertSO2Linear)):
            return export(result)
        for path, child in list(result.named_modules(remove_duplicate=False)):
            if isinstance(child, (ExpertLinear, ExpertSO2Linear)):
                result.set_submodule(path, export(child))
        clear_execution_caches(result)
    return result
