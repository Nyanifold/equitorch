r"""使用共享专家混合与线性内核的UMA MoLE 组合。"""

from dataclasses import dataclass
from contextlib import contextmanager
import torch

from ...experts import (
    ExpertLinear,
    ExpertSO2Linear,
    ExpertCoefficientNorm,
    SegmentPartition,
)


@dataclass
class MOLEGlobals:
    r"""UMA 普通投影与 SO(2) 投影共享的当前路由上下文。

    数学定义为

    $$
    \begin{gathered}
    \mathcal R=(A,\{n_b\}_{b=1}^B,o),\quad A\in\mathbb R^{B\times P},\quad g_b=\sum_{q<b}n_q
    \end{gathered}
    $$

    $g_b$ 是系统段在完整行域中的起点，$o$ 是当前块的全域起点。
    系统段与当前块相交后，端点减 $o$ 得到块内坐标。

    Args:
        expert_mixing_coefficients: 逐系统系数 (B,P)。
        mole_sizes: 连续行数张量或准备后的元组，包含零大小系统。
        ac_start_idx: 当前检查点块的行偏移。

    Note: 说明
        该框架上下文属于运行数据。共享 ExpertLinear 与 ExpertSO2Linear 接收
        显式系数和计划。
    """

    expert_mixing_coefficients: torch.Tensor | None
    mole_sizes: torch.Tensor | tuple[int, ...] | None
    ac_start_idx: int = 0

    def __deepcopy__(self, memo):
        copied = type(self)(None, None)
        memo[id(self)] = copied
        return copied

    def partition(self, rows):
        r"""在张量执行前解析当前输入块的精确划分。"""
        if self.expert_mixing_coefficients is None or self.mole_sizes is None:
            raise ValueError("MoLE coefficients and system sizes must be set")
        return SegmentPartition.from_sizes(
            self.mole_sizes, start=self.ac_start_idx, rows=rows
        )


@dataclass(frozen=True)
class MOLERouting:
    r"""保存一次前向的当前路由值与不可变行计数。

    数学定义为

    $$
    \begin{gathered}
    W_b=\sum_pA_{bp}W_p,\qquad n_b=|\{i:b(i)=b\}|
    \end{gathered}
    $$

    Args:
        context: 当前投影模块读取的共享运行上下文。
        coefficients: 保留自动微分连接的逐系统系数张量。
        sizes: 分块执行前冻结的连续行计数。
    """

    context: MOLEGlobals
    coefficients: torch.Tensor
    sizes: tuple[int, ...]


def capture_mole_routing(module):
    r"""在分块调度前捕获各唯一专家上下文。

    Args:
        module (torch.nn.Module): 包含UMA 专家投影的原生组合。

    Returns:
        tuple[MOLERouting, ...]: 本次前向专属的路由绑定，普通模块返回空元组。
    """
    bindings, seen = [], set()
    for child in module.modules():
        if isinstance(child, (MOLE, MOLEDGL, MOLE_SO2Linear)):
            context = child.global_mole_tensors
            if id(context) in seen:
                continue
            seen.add(id(context))
            if context.expert_mixing_coefficients is None or context.mole_sizes is None:
                raise ValueError("MoLE routing must be prepared before chunk execution")
            sizes = context.mole_sizes
            if isinstance(sizes, torch.Tensor):
                sizes = sizes.tolist()
            bindings.append(MOLERouting(context, context.expert_mixing_coefficients, tuple(sizes)))
    return tuple(bindings)


@contextmanager
def mole_routing_scope(bindings, *, start):
    r"""绑定当前块捕获的路由，退出时恢复调用方状态。

    Args:
        bindings (typing.Sequence[MOLERouting]): capture_mole_routing 生成的本次前向绑定。
        start (int): 本次前向声明边划分内的行偏移。

    Yields:
        None: 检查点提前停止或发生异常时同样恢复状态。
    """
    previous = []
    try:
        for binding in bindings:
            context = binding.context
            previous.append((context, context.expert_mixing_coefficients,
                             context.mole_sizes, context.ac_start_idx))
            context.expert_mixing_coefficients = binding.coefficients
            context.mole_sizes = binding.sizes
            context.ac_start_idx = start
        yield
    finally:
        for context, coefficients, sizes, offset in reversed(previous):
            context.expert_mixing_coefficients = coefficients
            context.mole_sizes = sizes
            context.ac_start_idx = offset


def norm_str_to_fn(mode):
    r"""将实际 UMA 路由公式解析为共享标量模块。"""
    modes = {"softmax": "softmax_floor", "pnorm": "absolute_l1"}
    if mode not in modes:
        raise ValueError("Unknown UMA expert normalization")
    return ExpertCoefficientNorm(modes[mode])


class MOLE(ExpertLinear):
    r"""使用框架路由上下文的UMA F.linear 专家层。

    数学定义为

    $$
    \begin{gathered}
    y_n=\left(\sum_pa_{b(n),p}W_p\right)x_n+b
    \end{gathered}
    $$

    Args:
        num_experts (int): 专家数量 P。
        in_features (int): 标量输入宽度 I。
        out_features (int): 标量输出宽度 O。
        global_mole_tensors (MOLEGlobals): 显式模型运行上下文。
        bias (bool): 共享输出偏置。

    Shape: 形状
        (N,...,I) 映射至 (N,...,O)，系统路由仅作用于 N 轴。
    """

    def __init__(
        self, num_experts, in_features, out_features, global_mole_tensors, bias
    ):
        super().__init__(
            num_experts, in_features, out_features, bias=bias, execution="linear"
        )
        self.global_mole_tensors = global_mole_tensors

    def forward(self, x):
        r"""执行共享混合与分段 F.linear 组合。"""
        context = self.global_mole_tensors
        return super().forward(
            x, context.expert_mixing_coefficients, context.partition(x.shape[0])
        )

    def merged_linear_layer(self, *, system):
        r"""导出显式选择的系统，参数坐标转为合并后矩阵。"""
        return super().merged_linear_layer(
            self.global_mole_tensors.expert_mixing_coefficients, system=system
        )


class MOLEDGL(ExpertLinear):
    r"""通过共享运算应用输入优先的 UMA 混合矩阵。

    数学定义为

    $$
    \begin{gathered}
    y_n=x_n\left(\sum_pa_{b(n),p}W_p\right)^{\mathsf T}+b
    \end{gathered}
    $$

    Args:
        num_experts (int): 专家数量 P。
        in_features (int): 标量输入宽度 I。
        out_features (int): 标量输出宽度 O。
        global_mole_tensors (MOLEGlobals): 当前逐系统运行上下文。
        bias (bool): 矩阵应用后添加的共享偏置。

    Shape: 形状
        (N,I) 或 (N,D,I) 映射为相应 O 宽度输出。原始 fairchem_cpp 是单独
        验证可用性的可选后端，当前来源 DGL 运算缺少激活分块偏移契约。
    """

    def __init__(
        self, num_experts, in_features, out_features, global_mole_tensors, bias
    ):
        super().__init__(
            num_experts, in_features, out_features, bias=bias, execution="matmul"
        )
        self.global_mole_tensors = global_mole_tensors

    def forward(self, x):
        r"""按声明行路由应用输入优先矩阵与共享偏置。"""
        if x.ndim not in (2, 3) or self.global_mole_tensors.ac_start_idx != 0:
            raise ValueError("DGL MoLE requires rank 2/3 input and a zero chunk offset")
        context = self.global_mole_tensors
        return super().forward(
            x, context.expert_mixing_coefficients, context.partition(x.shape[0])
        )


class MOLE_SO2Linear(ExpertSO2Linear):
    r"""使用共享专家 SO2Linear 的UMA 局部投影。

    数学定义为

    $$
    \begin{gathered}
    \widetilde y_n^{(m)}=\left(\sum_pa_{b(n),p}W_p^{(m)}\right)\widetilde x_n^{(m)}
    \end{gathered}
    $$

    Args:
        num_experts (int): 专家数量 P。
        irreps_in (equitorch.irreps.SO2RealIrreps | equitorch.irreps.ChanneledIrreps | str | tuple): 显式输入表示与通道。
        irreps_out (equitorch.irreps.SO2RealIrreps | equitorch.irreps.ChanneledIrreps | str | tuple): 显式输出表示与通道。
        global_mole_tensors (MOLEGlobals): 当前模型路由上下文。
        mixing (str): complex 或结构受约束的 real SO(2) 权重。

    Shape: 形状
        采用 SO2Linear 声明的存储，系统路由作用于首轴，混合专家矩阵按系统共享。
    """

    def __init__(
        self, num_experts, irreps_in, irreps_out, global_mole_tensors, mixing="complex"
    ):
        super().__init__(irreps_in, irreps_out, num_experts, mixing=mixing)
        if len(self.linear.weight_shapes) != 1:
            raise ValueError(
                "UMA local expert projection requires one explicit frequency"
            )
        shape = next(iter(self.linear.weight_shapes.values()))
        self.expert_weights = torch.nn.Parameter(
            self.expert_weights.detach().reshape(num_experts, *shape)
        )
        self.global_mole_tensors = global_mole_tensors

    def forward(self, x):
        r"""使用逐系统混合权重应用既有 SO(2) 原语。"""
        context = self.global_mole_tensors
        return super().forward(
            x, context.expert_mixing_coefficients, context.partition(x.shape[0])
        )


__all__ = [
    "MOLE", "MOLEDGL", "MOLE_SO2Linear", "MOLEGlobals", "MOLERouting",
    "capture_mole_routing", "mole_routing_scope", "norm_str_to_fn",
]
