r"""在已有线性算子上注册权重侧低秩增量与显式合并。

因子与基础矩阵保持独立参数坐标，有效矩阵继续交给原线性算子执行。
"""

import copy
import math
import torch
from torch import nn
from torch.nn.utils import parametrize

from ..core._execution import clear_execution_caches


class LowRankWeight(nn.Module):
    r"""添加低秩增量，各显式输出组共享输入基。

    数学定义为

    $$
    \begin{gathered}
    W_{\rm eff}=W_{\rm base}+sBA,\qquad A\in\mathbb R^{r\times I},\quad B\in\mathbb R^{O\times r}
    \end{gathered}
    $$

    Args:
        input_size (int): 矩阵输入宽度 I。
        output_shape (typing.Sequence[int]): 输出与组轴，例如 (F,O)。
        rank (int): 正因子宽度 R。
        batch_shape (typing.Sequence[int]): 独立因子批次轴，例如角动量 (L+1,)。
        scale (float): 缩并后应用的精确 Python 乘数。
        contraction (str): output_first 或 input_first 张量执行。
        dtype (torch.dtype | None): 因子精度。
        device (torch.device | str | int | None): 因子设备。

    Shape: 形状
        基础矩阵 (*batch,*output_shape,I) 生成相同形状的有效权重。
        A 为 (*batch,R,I)，B 为 (*batch,prod(output_shape),R)，特征组及 Wu/Wv
        输出共享 A 所声明的输入基。
    """

    def __init__(
        self,
        input_size,
        output_shape,
        rank,
        *,
        batch_shape=(),
        scale=1.0,
        contraction="output_first",
        dtype=None,
        device=None,
    ):
        super().__init__()
        if not output_shape or any(
            isinstance(v, bool) or not isinstance(v, int) or v < 1
            for v in (input_size, rank, *output_shape, *batch_shape)
        ):
            raise ValueError("Low-rank dimensions must be positive integers")
        if not math.isfinite(scale) or contraction not in (
            "input_first",
            "output_first",
        ):
            raise ValueError("Invalid low-rank scale/contraction")
        self.input_size, self.output_shape, self.rank = (
            input_size,
            tuple(output_shape),
            rank,
        )
        self.batch_shape, self.scale, self.contraction = (
            tuple(batch_shape),
            float(scale),
            contraction,
        )
        self.A = nn.Parameter(
            torch.empty(*batch_shape, rank, input_size, dtype=dtype, device=device)
        )
        self.B = nn.Parameter(
            torch.zeros(
                *batch_shape, math.prod(output_shape), rank, dtype=dtype, device=device
            )
        )
        nn.init.normal_(self.A, std=rank**-0.5)

    def delta(self):
        r"""按声明因子收缩返回缩放增量。

        Returns:
            torch.Tensor: (*batch_shape,*output_shape,input_size) 的 s*B@A。
        """
        if self.contraction == "input_first":
            value = torch.einsum("...ri,...or->...io", self.A, self.B).transpose(-1, -2)
        else:
            value = torch.einsum("...or,...ri->...oi", self.B, self.A)
        return (value * self.scale).reshape(
            *self.batch_shape, *self.output_shape, self.input_size
        )

    def forward(self, base):
        r"""将低秩增量加入注册的基础矩阵。

        Args:
            base (torch.Tensor): 精确匹配 (*batch_shape,*output_shape,input_size) 的权重。

        Returns:
            torch.Tensor: 同形状的有效矩阵，保留基础与因子各自的梯度连接。
        """
        if base.shape != self.batch_shape + self.output_shape + (self.input_size,):
            raise ValueError("Low-rank base weight axes differ")
        return base + self.delta()


def low_rank_adapter(module, name):
    r"""从公开参数名解析单个低秩参数化。

    Args:
        module (torch.nn.Module): 参数持有模块，也可为 ParameterList。
        name (str): 公开参数名，支持 ParameterList 的数字成员。

    Returns:
        LowRankWeight | None: 已注册适配器，未参数化时为 None。

    Raises:
        ValueError: 存在其他参数化或参数化堆叠。
    """
    if not parametrize.is_parametrized(module, name):
        return None
    stack = module.parametrizations[name]
    if len(stack) != 1 or not isinstance(stack[0], LowRankWeight):
        raise ValueError("Expected exactly one low-rank weight parametrization")
    return stack[0]


def parametrize_low_rank(
    module,
    name,
    *,
    input_size,
    output_shape,
    rank,
    batch_shape=(),
    scale=1.0,
    contraction="output_first",
    freeze_base=True,
):
    r"""安装显式适配器，微调范围由调用方声明。

    数学定义为

    $$
    \begin{gathered}
    W=W_0+sBA
    \end{gathered}
    $$

    Args:
        module (torch.nn.Module): 参数持有模块。
        name (str): 公开参数名。
        input_size (int): 输入宽度 I。
        output_shape (typing.Sequence[int]): 输出与组轴。
        rank (int): 适配器秩 R。
        batch_shape (typing.Sequence[int]): 独立因子批次轴。
        scale (float): Python 增量乘数。
        contraction (str): 显式因子执行顺序。
        freeze_base (bool): 是否冻结原始矩阵。

    Returns:
        LowRankWeight: 已安装的低秩参数化，保留其他参数的训练标志。
    """
    if parametrize.is_parametrized(module, name):
        raise ValueError("Parameter already has a parametrization")
    base = getattr(module, name)
    if not isinstance(base, nn.Parameter):
        raise ValueError("Low-rank parametrization requires a registered Parameter")
    if base.shape != tuple(batch_shape) + tuple(output_shape) + (input_size,):
        raise ValueError("Low-rank base weight axes differ")
    adapter = LowRankWeight(
        input_size,
        output_shape,
        rank,
        batch_shape=batch_shape,
        scale=scale,
        contraction=contraction,
        dtype=base.dtype,
        device=base.device,
    )
    if freeze_base:
        base.requires_grad_(False)
    parametrize.register_parametrization(module, name, adapter)
    return adapter


def merge_low_rank(module, *, inplace=False, trainable=None):
    r"""将有效矩阵折入原生副本或指定模块树。

    数学定义为

    $$
    \begin{gathered}
    W_{\rm merged}\leftarrow W_0+sBA
    \end{gathered}
    $$

    Args:
        module (torch.nn.Module): 包含低秩参数化的原生模块树。
        inplace (bool): 是否原地修改指定树，否则深拷贝。
        trainable (bool | None): 合并矩阵的可选 requires_grad，None 保留原基础
            标志，其余参数保持原设置。

    Returns:
        torch.nn.Module: 已合并并使执行缓存失效的原生模块树。

    Note: 说明
        合并是数值导出操作，会改变参数坐标，因此优化器状态及合并前转换报告
        需要重建。共享基础权重使用不同适配器时生成独立合并权重，完整共享的
        基础、因子及配置保留一个 Parameter。未适配基础权重的普通别名保留原值。
    """
    if not isinstance(inplace, bool) or (
        trainable is not None and not isinstance(trainable, bool)
    ):
        raise TypeError("Expected bool inplace and bool-or-None trainable")
    result = module if inplace else copy.deepcopy(module)
    entries, snapshots = [], {}
    for child in result.modules():
        if parametrize.is_parametrized(child):
            for name in child.parametrizations:
                adapter = low_rank_adapter(child, name)
                if adapter is None:
                    continue
                original = child.parametrizations[name].original
                key = (
                    id(original),
                    id(adapter.A),
                    id(adapter.B),
                    adapter.input_size,
                    adapter.output_shape,
                    adapter.batch_shape,
                    adapter.rank,
                    adapter.scale,
                    adapter.contraction,
                )
                if key not in snapshots:
                    weight = getattr(child, name).detach().clone()
                    if not torch.isfinite(weight).all():
                        raise ValueError("Cannot merge nonfinite effective weights")
                    snapshots[key] = (
                        weight,
                        original.requires_grad if trainable is None else trainable,
                    )
                entries.append((child, name, key))
    parameters = {}
    for child, name, key in entries:
        # PyTorch deepcopy retains the generated parametrized class object.
        # remove_parametrizations deletes a property from that class, so first
        # isolate it to avoid breaking the original or another copied model.
        cls = type(child)
        namespace = {
            key: value
            for key, value in vars(cls).items()
            if key not in ("__dict__", "__weakref__")
        }
        child.__class__ = type(cls.__name__, cls.__bases__, namespace)
        # Keeping the parametrized value mutates the registered original in
        # place, contaminating other owners that share only the base matrix.
        # Restore that original first, then install the pre-merge snapshot.
        parametrize.remove_parametrizations(child, name, leave_parametrized=False)
        if key not in parameters:
            weight, requires_grad = snapshots[key]
            parameters[key] = nn.Parameter(weight, requires_grad=requires_grad)
        setattr(child, name, parameters[key])
    clear_execution_caches(result)
    return result
