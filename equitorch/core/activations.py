r"""不变标量门、逐元素标量激活与配对非线性。

Gate 将同一不变门值广播到不可约表示的全部分量。ScalarActivation、
SwiGLU 与 PairProduct 直接作用于标量张量，各自声明形状和固定缩放。
"""

from __future__ import annotations


import torch
import torch.nn as nn

from ._gating import multiply_by_copy, gate_copy_groups

from ..irreps.o3 import Irreps
from ..irreps.channeled import ChanneledIrreps
from ..irreps.blocks import IrrepsLayout


# ---------------------------------------------------------------------------
# C10 Gate
# ---------------------------------------------------------------------------


class Gate(nn.Module):
    r"""用不变标量门缩放每个表示副本。

    门值采用 O(3) 偶标量 `0e` 或 SO(3) 标量。奇标量特征也可接受门控。
    该模块只执行门控乘法。

    数学定义为

    $$
    \begin{gathered}
    y_{a m c}=x_{a m c}\,\phi(g_{q(a),c})
    \end{gathered}
    $$

    q(a) 是副本到标量共享组的映射。未指定激活时 phi 为恒等函数。门值是偶标量或 SO(3) 标量。

    Args:
        act_gates (typing.Callable | None): 标量激活函数，None 表示直接使用门值。
        irreps_gated: 普通 Irreps 声明扁平存储 `(...,D)`，ChanneledIrreps
            声明显式通道存储 `(...,D,C)`。基础副本数和通道数在构造时固定。
        gate_groups (typing.Sequence[int] | None): 每个表示副本对应的可选标量共享组。
            组号为连续非负整数，融合分量索引使共享同一标量的全部分量只归约一次。
        accumulation (str): wide 使用 scatter_add 归约展开的门值，input 保留
            index_add 在 fp16/bf16 重复索引上的舍入行为，并采用可变换的线性导数规则。
        channel_shared (bool): 所有声明特征通道共享同一个标量，门保留长度为一的
            通道轴。只有一个共享组时直接广播相乘，标量梯度归约一次。

    Attributes:
        num_gates: 标量共享组数，默认为基础副本数。两种存储的门尾部形状分别为
            `(num_gates,)` 和 `(num_gates,C)`。channel_shared=True 时
            显式通道门尾部为 `(num_gates,1)`。
        layout: 公开的构造期块布局计划。
    """

    def __init__(
        self,
        act_gates,
        irreps_gated: Irreps | ChanneledIrreps,
        *,
        gate_groups=None,
        accumulation="wide",
        channel_shared=False,
    ):
        super().__init__()
        if accumulation not in ("wide", "input"):
            raise ValueError("Gate accumulation must be wide or input")
        self.accumulation = accumulation
        if not isinstance(channel_shared, bool):
            raise ValueError("Channel sharing must be bool")
        self.channel_shared = channel_shared
        self.layout = IrrepsLayout(irreps_gated)
        if channel_shared and not self.layout.channeled:
            raise ValueError("Channel sharing requires explicit channel storage")
        self.irreps_gated = self.layout.irreps
        self.irreps_out = self.irreps_gated
        self.gate_groups = gate_copy_groups(self.layout.num_copies, gate_groups)
        self.num_gates = max(self.gate_groups) + 1 if self.gate_groups else 0
        self.act_gates = act_gates

        indices = [self.gate_groups[copy] for copy in self.layout.component_copies]
        self.register_buffer(
            "gate_indices", torch.tensor(indices, dtype=torch.long), persistent=False
        )

    def forward(self, gated: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
        r"""在严格匹配的批次轴和通道轴上应用不变标量门。

        Args:
            gated: 使用 irreps_gated 声明存储的特征。
            gates: 每个共享组及通道上的不变标量。channel_shared=True 时通道轴长度为一。

        Returns:
            与 gated 形状相同的门控特征。

        Raises:
            ValueError: 特征、门、批次或通道维度不匹配。
        """
        self.layout.validate(gated)
        channeled = self.layout.channeled
        axis = -2 if channeled else -1
        expected = list(gated.shape)
        expected[axis] = self.num_gates
        if self.channel_shared:
            expected[-1] = 1
        if tuple(gates.shape) != tuple(expected):
            raise ValueError(
                f"gates must have shape {tuple(expected)}, got {tuple(gates.shape)}"
            )
        values = gates if self.act_gates is None else self.act_gates(gates)
        if self.channel_shared and self.num_gates == 1:
            return gated * values
        return multiply_by_copy(
            gated,
            values,
            self.gate_indices,
            channeled=channeled,
            accumulation=self.accumulation,
        )

    def extra_repr(self) -> str:
        r"""返回声明的表示与存储摘要。"""
        return f"{self.num_gates} gates, gated={self.irreps_gated}"


class ScalarActivation(nn.Module):
    r"""对 l=0 标量特征逐元素应用激活函数（C12）。

    数学定义为

    $$
    \begin{gathered}
    y=s\,\phi(x)
    \end{gathered}
    $$

    Args:
        activation: 激活函数，例如 nn.SiLU 或 nn.GELU。
        scale: 保留声明归一化规则的固定标量乘数。

    Shape: 形状
        输入与输出形状均为 `(...,dim)`。
    """

    def __init__(self, activation: nn.Module, *, scale: float = 1.0):
        super().__init__()
        self.activation = activation
        self.scale = float(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r"""对标量特征逐元素应用激活函数。"""
        return self.activation(x) * self.scale

    def extra_repr(self) -> str:
        r"""返回标量激活模块摘要。"""
        return str(self.activation)


class SwiGLU(nn.Module):
    r"""计算 SwiGLU 激活 `SwiGLU(x)=SiLU(x_A)⊙x_B`。

    沿最后一维将输入均分为两半。

    数学定义为

    $$
    \begin{gathered}
    y=s\,\operatorname{SiLU}(x_A)\odot x_B,\qquad\operatorname{SiLU}(u)=u\sigma(u)
    \end{gathered}
    $$

    Args:
        scale: 固定 SiLU 乘数，在与另一半输入相乘前应用。

    Shape: 形状
        输入 `(...,2*dim)`，输出 `(...,dim)`。
    """

    def __init__(self, *, scale: float = 1.0):
        super().__init__()
        self.scale = float(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r"""拆分标量通道并计算 SiLU(a)*scale*b。"""
        if x.ndim == 0 or x.shape[-1] % 2:
            raise ValueError("SwiGLU requires an even final scalar channel count")
        a, b = x.chunk(2, dim=-1)
        return (torch.nn.functional.silu(a) * self.scale) * b


class PairProduct(nn.Module):
    r"""将输入两半的对应标量通道相乘。

    数学定义为

    $$
    \begin{gathered}
    y=x_A\odot x_B
    \end{gathered}
    $$

    Shape: 形状
        输入 `(...,2*C)`，输出 `(...,C)`，计算两组标量之间的双线性乘积。
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r"""将偶数个标量通道均分成两半并对应相乘。"""
        if x.ndim == 0 or x.shape[-1] % 2:
            raise ValueError("PairProduct requires an even final scalar channel count")
        left, right = x.chunk(2, dim=-1)
        return left * right
