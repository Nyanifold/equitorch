"""逐副本双输入不变内积与归一化自收缩。"""

import math

import torch
from torch import nn

from ..irreps.blocks import IrrepsLayout
from ..irreps.channeled import ChanneledIrreps
from ..irreps.o3 import Irreps


class _TensorDotBase(nn.Module):
    r"""对每个副本的表示分量执行共享平方缩并。
    """

    def __init__(self, irreps_in, divided):
        super().__init__()
        self.layout = IrrepsLayout(irreps_in)
        self.irreps_in = self.layout.irreps
        self.C = self.layout.channels
        self.K = self.layout.num_copies
        self.divided = divided
        scalars = Irreps(
            [(self.K, (0, 1 if self.irreps_in.has_parity else None))] if self.K else []
        )
        self.irreps_out = (
            ChanneledIrreps(scalars, self.C) if self.layout.channeled else scalars
        )
        self.output_layout = IrrepsLayout(self.irreps_out)

    def forward(self, x):
        r"""沿m轴对每个副本自收缩，保留声明的通道与采样轴。

        Args:
            x (torch.Tensor): 普通(...,D)或显式通道(...,D,C)系数。

        Returns:
            torch.Tensor: 规范副本顺序的不变量(...,K)或(...,K,C)。
            TensorNorm将每个平方和除以sqrt(2l+1)。
        """
        return self._contract(x, x)

    def _contract(self, x, y):
        self.layout.validate(x)
        self.layout.validate(y)
        value = x if self.layout.channeled else x.unsqueeze(-1)
        other = y if self.layout.channeled else y.unsqueeze(-1)
        product = value * other
        parts = []
        for block in self.layout.blocks:
            d, mu = block.irrep.dim, block.multiplicity
            features = product[..., block.start : block.stop, :].reshape(
                *product.shape[:-2], d, mu, self.C
            )
            contracted = features.sum(dim=-3)
            if self.divided:
                contracted = contracted / math.sqrt(d)
            parts.append(contracted)
        result = torch.cat(parts, dim=-2) if parts else product
        return result if self.layout.channeled else result.squeeze(-1)

    def extra_repr(self):
        r"""返回表示与不变输出副本数的摘要。
        """
        return f"{self.irreps_in} -> {self.K} scalars | C={self.C} | divided={self.divided}"


class TensorDot(_TensorDotBase):
    r"""计算两个输入之间逐表示副本、逐通道的实内积。

    不变内积为 $z_{i,c}=\sum_m x_{i,m,c}y_{i,m,c}$。两个输入使用同一表示
    和存储声明，副本与通道逐一配对。自内积显式传入 `dot(x, x)`。

    数学定义为

    $$
    \begin{gathered}
    z_{ac}=\sum_mx_{amc}y_{amc}
    \end{gathered}
    $$

    Args:
        irreps_in (Irreps | ChanneledIrreps | str | tuple): 普通表示声明 (...,D)，
            ChanneledIrreps 或 (irreps,C) 声明 (...,D,C)，包含 C=1。

    Shape: 形状
        两个 (...,D) 输入得到 (...,K)，或两个 (...,D,C) 输入得到 (...,K,C)。
        前导采样轴支持广播，K 为基础副本数之和。输出为 SO(3) 标量或 O(3) 偶标量。
    """

    def __init__(self, irreps_in):
        super().__init__(irreps_in, divided=False)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """按对应副本收缩两个输入的表示分量。

        Args:
            x: 按 irreps_in 声明存储的第一输入。
            y: 按相同声明存储的第二输入，前导采样轴与 x 可广播。

        Returns:
            逐副本、逐通道的实内积，采用 irreps_out 声明的存储。
        """
        return self._contract(x, y)


class TensorNorm(_TensorDotBase):
    r"""将各不变平方缩并结果除以 sqrt(2l+1)。

    计算 $z_{i,c}=\frac{\sum_m x_{i,m,c}^2}{\sqrt{2l_i+1}}$，即
    TensorDot(x,x)/sqrt(2l+1)。输入分量为独立单位高斯变量时，输出方差为 2。

    数学定义为

    $$
    \begin{gathered}
    z_{ac}=\frac{1}{\sqrt{2l_a+1}}\sum_mx_{amc}^2
    \end{gathered}
    $$

    Args:
        irreps_in (Irreps | ChanneledIrreps | str | tuple): 与 TensorDot 相同的普通或显式带通道表示。

    Shape: 形状
        (...,D) 映射为 (...,K)，或 (...,D,C) 映射为 (...,K,C)，K 为基础副本数之和。
        各输出均为 O(3) 偶标量或无宇称标签的 SO(3) 标量。
    """

    def __init__(self, irreps_in):
        super().__init__(irreps_in, divided=True)
