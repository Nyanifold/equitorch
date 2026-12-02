"""普通线性层与标量原语的共享组合。"""

import torch
from torch import nn

from ..core.activations import SwiGLU, PairProduct
from ..core.linears import PerIrrepLinear


class GroupedScalarLinear(nn.Module):
    r"""在显式特征组上应用独立标量线性矩阵。

    数学定义为

    $$
    \begin{gathered}
    y_{f,o}=\sum_i W_{f,o,i}x_{f,i}+b_{f,o}
    \end{gathered}
    $$

    Args:
        groups (int): 独立特征组数 F。
        in_features (int): 输入通道宽度。
        out_features (int): 输出通道宽度。
        bias (bool): 是否为每组每输出通道保存偏置。
        dtype (torch.dtype | None): 参数构造精度。
        trainable (bool): 参数可训练性。

    Shape:
        输入 (...,F,C_in)，输出 (...,F,C_out)。

    Note:
        组权重由本模块持有，矩阵计算复用平凡表示的共享线性层。
    """

    def __init__(
        self,
        groups,
        in_features,
        out_features,
        *,
        bias=True,
        dtype=None,
        trainable=True,
    ):
        super().__init__()
        import math

        if any(
            isinstance(n, bool) or not isinstance(n, int) or n < 1
            for n in (groups, in_features, out_features)
        ):
            raise ValueError("Group and feature widths must be positive integers")
        self.groups, self.in_features, self.out_features = (
            groups,
            in_features,
            out_features,
        )
        self.linear = PerIrrepLinear(
            f"{in_features}x0",
            f"{out_features}x0",
            bias=False,
            internal_weights=False,
            matrix_execution="einsum",
        )
        self.weight = nn.Parameter(
            torch.empty(groups, out_features, in_features, dtype=dtype),
            requires_grad=trainable,
        )
        nn.init.uniform_(
            self.weight, -1 / math.sqrt(in_features), 1 / math.sqrt(in_features)
        )
        self.bias = (
            nn.Parameter(
                torch.zeros(groups, out_features, dtype=dtype), requires_grad=trainable
            )
            if bias
            else None
        )

    def forward(self, x):
        r"""按显式组轴应用独立参数矩阵。
        """
        if x.shape[-2:] != (self.groups, self.in_features):
            raise ValueError("Grouped scalar input shape differs")
        result = self.linear(x, weight=self.weight.flatten(-2))
        return result if self.bias is None else result + self.bias


class TanhLimitedSiLU(nn.Module):
    r"""在显式阈值处将 SiLU 接到双曲正切延拓。

    $$
     f(x)=\begin{cases}x\sigma(x),&x<t,\\\tanh[a(x-t)]+b,&x\ge t.\end{cases}
    $$

    Args:
        threshold (float): 有限的标量接点 t。
        slope (float | None): 延拓系数 a，默认 SiLU 在 t 处的一阶导数。
        offset (float | None): 延拓偏移 b，默认 SiLU 在 t 处的值。

    Shape:
        输入输出均为 (...,C)，保留输入浮点精度。

    Note:
        默认 slope 和 offset 使接点为 C1 连续，两分支二阶导数可不同。
        显式参数须满足相同的值与一阶导数匹配条件，才具有这一连续性。
    """

    def __init__(self, threshold=3.0, *, slope=None, offset=None):
        super().__init__()
        import math

        if not math.isfinite(threshold):
            raise ValueError("SiLU join threshold must be finite")
        sigmoid = (
            1 / (1 + math.exp(-threshold))
            if threshold >= 0
            else math.exp(threshold) / (1 + math.exp(threshold))
        )
        self.threshold = float(threshold)
        self.slope = float(
            sigmoid + threshold * sigmoid * (1 - sigmoid) if slope is None else slope
        )
        self.offset = float(threshold * sigmoid if offset is None else offset)

    def forward(self, x):
        r"""按 x>=threshold 选择双曲正切分支，其余位置使用 SiLU。
        """
        return torch.where(
            x >= self.threshold,
            torch.tanh(self.slope * (x - self.threshold)) + self.offset,
            x * torch.sigmoid(x),
        )


class SmoothLeakyReLU(nn.Module):
    r"""按显式固定缩放计算平滑 LeakyReLU。

    数学定义为

    $$
    \begin{gathered}
    f(x)=s\left[\frac{1+\alpha}{2}x+\frac{1-\alpha}{2}x(2\sigma(x)-1)\right]
    \end{gathered}
    $$

    Args:
        negative_slope (float): 负侧渐近斜率。
        scale (float): 声明的固定归一化乘数。

    Shape:
        输入输出均为 (...,C) 标量特征。
    """

    def __init__(self, negative_slope: float = 0.2, *, scale: float = 1.0):
        super().__init__()
        self.negative_slope = float(negative_slope)
        self.scale = float(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r"""按固定的乘加顺序求值平滑激活。
        """
        a = ((1 + self.negative_slope) / 2) * x
        b = ((1 - self.negative_slope) / 2) * x * (2 * torch.sigmoid(x) - 1)
        return (a + b) * self.scale


class LinearSwiGLU(nn.Module):
    r"""组合标量 Linear 与共享 SwiGLU 原语。

    数学定义为

    $$
    \begin{gathered}
    (u,v)=Wx+b,\qquad y=s\,\operatorname{SiLU}(u)\odot v
    \end{gathered}
    $$

    Args:
        in_features: 输入标量通道数。
        out_features: 输出标量通道数。
        bias: 是否包含普通标量线性偏置。
        scale: 配对乘积前的固定 SiLU 乘数。

    Shape: 形状
        输入 (...,in_features)，输出 (...,out_features)。
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        scale: float = 1.0,
    ):
        super().__init__()
        self.linear = nn.Linear(in_features, 2 * out_features, bias=bias)
        self.act = SwiGLU(scale=scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r"""先投影标量特征，再应用配对非线性。"""
        return self.act(self.linear(x))


class LinearPairProduct(nn.Module):
    r"""组合标量线性与两半逐元素乘积。

    $$
     (u,v)=Wx+b,\qquad y=u\odot v.
    $$

    Args:
        in_features (int): 输入标量通道数。
        out_features (int): 输出标量通道数。
        bias (bool): 是否使用标量线性偏置。

    Shape:
        输入 (...,in_features)，输出 (...,out_features)。
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.linear = nn.Linear(in_features, 2 * out_features, bias=bias)
        self.act = PairProduct()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r"""线性投影后将两半对应标量通道相乘。

        Args:
            x (torch.Tensor): 不变标量特征。

        Returns:
            torch.Tensor: 配对乘积特征。
        """
        return self.act(self.linear(x))
