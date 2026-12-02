r"""UMA 的归一化距离包络、Gaussian展开与标量径向网络。

来源为 fairchem/core/models/uma/nn/radial.py，使用共享PolynomialCutoff、
Gaussian内核和包含标量LayerNorm的径向MLP。
"""

from __future__ import annotations


import torch
import torch.nn as nn

from ...mlp import radial_mlp

from ....core.radial_functions import gaussian

from ....core.radials import PolynomialCutoff


class PolynomialEnvelope(torch.nn.Module):
    r"""在归一化距离上求平滑多项式包络。

    $$
     \begin{aligned}
     c(u)&=1-\tfrac12(p+1)(p+2)u^p+p(p+2)u^{p+1}
              -\tfrac12p(p+1)u^{p+2},\quad u<1,\\
     c(u)&=0,\quad u\ge1.
     \end{aligned}
    $$

    Args:
        exponent (int): 多项式阶参数p，物理距离在调用前除以截断半径。

    Shape:
        标量张量输入与同形输出，内部复用PolynomialCutoff(r_max=1)。
    """

    def __init__(self, exponent: int = 5) -> None:
        super().__init__()
        assert exponent > 0
        self.p: float = float(exponent)
        self.a: float = -(self.p + 1) * (self.p + 2) / 2
        self.b: float = self.p * (self.p + 2)
        self.c: float = -self.p * (self.p + 1) / 2
        self.cutoff = PolynomialCutoff(r_max=1.0, p=int(exponent))

    def forward(self, d_scaled: torch.Tensor) -> torch.Tensor:
        return self.cutoff(d_scaled)

    def extra_repr(self) -> str:
        return f"exponent={int(self.p)}"


class GaussianSmearing(torch.nn.Module):
    r"""用固定等距中心和来源宽度系数展开距离。

    $$
     B_n(r)=\exp[a(r-\mu_n)^2],\qquad
     a=-\frac{1}{2[\beta(\mu_1-\mu_0)]^2}.
    $$

    Args:
        start (float): 最小中心。
        stop (float): 最大中心。
        num_gaussians (int): 中心数，间距计算需要至少两个中心。
        basis_width_scalar (float): 宽度系数β。

    Shape:
        输入展平为E个标量，输出(E,num_gaussians)。中心为非持久缓冲区，
        指数系数为Python标量，构造精度由实际来源状态确定。
    """

    def __init__(
        self,
        start: float = -5.0,
        stop: float = 5.0,
        num_gaussians: int = 50,
        basis_width_scalar: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_output = num_gaussians
        self.start = start
        self.stop = stop
        self.basis_width_scalar = basis_width_scalar
        offset = torch.linspace(start, stop, num_gaussians)
        spacing = (basis_width_scalar * (offset[1] - offset[0])).item()
        self.coeff = -0.5 / spacing**2
        self.register_buffer("offset", offset, persistent=False)

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        return gaussian(
            dist.reshape(-1, 1), self.offset.reshape(1, -1), coefficient=self.coeff
        )

    def extra_repr(self) -> str:
        return (
            f"start={self.start}, stop={self.stop}, "
            f"num_gaussians={self.num_output}, "
            f"basis_width_scalar={self.basis_width_scalar}"
        )


class RadialMLP(nn.Module):
    r"""由共享线性、标量LayerNorm及SiLU构造径向网络。

    $$
     h_{k+1}=\operatorname{SiLU}(\operatorname{LayerNorm}(W_kh_k+b_k)),
     \qquad y=W_Kh_K+b_K.
    $$

    Args:
        channels_list (typing.Sequence[int]): 含输入与输出的正整数宽度。

    Shape:
        (...,channels_list[0])映射至(...,channels_list[-1])，隐藏层均为
        Linear/LayerNorm/SiLU，末层为线性，参数注册在net子模块。
    """

    def __init__(self, channels_list) -> None:
        super().__init__()
        self.net = radial_mlp(channels_list)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs)

    def extra_repr(self) -> str:
        return f"channels={list(self.net)}"
