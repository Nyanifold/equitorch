"""eSEN 径向基的共享原语组合。"""

import math
import torch
from torch import nn
from ....core.radials import RadialBasis, PolynomialCutoff
from ....core.radial_functions import gaussian
from ..fairchem.radial import GaussianSmearing as SharedGaussianSmearing


class GaussianSmearing(SharedGaussianSmearing):
    r"""持久保存来源Gaussian中心与Python精度指数系数。

    数学定义为

    $$
    \begin{gathered}
    B_n(r)=\exp[a(r-\mu_n)^2]
    \end{gathered}
    $$

    Args:
        start (float): 最小中心。
        stop (float): 最大中心。
        num_gaussians (int): 中心数。
        basis_width_scalar (float): 来源宽度比例。
    """

    def __init__(self, start, stop, num_gaussians, basis_width_scalar):
        super().__init__(start, stop, num_gaussians, basis_width_scalar)
        self._non_persistent_buffers_set.discard("offset")

    @property
    def coeff(self):
        """返回与来源Python标量相同的固定系数。"""
        return self.coefficient.item()

    @coeff.setter
    def coeff(self, value):
        if "coefficient" not in self._buffers:
            self.register_buffer(
                "coefficient", torch.tensor(value, dtype=torch.float64)
            )
        else:
            self.coefficient = torch.tensor(
                value, dtype=torch.float64, device=self.coefficient.device
            )

    def _apply(self, function, recurse=True):
        coefficient = self.coefficient
        super()._apply(function, recurse=recurse)
        self.coefficient = coefficient.to(
            device=self.offset.device, dtype=torch.float64
        )
        return self

    def forward(self, distance):
        """核函数读取当前持久常量，保留dtype迁移后的来源精度。"""
        return gaussian(
            distance.reshape(-1, 1),
            self.offset.reshape(1, -1),
            coefficient=self.coefficient,
        )


class EnvelopedBesselBasis(nn.Module):
    r"""无量纲可训练频率的 Bessel 与平滑包络组合。

    数学定义为

    $$
    \begin{gathered}
    R_n(r)=f_{\rm envelope}(r)\sqrt{2/r_c^3}
        \frac{\sin(\omega_n r/r_c)}{r/r_c}
    \end{gathered}
    $$

    Args:
        num_radial (int): 径向基数。
        cutoff (float): 物理截断半径。

    Shape:
        正距离 (E,) 映射为 (E,num_radial)。频率与 r/r_c 均为无量纲坐标。
    """

    def __init__(self, num_radial, cutoff):
        super().__init__()
        self.num_radial, self.cutoff = num_radial, float(cutoff)
        self.rbf = RadialBasis(
            num_radial,
            r_cut=1.0,
            kind="bessel_sin",
            trainable=True,
            input_scale=1 / cutoff,
            amplitude=math.sqrt(2 / cutoff**3),
            zero_policy="undefined",
        )
        # 原始实现的频率初值始终使用FP32，后续显式dtype迁移遵循nn.Module。
        self.rbf.frequencies = nn.Parameter(
            torch.arange(1, num_radial + 1, dtype=torch.float32) * math.pi
        )
        self.envelope = PolynomialCutoff(cutoff, p=5)

    def forward(self, distance):
        """保留径向基自带包络，与消息输出包络分别计算。"""
        return self.rbf(distance) * self.envelope(distance).unsqueeze(-1)
