r"""EquiformerV2 带输入仿射、可学习中心及宽度的Gaussian基。
"""

from __future__ import annotations

import torch


from ....core.radial_functions import gaussian


class GaussianRadialBasisLayer(torch.nn.Module):
    r"""在归一化距离上学习Gaussian中心、宽度和输入仿射。

    $$
     B_n(r)=\frac{\exp[-(ar/r_c+b-\mu_n)^2/(2s_n^2)]}
     {\sqrt{2\cdot3.14159}\,s_n},\qquad s_n=|\sigma_n|+10^{-5}.
    $$

    Args:
        num_basis (int): 输出基函数数K。
        cutoff (float): 距离归一化半径r_c。

    Shape:
        dist(E,)映射为(E,K)。mean/std为(1,K)参数，weight/bias为(1,1)参数。
    """

    def __init__(self, num_basis, cutoff):
        super().__init__()
        self.num_basis = num_basis
        self.cutoff = cutoff + 0.0
        self.mean = torch.nn.Parameter(torch.zeros(1, self.num_basis))
        self.std = torch.nn.Parameter(torch.zeros(1, self.num_basis))
        self.weight = torch.nn.Parameter(torch.ones(1, 1))
        self.bias = torch.nn.Parameter(torch.zeros(1, 1))

        self.std_init_max = 1.0
        self.std_init_min = 1.0 / self.num_basis
        self.mean_init_max = 1.0
        self.mean_init_min = 0
        torch.nn.init.uniform_(self.mean, self.mean_init_min, self.mean_init_max)
        torch.nn.init.uniform_(self.std, self.std_init_min, self.std_init_max)
        torch.nn.init.constant_(self.weight, 1)
        torch.nn.init.constant_(self.bias, 0)

    def forward(self, dist, node_atom=None, edge_src=None, edge_dst=None):
        x = dist / self.cutoff
        x = x.unsqueeze(-1)
        x = self.weight * x + self.bias
        x = x.expand(-1, self.num_basis)
        mean = self.mean
        std = self.std.abs() + 1e-5
        x = gaussian(x, mean, widths=std, normalization=(2 * 3.14159) ** 0.5)
        return x

    def extra_repr(self):
        return (
            f"mean_init_max={self.mean_init_max}, "
            f"mean_init_min={self.mean_init_min}, "
            f"std_init_max={self.std_init_max}, "
            f"std_init_min={self.std_init_min}"
        )
