"""共享径向基与截断函数组合。"""

import torch
from torch import nn

from ..core.radial_functions import gaussian


class GaussianSmearing(nn.Module):
    r"""将展平的标量输入展开到固定均匀高斯中心。

    $$
     B_n(r)=\exp[a(r-\mu_n)^2],\qquad
     a=-\frac{1}{2[s(\mu_1-\mu_0)]^2}.
    $$

    中心 mu_n 在 start 与 stop 之间均匀分布，s 为 basis_width_scalar。

    Args:
        start (float): 首个中心。
        stop (float): 最后一个中心，须与 start 不同。
        num_gaussians (int): 中心数量，至少为二。
        basis_width_scalar (float): 相对中心间距的非零宽度系数。

    Shape:
        输入任意形状，输出 (input.numel(),num_gaussians)。

    Note:
        offset 为持久缓冲区。指数系数由构造精度下的中心间距计算并保存为
        Python 数值。调用方负责保证中心数量和非零宽度满足定义域。
    """

    def __init__(self, start=-5.0, stop=5.0, num_gaussians=50, basis_width_scalar=1.0):
        super().__init__()
        self.num_output = num_gaussians
        offset = torch.linspace(start, stop, num_gaussians)
        self.coeff = -0.5 / (basis_width_scalar * (offset[1] - offset[0])).item() ** 2
        self.register_buffer("offset", offset)

    def forward(self, dist):
        r"""计算展平输入在固定中心上的高斯值。

        Args:
            dist (torch.Tensor): 标量输入。

        Returns:
            torch.Tensor: 形状 (dist.numel(),num_gaussians) 的高斯编码。
        """
        return gaussian(dist.reshape(-1, 1), self.offset.reshape(1, -1), coefficient=self.coeff)


class RadialFeatures(nn.Module):
    r"""将标量径向展开与标量截断相乘。

    数学定义为

    $$
    \begin{gathered}
    R_n(r)=B_n(r)f_{\rm cutoff}(r)
    \end{gathered}
    $$

    Args:
        basis (torch.nn.Module): 将标量输入映射为末尾基函数轴的径向基模块。
        cutoff (torch.nn.Module): 输出与输入同形状的标量截断。

    Shape: 形状
        距离 (...) 生成特征 (...,K)。长度为一的输入轴保留，来源格式的末尾
        单轴由调用方显式移除。
    """

    def __init__(self, basis, cutoff):
        super().__init__()
        self.basis, self.cutoff = basis, cutoff

    def forward(self, distances):
        r"""返回径向基值与标量包络的乘积。"""
        return self.basis(distances) * self.cutoff(distances).unsqueeze(-1)
