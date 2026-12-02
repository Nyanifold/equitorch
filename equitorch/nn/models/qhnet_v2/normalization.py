"""QHNetV2 式 (9) 的逐频率模长归一化。"""

import math
import torch
from torch import nn

from ....irreps import SO2RealIrreps, IrrepsLayout
from ...scalar_network import ScalarLayerNorm


class SO2MagnitudeNorm(nn.Module):
    r"""按 QHNetV2 模长统计定义逐频率的局部归一化。

    对 m>0 的每个二维副本先取平滑模长，沿该频率的 multiplicity 做标量
    LayerNorm，再按原向量分量回写。m=0 使用带符号的标量 LayerNorm。

    数学定义为

    $$
     \begin{aligned}
     \rho_a&=\sqrt{x_{cos,a}^2+x_{sin,a}^2+\epsilon_{norm}^2},\\
     y_{\alpha,a}&=x_{\alpha,a}\operatorname{LayerNorm}(\rho)_a/\rho_a\quad(m>0),\\
     y^{(0)}&=\operatorname{LayerNorm}(x^{(0)}).
     \end{aligned}
    $$

    每频率使用独立的带仿射 ScalarLayerNorm。归一化模长可为负，输出向量
    按实际缩放改变符号。零向量回写为零，导数遵循平滑公式。

    Args:
        irreps (SO2RealIrreps | str): 普通扁平表示，各频率 multiplicity 可独立。
        epsilon_norm (float): 有限正模长平滑常数。
        epsilon_var (float): 有限正标量方差稳定常数。

    Shape:
        普通特征 (...,D) 输入与同形状输出。
    """

    def __init__(self, irreps, epsilon_norm=1e-6, epsilon_var=1e-5):
        super().__init__()
        if any(
            not math.isfinite(eps) or eps <= 0 for eps in (epsilon_norm, epsilon_var)
        ):
            raise ValueError("Normalization epsilons must be finite and positive")
        self.layout = IrrepsLayout(irreps, SO2RealIrreps)
        if self.layout.channeled:
            raise ValueError(
                "Magnitude normalization expects flat explicit multiplicities"
            )
        self.epsilon_norm = float(epsilon_norm)
        self.norms = nn.ModuleList(
            ScalarLayerNorm(block.multiplicity, eps=epsilon_var)
            for block in self.layout.blocks
        )

    def forward(self, features):
        r"""归一化标量及非零频率模长，零向量回写为零。

        Args:
            features (torch.Tensor): 规范局部系数 (...,D)。

        Returns:
            torch.Tensor: 同形的归一化系数。
        """
        self.layout.validate(features)
        parts = []
        for block, norm in zip(self.layout.blocks, self.norms):
            value = features[..., block.start : block.stop]
            if block.irrep.m == 0:
                parts.append(norm(value))
            else:
                pair = value.unflatten(-1, (2, block.multiplicity))
                radius = (pair.square().sum(-2) + self.epsilon_norm**2).sqrt()
                parts.append((pair * (norm(radius) / radius).unsqueeze(-2)).flatten(-2))
        return torch.cat(parts, -1)
