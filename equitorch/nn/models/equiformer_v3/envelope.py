r"""EquiformerV3 物理距离的多项式包络。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ....core.radials import PolynomialCutoff


class PolynomialEnvelope(nn.Module):
    r"""在物理距离上求多项式平滑截断。

    $$
     \begin{aligned}
     c(u)&=1-\tfrac12(p+1)(p+2)u^p+p(p+2)u^{p+1}
           -\tfrac12p(p+1)u^{p+2},\quad u<1,\\
     c(u)&=0,\quad u\ge1,\qquad u=r/r_c.
     \end{aligned}
    $$

    Args:
        cutoff (float): 物理截断半径r_c。
        exponent (int): 正多项式参数p。

    Shape:
        E个距离值生成(E,1)标量包络，复用PolynomialCutoff。
    """

    def __init__(self, cutoff: float = 6.0, exponent: int = 5):
        super().__init__()
        assert exponent > 0
        self.cutoff = float(cutoff)
        self.exponent = exponent
        self.envelope = PolynomialCutoff(self.cutoff, exponent)

    def forward(self, distance: torch.Tensor) -> torch.Tensor:
        return self.envelope(distance).reshape(-1, 1)
