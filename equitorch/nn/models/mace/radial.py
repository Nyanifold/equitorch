r"""类型条件距离变换与屏蔽成对能量的共享标量组合。
"""

from __future__ import annotations

import torch
from torch import nn

from ....constants.elements import COVALENT_RADII
from ....core.radial_functions import polynomial_cutoff, screened_coulomb
from ....core.scatter import ScatterSum


class _CovalentRadii(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("covalent_radii", torch.tensor(COVALENT_RADII))

    def edge_atomic_numbers(self, node_attrs, edge_index, atomic_numbers):
        numbers = atomic_numbers[node_attrs.argmax(dim=-1)].unsqueeze(-1).long()
        return numbers[edge_index[0]], numbers[edge_index[1]]


class AgnesiTransform(_CovalentRadii):
    r"""MACE 的类型条件 Agnesi 距离变换。

    数学定义为

    $$
    \begin{gathered}
    T(r)=\left[1+a\frac{(r/r_0)^q}{1+(r/r_0)^{q-p}}\right]^{-1},\qquad r_0=(r_{\rm cov}(Z_s)+r_{\rm cov}(Z_t))/2
    \end{gathered}
    $$

    Args:
        q (float): 分子幂指数。
        p (float): 分母幂指数参数。
        a (float): 固定或可学习尺度。
        trainable (bool): True 学习 a、q、p，False 保存为缓冲区。
    """

    def __init__(self, q=0.9183, p=4.5791, a=1.0805, trainable=False):
        super().__init__()
        for name, value in [("q", q), ("p", p), ("a", a)]:
            tensor = torch.tensor(value)
            if trainable:
                self.register_parameter(name, nn.Parameter(tensor))
            else:
                self.register_buffer(name, tensor)

    def forward(self, r, node_attrs, edge_index, atomic_numbers):
        r"""依据两端点的共价半径变换(E,1)距离。
        """
        source, target = self.edge_atomic_numbers(
            node_attrs, edge_index, atomic_numbers
        )
        radius = 0.5 * (self.covalent_radii[source] + self.covalent_radii[target])
        ratio = r / radius
        return (
            1 + self.a * ratio.pow(self.q) / (1 + ratio.pow(self.q - self.p))
        ).reciprocal()


class SoftTransform(_CovalentRadii):
    r"""MACE 的类型条件 tanh 平滑距离映射。

    数学定义为

    $$
    \begin{gathered}
    T(r)=r_-+(r-r_-)\frac{1+\tanh[\alpha(r-(r_-+r_+)/2)/(r_+-r_-)]}{2}
    \end{gathered}
    $$

    Args:
        alpha (float): 无量纲过渡陡峭度。
        trainable (bool): True 学习 alpha，False 保存为缓冲区。
    """

    def __init__(self, alpha=4.0, trainable=False):
        super().__init__()
        if trainable:
            self.alpha = nn.Parameter(torch.tensor(alpha))
        else:
            self.register_buffer("alpha", torch.tensor(alpha))

    def forward(self, r, node_attrs, edge_index, atomic_numbers):
        """按两端类型半径变换 (E,1) 距离。"""
        source, target = self.edge_atomic_numbers(
            node_attrs, edge_index, atomic_numbers
        )
        radius = self.covalent_radii[source] + self.covalent_radii[target]
        lower, upper = 0.75 * radius, (4 / 3) * radius
        midpoint = 0.5 * (lower + upper)
        switch = 0.5 * (1 + torch.tanh(self.alpha / (upper - lower) * (r - midpoint)))
        return lower + (r - lower) * switch


class ZBLBasis(_CovalentRadii):
    r"""使用共价半径截断及节点归约的 ZBL 成对排斥。

    数学定义为

    $$
    \begin{gathered}
    e_i=\frac12\sum_{e:t(e)=i}\frac{k_CZ_sZ_t}{r_e}\left(\sum_n a_ne^{-b_nr_e/a(Z_s,Z_t)}\right)f_{\rm cutoff}\!\left(\frac{r_e}{r_{\rm cov}(Z_s)+r_{\rm cov}(Z_t)}\right)
    \end{gathered}
    $$

    Args:
        p (int): 多项式包络指数。
        trainable (bool): 是否学习屏蔽指数和长度系数。

    Note:
        边为 source/target 顺序，每条有向边的一半成对能量归约至接收节点。
    """

    def __init__(self, p=6, trainable=False):
        super().__init__()
        self.register_buffer("p", torch.tensor(p, dtype=torch.int))
        self.register_buffer("c", torch.tensor([0.1818, 0.5099, 0.2802, 0.02817]))
        for name, value in [("a_exp", 0.300), ("a_prefactor", 0.4543)]:
            if trainable:
                self.register_parameter(name, nn.Parameter(torch.tensor(value)))
            else:
                self.register_buffer(name, torch.tensor(value))
        self.scatter = ScatterSum()

    def forward(self, r, node_attrs, edge_index, atomic_numbers):
        """将 (E,1) 距离映射为 (N,) 原子成对能量。"""
        source, target = self.edge_atomic_numbers(
            node_attrs, edge_index, atomic_numbers
        )
        pair = screened_coulomb(
            r,
            source,
            target,
            screening_length=self.a_prefactor * 0.529,
            exponent=self.a_exp,
            coefficients=self.c,
            decays=(3.2, 0.9423, 0.4028, 0.2016),
        )
        radius = self.covalent_radii[source] + self.covalent_radii[target]
        u = r / radius
        envelope = polynomial_cutoff(u, self.p) * (r < radius)
        edge_energy = 0.5 * pair * envelope
        return self.scatter(
            edge_energy, edge_index[1], num_nodes=node_attrs.shape[0]
        ).squeeze(-1)
