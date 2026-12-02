r"""笛卡尔坐标声明与球谐阶数、副本路由组合。

SphericalHarmonicEmbedding 以 SphericalHarmonics 求值，并由 IrrepsRoute
选择阶数与复制基础副本，输出规范 (m,copy) 存储。
"""

import torch
from torch import nn

from ..irreps import Irreps, CopyRoute
from ..core.spherical_harmonics import SphericalHarmonics
from ..core._indexing import gather_axis
from .routing import IrrepsRoute


def _edge_harmonic_irreps(specification):
    r"""根据来源的极向量/轴向量声明解析构造元数据。
    """
    if isinstance(specification, int):
        if isinstance(specification, bool) or specification < 0:
            raise ValueError("SH lmax must be a nonnegative integer")
        irreps = Irreps.spherical(specification)
    else:
        irreps = Irreps(specification)
    parity = (
        None
        if not irreps.has_parity
        else (1 if any(ir.l % 2 and ir.p == 1 for _, ir in irreps) else -1)
    )
    return irreps, parity


class SphericalHarmonicEmbedding(nn.Module):
    r"""求值球谐函数，并将声明阶数与副本路由至规范存储。

    数学定义为

    $$
    \begin{gathered}
    h^{(l)}_m(\mathbf r)=Y^l_m(\widehat{\mathbf r})\quad\text{或}\quad\|\mathbf r\|^lY^l_m(\widehat{\mathbf r})
    \end{gathered}
    $$

    Args:
        irreps_out (Irreps | str | typing.Iterable): 非空规范输出声明，基础副本
            重复同一球谐函数，独立通道数为 C=1。
        input_parity (int | None): 极向量为 -1，轴向量为 +1，SO(3) 为 None，
            有宇称输出须符合 input_parity**l，None 要求所有输出均为无宇称标签。
        cartesian_order (typing.Sequence[int]): 原生球谐求值前应用于物理坐标的
            (0,1,2) 置换。(2,0,1) 产生 e3nn 系数基，(0,1,2) 保留原生实球谐。
        normalization (str): 传入球谐原语的 component、norm 或 integral。
        normalize_input (bool): 齐次多项式球谐求值前是否归一化向量。

    Shape: 形状
        浮点笛卡尔向量 (...,3) 生成规范扁平 (...,dim_irreps)。角动量选择和
        基础副本复制在构造时规划，全部特征及通道轴语义显式声明。
    """

    def __init__(
        self,
        irreps_out,
        *,
        input_parity,
        cartesian_order=(0, 1, 2),
        normalization="component",
        normalize_input=True,
    ):
        super().__init__()
        self.irreps_out = Irreps(irreps_out)
        if not self.irreps_out:
            raise ValueError("Harmonic embedding requires nonempty output irreps")
        if input_parity is not None and (
            isinstance(input_parity, bool)
            or not isinstance(input_parity, int)
            or input_parity not in (-1, 1)
        ):
            raise ValueError("Input parity must be -1, +1 or None for SO(3)")
        if not isinstance(normalize_input, bool):
            raise ValueError("normalize_input must be bool")
        order = tuple(cartesian_order)
        if (
            len(order) != 3
            or any(isinstance(i, bool) or not isinstance(i, int) for i in order)
            or set(order) != {0, 1, 2}
        ):
            raise ValueError("cartesian_order must be a permutation of (0,1,2)")
        self.input_parity, self.cartesian_order = input_parity, order
        for _, ir in self.irreps_out:
            expected = None if input_parity is None else input_parity**ir.l
            if ir.p != expected:
                raise ValueError(
                    "SH output labels disagree with the declared input parity"
                )
        self.harmonics = SphericalHarmonics(
            self.irreps_out.lmax,
            normalization=normalization,
            normalize_input=normalize_input,
        )
        lmax = self.irreps_out.lmax
        if input_parity is None:
            full = Irreps(lmax)
        elif input_parity == -1:
            full = Irreps.spherical(lmax)
        else:
            full = Irreps([(1, (degree, 1)) for degree in range(lmax + 1)])
        self.route = IrrepsRoute(
            full,
            self.irreps_out,
            [
                CopyRoute(ir, 0, copy)
                for count, ir in self.irreps_out
                for copy in range(count)
            ],
        )
        self.register_buffer(
            "cartesian_index", torch.tensor(order, dtype=torch.long), persistent=False
        )

    def forward(self, vectors):
        r"""按构造期声明的基与布局计算向量输入的实球谐函数。

        Args:
            vectors (torch.Tensor): 浮点笛卡尔向量 (...,3)。

        Returns:
            torch.Tensor: 规范 (m,copy) 扁平球谐函数 (...,dim_irreps)。
        """
        if (
            vectors.ndim < 1
            or vectors.shape[-1] != 3
            or not vectors.is_floating_point()
        ):
            raise ValueError("SH vectors require floating (...,3) storage")
        return self.route(
            self.harmonics(gather_axis(vectors, self.cartesian_index, dim=-1))
        )
