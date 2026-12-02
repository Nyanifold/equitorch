"""构造期确定的规范表示块布局计划。"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .channeled import ChanneledIrreps, channeled_coerce, _has_o2_prefix
from .o2 import IrrepO2, IrrepsO2
from .o3 import Irrep, Irreps


@dataclass(frozen=True)
class IrrepBlock:
    r"""规范表示块的基础副本与系数区间。

    $$
     \operatorname{stop}=\operatorname{start}+\mu d,\qquad
     k=\operatorname{start}+m_{\rm index}\mu+a.
    $$

    Attributes:
        irrep (Irrep | SO2Irrep): SO(3)/O(3) 或 SO(2) 不可约表示标签。
        multiplicity (int): 独立于通道的基础副本数 mu。
        start (int): 分量半开区间起点。
        stop (int): 分量半开区间终点。
        copy_start (int): 逐副本标量张量中的副本区间起点。
        copy_stop (int): 副本区间终点。
    """

    irrep: Irrep | IrrepO2
    multiplicity: int
    start: int
    stop: int
    copy_start: int
    copy_stop: int


class IrrepsLayout:
    r"""在构造时确定表示块与存储轴。

    普通表示声明扁平存储 (...,D)，ChanneledIrreps 声明 (...,D,C)，包括 C=1。
    布局由声明确定。各块保存已排序合并的规范表示，来源数据的重排由独立计划负责。

    数学定义为

    $$
    \begin{gathered}
    k(b,m_{\rm index},a,c)=C[\operatorname{start}_b+m_{\rm index}\mu_b+a]+c,\qquad D=\sum_a\mu_a d_a
    \end{gathered}
    $$

    b 为块索引，a 为块内基础副本索引，c 为独立通道索引。

    Args:
        irreps (Irreps | SO2RealIrreps | ChanneledIrreps | str | tuple): 普通或显式带通道表示。
        group (type[Irreps] | type[SO2RealIrreps]): 期望的表示体系 Irreps 或
            SO2RealIrreps，字符串按该体系解析。

    Attributes:
        component_copies: 每个存储分量的规范副本索引，独立通道共享此不可变展开计划。
    """

    def __init__(self, irreps, group=Irreps):
        if group is None:
            inner = irreps[0] if isinstance(irreps, tuple) and len(irreps) == 2 else irreps
            group = (
                IrrepsO2
                if isinstance(inner, IrrepsO2) or _has_o2_prefix(inner)
                else Irreps
            )
        self.channeled = isinstance(irreps, (ChanneledIrreps, tuple))
        if self.channeled:
            irreps, channels = channeled_coerce(irreps, group=group)
        else:
            channels = 1
        if isinstance(irreps, str):
            irreps = group(irreps)
        if not isinstance(irreps, group):
            raise TypeError(f"Expected {group.__name__}, got {type(irreps).__name__}")
        if isinstance(channels, bool) or not isinstance(channels, int) or channels < 1:
            raise ValueError("num_channels must be a positive integer")
        self.irreps = irreps
        self.channels = channels
        blocks = []
        start = copy_start = 0
        for multiplicity, irrep in irreps:
            if not isinstance(multiplicity, int) or multiplicity < 1:
                raise ValueError("Block multiplicities must be positive integers")
            stop = start + multiplicity * irrep.dim
            copy_stop = copy_start + multiplicity
            blocks.append(
                IrrepBlock(irrep, multiplicity, start, stop, copy_start, copy_stop)
            )
            start, copy_start = stop, copy_stop
        self.blocks = tuple(blocks)
        self.component_copies = tuple(
            copy
            for block in self.blocks
            for _ in range(block.irrep.dim)
            for copy in range(block.copy_start, block.copy_stop)
        )
        self.dim = start
        self.num_copies = copy_start
        self.flat_dim = start * channels

    def validate(self, x: torch.Tensor, *, name: str = "features") -> None:
        r"""验证张量声明的存储轴与计划一致。"""
        expected = (self.dim, self.channels) if self.channeled else (self.dim,)
        if x.ndim < len(expected) or tuple(x.shape[-len(expected) :]) != expected:
            raise ValueError(
                f"{name} must have trailing shape {expected}, got {tuple(x.shape)}"
            )
