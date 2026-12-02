"""来源块顺序与规范系数置换计划。"""

from __future__ import annotations

from .blocks import IrrepsLayout
from .o3 import Irrep, Irreps, _parse_one, _parse_irrep_str


class IrrepsOrderPlan:
    r"""保留原始块序并规划规范排序与合并。

    数学定义为

    $$
    \begin{gathered}
    x_{\rm canonical}=P x_{\rm source},\qquad x_{\rm source}=P^{\mathsf T}x_{\rm canonical}
    \end{gathered}
    $$

    Args:
        blocks (typing.Iterable): 实际来源元数据中的有序 (multiplicity,irrep) 对，
            标签提供 l/p。须传入块序列，字符串应通过保留来源顺序的解析入口处理。
        storage (str): 来源块存储，ir_mul 为 (分量,副本)，mul_ir 为 (副本,分量)，
            规范输出固定为 ir_mul。

    Attributes:
        blocks: 实际来源块，包含重复与零大小块。
        canonical_irreps: 排序并合并后的数学来源表示。
        source_coordinates: 实际存储顺序的 (l,p,component,copy)，分量为 0..2l，
            副本索引跨相同表示的重复块累计。
        canonical_coordinates: 相同坐标的规范存储顺序。
        to_canonical: 各规范输出位置对应的来源索引。
        from_canonical: 各来源输出位置对应的规范索引。
        copy_ranges: 各来源块在合并表示中的副本区间。
        copy_totals: 各表示标签的实际副本总数，独立于 C 声明。
        source_block_slices: 原始块序中的系数半开区间。
        source_copy_slices: 原始块序中的副本半开区间。

    Note: 说明
        来源副本数采用实际提供的重数。独立通道调用方须显式声明包含通道倍数
        的实际块，数据与权重按计划执行相应置换。
    """

    def __init__(self, blocks, *, storage="ir_mul"):
        if isinstance(blocks, str):
            raise TypeError("Pass actual ordered block pairs, not a block string")
        if storage not in ("ir_mul", "mul_ir"):
            raise ValueError("Declare ir_mul or mul_ir source storage")
        normalized, coordinates, ranges, totals = [], [], [], {}
        block_slices, copy_slices, num_copies = [], [], 0
        for multiplicity, label in blocks:
            first_component = len(coordinates)
            if (
                isinstance(multiplicity, bool)
                or not isinstance(multiplicity, int)
                or multiplicity < 0
            ):
                raise ValueError("Source multiplicities must be nonnegative integers")
            ir = Irrep(label.l, label.p)
            first = totals.get(str(ir), 0)
            ranges.append((first, first + multiplicity))
            totals[str(ir)] = first + multiplicity
            normalized.append((multiplicity, ir))
            if storage == "ir_mul":
                coordinates.extend(
                    (ir.l, ir.p, m, first + copy)
                    for m in range(ir.dim)
                    for copy in range(multiplicity)
                )
            else:
                coordinates.extend(
                    (ir.l, ir.p, m, first + copy)
                    for copy in range(multiplicity)
                    for m in range(ir.dim)
                )
            block_slices.append((first_component, len(coordinates)))
            copy_slices.append((num_copies, num_copies + multiplicity))
            num_copies += multiplicity
        canonical = Irreps([(mul, ir) for mul, ir in normalized if mul])
        self.layout = IrrepsLayout(canonical)
        self.blocks, self.storage = tuple(normalized), storage
        self.source_block_slices = tuple(block_slices)
        self.source_copy_slices = tuple(copy_slices)
        self.canonical_irreps = canonical
        self.copy_ranges, self.copy_totals = tuple(ranges), totals
        self.source_coordinates = tuple(coordinates)
        self.canonical_coordinates = tuple(
            (ir.l, ir.p, m, copy)
            for mul, ir in canonical
            for m in range(ir.dim)
            for copy in range(mul)
        )
        lookup = {coordinate: index for index, coordinate in enumerate(coordinates)}
        self.to_canonical = tuple(lookup[value] for value in self.canonical_coordinates)
        inverse = [0] * len(coordinates)
        for destination, source in enumerate(self.to_canonical):
            inverse[source] = destination
        self.from_canonical = tuple(inverse)

    @classmethod
    def from_spec(cls, specification, *, storage="ir_mul"):
        r"""解析构造规范并保留来源块。

        Args:
            specification (str | typing.Iterable): 有序块对或直和字符串，在规范排序与
                合并之前逐项解析。
            storage (str): 声明的来源存储 ir_mul 或 mul_ir。

        Returns:
            IrrepsOrderPlan: 保留重复和未排序来源块的计划。
        """
        if isinstance(specification, str):
            terms = [part.strip() for part in specification.split("+") if part.strip()]
            if not terms:
                raise ValueError("Source representation must contain a block")
            blocks = [_parse_one(term) for term in terms]
        else:
            blocks = []
            for multiplicity, label in specification:
                if isinstance(label, Irrep) or hasattr(label, "l"):
                    blocks.append((multiplicity, Irrep(label.l, label.p)))
                elif isinstance(label, str):
                    blocks.append((multiplicity, _parse_irrep_str(label)))
                elif isinstance(label, tuple) and len(label) == 2:
                    blocks.append((multiplicity, Irrep(*label)))
                else:
                    raise ValueError(f"Invalid source irrep label: {label!r}")
        return cls(blocks, storage=storage)
