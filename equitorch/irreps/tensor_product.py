"""构造期确定的 CG 选择、副本路径与规范输出合并计划。"""

from __future__ import annotations

from collections import Counter
from itertools import product
from dataclasses import dataclass
import math

from .o3 import Irrep, Irreps
from .blocks import IrrepsLayout
from .tp_execution import tensor_product_execution_groups


def cg_couplings(left: Irrep, right: Irrep) -> tuple[Irrep, ...]:
    r"""按三角条件与宇称枚举允许输出标签。

    $$
     |l_1-l_2|\le l_3\le l_1+l_2,\qquad p_3=p_1p_2\quad\text{对于 O(3)}.
    $$

    Args:
        left (Irrep): 第一输入标签。
        right (Irrep): 与第一输入同群的第二标签。

    Returns:
        tuple[Irrep, ...]: 按角动量升序排列的合法输出。
    """
    if (left.p is None) != (right.p is None):
        raise ValueError("Cannot mix SO(3) and O(3) coupling")
    parity = None if left.p is None else left.p * right.p
    return tuple(
        Irrep(degree, parity)
        for degree in range(abs(left.l - right.l), left.l + right.l + 1)
    )


def representation_copies(irreps: Irreps) -> tuple[tuple[int, int, int], ...]:
    r"""按规范块序展开全局副本元数据。

    Args:
        irreps (Irreps | SO2RealIrreps): 带基础 multiplicity 的规范表示。

    Returns:
        tuple[tuple[int, int, int], ...]: (block,local_copy,irrep_dimension)，
            元组位置对应全局基础副本编号。
    """
    return tuple(
        (index, copy, ir.dim)
        for index, (mul, ir) in enumerate(irreps)
        for copy in range(mul)
    )


@dataclass(frozen=True)
class ProductCopyPath:
    r"""一条独立 CG 副本路径及规范输出位置。

    数学定义为

    $$
    \begin{gathered}
    (I,J,K)\in\mathcal P,\qquad |l_I-l_J|\le l_K\le l_I+l_J,\quad p_K=p_Ip_J\ \text{(O(3))}
    \end{gathered}
    $$

    在一致实基和相位下，单位Frobenius张量满足$\|C^{3j}\|_F=1$，
    component参照为$C^{component}=\sqrt{2l_{out}+1}C^{3j}$。两种scale
    分别乘其参照张量后给出相同的实际耦合系数。

    Attributes:
        inputs: 两端全局输入副本编号。
        output: 规范合并输出的全局副本编号。
        input_blocks: 两端规范基础块编号。
        input_copies: 两端块内副本编号。
        output_block: 规范输出块编号。
        output_copy: 输出块内副本编号。
        irreps: 按输入、输入、输出排列的标签。
        component_scale: 相对于 component 归一化 CG 的缩放。
        wigner3j_scale: 相对于单位 Frobenius 范数 Wigner-3j 的缩放。
    """

    inputs: tuple[int, int]
    output: int
    input_blocks: tuple[int, int]
    input_copies: tuple[int, int]
    output_block: int
    output_copy: int
    irreps: tuple[Irrep, Irrep, Irrep]
    component_scale: float
    wigner3j_scale: float


class TensorProductPlan:
    r"""在构造时枚举并验证基础路径、副本路径与输出布局。

    数学定义为

    $$
    \begin{gathered}
    y_K=\sum_{(I,J,K)\in\mathcal P}w_{IJK}s_{IJK}\,\mathrm{CG}_{IJ\to K}(x_I,y_J)
    \end{gathered}
    $$

    Args:
        irreps_in1 (Irreps | str | typing.Iterable): 与通道独立的基础副本声明。
        irreps_in2 (Irreps | str | typing.Iterable): 第二输入的基础副本声明。
        irreps_out (Irreps | str | typing.Iterable | None): 固定加权输出，None 表示独立完整输出。
        mode (str): uuu、u1u 或 uu1，固定加权与完整独立乘积均支持。
        channels (int): 独立共享通道数 C。
        paths (typing.Sequence[tuple[int, int, int]] | None): 加权基础路径三元组，None 枚举全部合法路径。
        output_filter (typing.Iterable[Irrep | str] | None): 完整乘积保留的输出标签，None 保留全部。
        copy_paths (typing.Sequence[tuple[int, int, int]] | None): 可选全局输入、输入、
            输出副本三元组，定义结构连接及其独立参数坐标。

    Attributes:
        paths: 验证后的基础路径选择，加权路径保留给定顺序。
        copy_paths: 加权乘积的实际字典序权重列顺序，完整乘积按输出分组保存独立副本对段。
        output_blocks: 完整乘积合并前的逐路径块。
        segment_to_canonical: 各规范系数位置对应的段优先索引。
        output_layout: 规范合并后的输出表示块与副本计划。
        execution_groups: 由实际副本路径识别的批量连接与原权重列映射。

    Note: 说明
        该计划只保存固定数学结构，来源输出与副本置换由可执行转换计划负责。
    """

    def __init__(
        self,
        irreps_in1,
        irreps_in2,
        irreps_out=None,
        *,
        mode="uuu",
        channels=1,
        paths=None,
        output_filter=None,
        copy_paths=None,
    ):
        self.irreps_in1, self.irreps_in2 = Irreps(irreps_in1), Irreps(irreps_in2)
        if self.irreps_in1.has_parity != self.irreps_in2.has_parity:
            raise ValueError("Representation groups differ")
        if mode not in ("uuu", "u1u", "uu1"):
            raise ValueError("Unknown channel coupling mode")
        if isinstance(channels, bool) or not isinstance(channels, int) or channels < 1:
            raise ValueError("channels must be positive integer")
        self.mode, self.channels = mode, channels
        self.full = irreps_out is None
        first = representation_copies(self.irreps_in1)
        second = representation_copies(self.irreps_in2)
        records = []
        if self.full:
            if paths is not None or copy_paths is not None:
                raise ValueError("Full product requires independent complete copy paths")
            filtered = (
                None if output_filter is None else {
                    Irreps(f"1x{label}")[0][1] if isinstance(label, str) else label
                    for label in output_filter
                }
            )
            raw = []
            for i, (mu, left) in enumerate(self.irreps_in1):
                for j, (nu, right) in enumerate(self.irreps_in2):
                    for out in cg_couplings(left, right):
                        if filtered is None or out in filtered:
                            raw.append((i, j, mu * nu, out))
            raw.sort(key=lambda value: value[3])
            self.output_blocks = tuple((mul, ir) for _, _, mul, ir in raw)
            self.irreps_out = Irreps(self.output_blocks)
            self.paths = tuple((i, j, k) for k, (i, j, _, _) in enumerate(raw))
            output_layout = IrrepsLayout(self.irreps_out)
            blocks = {
                block.irrep: (index, block)
                for index, block in enumerate(output_layout.blocks)
            }
            cursor = Counter()
            for i, j, k in self.paths:
                out = raw[k][3]
                out_index, out_block = blocks[out]
                for input_copy1, (a, copy1, _) in enumerate(first):
                    if a != i:
                        continue
                    for input_copy2, (b, copy2, _) in enumerate(second):
                        if b != j:
                            continue
                        local = cursor[out]
                        cursor[out] += 1
                        records.append(
                            (
                                input_copy1,
                                input_copy2,
                                out_block.copy_start + local,
                                i,
                                j,
                                copy1,
                                copy2,
                                out_index,
                                local,
                                out,
                            )
                        )
        else:
            if output_filter is not None:
                raise ValueError("output_filter is defined only for full products")
            self.irreps_out = Irreps(irreps_out)
            if self.irreps_in1.has_parity != self.irreps_out.has_parity:
                raise ValueError("Representation groups differ")
            selected = (
                tuple(paths)
                if paths is not None
                else tuple(
                    (i, j, k)
                    for i, (_, left) in enumerate(self.irreps_in1)
                    for j, (_, right) in enumerate(self.irreps_in2)
                    for k, (_, out) in enumerate(self.irreps_out)
                    if out in cg_couplings(left, right)
                )
            )
            selected = tuple(tuple(path) for path in selected)
            if len(set(selected)) != len(selected):
                raise ValueError("Duplicate CG base paths")
            for path in selected:
                if len(path) != 3 or any(
                    isinstance(index, bool) or not isinstance(index, int)
                    for index in path
                ):
                    raise ValueError("Paths must be integer triples")
                i, j, k = path
                if not (
                    0 <= i < len(self.irreps_in1)
                    and 0 <= j < len(self.irreps_in2)
                    and 0 <= k < len(self.irreps_out)
                ):
                    raise ValueError("CG path block index out of range")
                if self.irreps_out[k][1] not in cg_couplings(
                    self.irreps_in1[i][1], self.irreps_in2[j][1]
                ):
                    raise ValueError("CG path violates triangle/parity rules")
            self.paths = selected
            self.output_blocks = tuple(self.irreps_out)
            selected = set(selected)
            third = representation_copies(self.irreps_out)
            chosen = (
                None
                if copy_paths is None
                else tuple(tuple(path) for path in copy_paths)
            )
            if chosen is not None:
                if len(set(chosen)) != len(chosen) or any(
                    len(path) != 3
                    or any(
                        isinstance(index, bool) or not isinstance(index, int)
                        for index in path
                    )
                    or not (
                        0 <= path[0] < len(first)
                        and 0 <= path[1] < len(second)
                        and 0 <= path[2] < len(third)
                    )
                    for path in chosen
                ):
                    raise ValueError("Invalid or duplicate explicit CG copy paths")
                chosen = set(chosen)
            triples = (
                product(range(len(first)), range(len(second)), range(len(third)))
                if chosen is None else sorted(chosen)
            )
            for input_copy1, input_copy2, output_copy in triples:
                i, copy1, _ = first[input_copy1]
                j, copy2, _ = second[input_copy2]
                k, copy3, _ = third[output_copy]
                if (i, j, k) in selected:
                    records.append(
                        (
                            input_copy1, input_copy2, output_copy, i, j,
                            copy1, copy2, k, copy3, self.irreps_out[k][1],
                        )
                    )
            if (
                chosen is not None
                and {(item[0], item[1], item[2]) for item in records} != chosen
            ):
                raise ValueError("Explicit copy path violates selected CG paths")
            active = {(item[3], item[4], item[7]) for item in records}
            self.paths = tuple(path for path in self.paths if path in active)
        if not records:
            raise ValueError("No valid CG paths")
        counts = Counter(item[2] for item in records)
        paths = []
        for (
            input_copy1,
            input_copy2,
            output_copy,
            i,
            j,
            copy1,
            copy2,
            k,
            copy3,
            out,
        ) in records:
            fan = counts[output_copy] * (channels if mode == "uu1" else 1)
            paths.append(
                ProductCopyPath(
                    (input_copy1, input_copy2),
                    output_copy,
                    (i, j),
                    (copy1, copy2),
                    k,
                    copy3,
                    (self.irreps_in1[i][1], self.irreps_in2[j][1], out),
                    1 / math.sqrt(fan),
                    math.sqrt(out.dim / fan),
                )
            )
        self.copy_paths = tuple(paths)
        self.execution_groups = tensor_product_execution_groups(self.copy_paths)
        self.weight_paths = tuple((*path.inputs, path.output) for path in paths)
        self.output_layout = IrrepsLayout(self.irreps_out)
        if self.full:
            offsets = {}
            offset = 0
            for path in self.copy_paths:
                offsets[path.output] = offset
                offset += path.irreps[2].dim
            gather = []
            for block in self.output_layout.blocks:
                for m in range(block.irrep.dim):
                    for copy in range(block.copy_start, block.copy_stop):
                        gather.append(offsets[copy] + m)
            self.segment_to_canonical = tuple(gather)
        else:
            self.segment_to_canonical = None
