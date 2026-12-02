"""O(2) / SO(2) 频率耦合、基础副本连接及规范输出计划。"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import product
import math

from .blocks import IrrepsLayout
from .tp_execution import tensor_product_execution_groups
from .o2 import IrrepO2, IrrepsO2
from .tensor_product import representation_copies


def o2_couplings(left: IrrepO2, right: IrrepO2, *, o2: bool | None = None):
    """返回输出表示与独立实耦合分支。

    Args:
        left (IrrepO2): 第一输入不可约表示。
        right (IrrepO2): 第二输入不可约表示。
        o2 (bool | None): 显式指定 O(2) (True) 或 SO(2) (False)，None 时由宇称推断。

    Returns:
        tuple: 有序的 (输出 IrrepO2, 分支名称) 对。
    """
    if not isinstance(left, IrrepO2) or not isinstance(right, IrrepO2):
        raise TypeError("O(2)/SO(2) couplings require IrrepO2 labels")
    mode_o2 = (left.p != 0 or right.p != 0) if o2 is None else bool(o2)
    if not mode_o2:
        if left.p != 0 or right.p != 0:
            raise ValueError("SO(2) couplings cannot accept O(2) parity irreps")
        if left.m == 0 or right.m == 0:
            return ((IrrepO2(left.m + right.m, 0), "product"),)
        if left.m == right.m:
            return (
                (IrrepO2(0, 0), "dot"),
                (IrrepO2(0, 0), "cross"),
                (IrrepO2(2 * left.m, 0), "sum"),
            )
        return (
            (IrrepO2(abs(left.m - right.m), 0), "difference"),
            (IrrepO2(left.m + right.m, 0), "sum"),
        )

    left_p = 1 if (left.m == 0 and left.p == 0) else left.p
    right_p = 1 if (right.m == 0 and right.p == 0) else right.p
    if left.m == 0 and right.m == 0:
        return ((IrrepO2(0, left_p * right_p), "product"),)
    if left.m == 0:
        branch = "product" if left_p == 1 else "pseudoproduct"
        return ((IrrepO2(right.m, 0), branch),)
    if right.m == 0:
        branch = "product" if right_p == 1 else "pseudoproduct"
        return ((IrrepO2(left.m, 0), branch),)
    if left.m == right.m:
        return (
            (IrrepO2(0, 1), "dot"),
            (IrrepO2(0, -1), "cross"),
            (IrrepO2(2 * left.m, 0), "sum"),
        )
    return (
        (IrrepO2(abs(left.m - right.m), 0), "difference"),
        (IrrepO2(left.m + right.m, 0), "sum"),
    )


@dataclass(frozen=True)
class ProductCopyPathO2:
    r"""一个具有独立权重坐标的 O(2) / SO(2) 副本耦合。

    Attributes:
        inputs: 两端规范全局副本编号。
        output: 规范全局输出副本编号。
        input_blocks: 两端基础表示块编号。
        input_copies: 两端块内副本编号。
        output_block: 输出基础表示块编号。
        output_copy: 输出块内副本编号。
        irreps: 两端输入与输出的实际 IrrepO2 标签。
        branch: product、pseudoproduct、sum、difference、dot 或 cross。
        coefficient_scale: 相对于原始复乘公式的系数与路径归一化。
    """

    inputs: tuple[int, int]
    output: int
    input_blocks: tuple[int, int]
    input_copies: tuple[int, int]
    output_block: int
    output_copy: int
    irreps: tuple[IrrepO2, IrrepO2, IrrepO2]
    branch: str
    coefficient_scale: float


def _selection(values, allowed, name):
    """验证分支四元组并保留用户声明的选择顺序。"""
    result = tuple(tuple(value) for value in values)
    if any(
        len(value) != 4
        or any(type(index) is not int for index in value[:3])
        or not isinstance(value[3], str)
        for value in result
    ):
        raise ValueError(f"{name} must contain integer/integer/integer/branch tuples")
    if len(set(result)) != len(result) or not set(result) <= allowed:
        raise ValueError(f"Invalid, duplicate or forbidden O(2)/SO(2) {name}")
    return result


class TensorProductPlanO2:
    r"""在构造期确定 O(2) / SO(2) 耦合分支与基础副本参数坐标。

    Args:
        irreps_in1 (IrrepsO2 | str): 第一输入基础表示。
        irreps_in2 (IrrepsO2 | str): 第二输入基础表示。
        irreps_out (IrrepsO2 | str | None): 输出基础表示，None 生成独立完整输出。
        mode (str): uuu、u1u 或 uu1 通道连接。
        channels (int): 独立通道数 C。
        paths (typing.Sequence | None): 基础块四元组 (i,j,k,branch)。
        copy_paths (typing.Sequence | None): 规范全局副本四元组 (I,J,K,branch)。
        output_filter (typing.Iterable | None): 自动输出保留的整数频率或 IrrepO2 标签。
        irrep_normalization (str): component 或 none。
        path_normalization (str): element 或 none。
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
        copy_paths=None,
        output_filter=None,
        irrep_normalization="component",
        path_normalization="element",
    ):
        if mode not in ("uuu", "u1u", "uu1"):
            raise ValueError("Unknown O(2)/SO(2) channel coupling mode")
        if type(channels) is not int or channels < 1:
            raise ValueError("channels must be a positive integer")
        if irrep_normalization not in ("component", "none"):
            raise ValueError("Unknown O(2)/SO(2) irrep normalization")
        if path_normalization not in ("element", "none"):
            raise ValueError("Unknown O(2)/SO(2) path normalization")
        self.irreps_in1 = IrrepsO2(irreps_in1)
        self.irreps_in2 = IrrepsO2(irreps_in2)
        if self.irreps_in1.has_parity != self.irreps_in2.has_parity:
            raise ValueError(
                "Cannot mix SO(2) and O(2) irreps in TensorProductPlanO2"
            )
        self.has_parity = self.irreps_in1.has_parity
        self.mode, self.channels = mode, channels
        self.irrep_normalization = irrep_normalization
        self.path_normalization = path_normalization
        self.full = irreps_out is None
        layouts = tuple(
            IrrepsLayout(value, IrrepsO2)
            for value in (self.irreps_in1, self.irreps_in2)
        )
        copies = tuple(representation_copies(layout.irreps) for layout in layouts)
        records = []
        if self.full:
            if paths is not None or copy_paths is not None:
                raise ValueError("Explicit paths require an output declaration")
            filter_ms = None
            filter_irs = None
            if output_filter is not None:
                labels = tuple(output_filter)
                if any(
                    type(value) is not int and not isinstance(value, IrrepO2)
                    for value in labels
                ):
                    raise ValueError(
                        "O(2)/SO(2) output filters require integer frequencies or IrrepO2 labels"
                    )
                filter_ms = {value for value in labels if type(value) is int}
                filter_irs = {value for value in labels if isinstance(value, IrrepO2)}
            raw = [
                (i, j, mu * nu, out, branch)
                for i, (mu, left) in enumerate(self.irreps_in1)
                for j, (nu, right) in enumerate(self.irreps_in2)
                for out, branch in o2_couplings(left, right, o2=self.has_parity)
                if (filter_ms is None and filter_irs is None)
                or out.m in filter_ms
                or out in filter_irs
            ]
            raw.sort(key=lambda item: item[3])
            self.output_blocks = tuple((mul, out) for _, _, mul, out, _ in raw)
            self.irreps_out = IrrepsO2(self.output_blocks, o2=self.has_parity)
            self.output_layout = IrrepsLayout(self.irreps_out, IrrepsO2)
            blocks = {block.irrep: block for block in self.output_layout.blocks}
            cursor = Counter()
            for i, j, _, out, branch in raw:
                left, right = layouts[0].blocks[i], layouts[1].blocks[j]
                for first, second in product(
                    range(left.copy_start, left.copy_stop),
                    range(right.copy_start, right.copy_stop),
                ):
                    output = blocks[out].copy_start + cursor[out]
                    cursor[out] += 1
                    records.append((first, second, output, branch))
        else:
            if output_filter is not None:
                raise ValueError("Output filters require automatic independent outputs")
            self.irreps_out = IrrepsO2(irreps_out)
            if self.irreps_out.has_parity != self.has_parity:
                raise ValueError(
                    "Cannot mix SO(2) and O(2) irreps in TensorProductPlanO2"
                )
            self.output_blocks = tuple(self.irreps_out)
            self.output_layout = IrrepsLayout(self.irreps_out, IrrepsO2)
            allowed = {
                (i, j, k, branch)
                for i, (_, left) in enumerate(self.irreps_in1)
                for j, (_, right) in enumerate(self.irreps_in2)
                for out, branch in o2_couplings(left, right, o2=self.has_parity)
                for k, (_, target) in enumerate(self.irreps_out)
                if target == out
            }
            selected = (
                tuple(sorted(allowed))
                if paths is None
                else _selection(paths, allowed, "paths")
            )
            if copy_paths is None:
                for i, j, k, branch in selected:
                    first, second, output = (
                        layouts[0].blocks[i],
                        layouts[1].blocks[j],
                        self.output_layout.blocks[k],
                    )
                    records.extend(
                        (*indices, branch)
                        for indices in product(
                            range(first.copy_start, first.copy_stop),
                            range(second.copy_start, second.copy_stop),
                            range(output.copy_start, output.copy_stop),
                        )
                    )
            else:
                third = representation_copies(self.irreps_out)
                candidates = tuple(tuple(value) for value in copy_paths)
                for value in candidates:
                    if (
                        len(value) != 4
                        or any(type(index) is not int for index in value[:3])
                        or not isinstance(value[3], str)
                        or not all(
                            0 <= value[axis] < len(items)
                            for axis, items in enumerate((*copies, third))
                        )
                    ):
                        raise ValueError("Invalid O(2)/SO(2) copy_paths")
                allowed_copies = {
                    value
                    for value in candidates
                    if (
                        copies[0][value[0]][0],
                        copies[1][value[1]][0],
                        third[value[2]][0],
                        value[3],
                    )
                    in selected
                }
                records = list(_selection(candidates, allowed_copies, "copy_paths"))
        if not records:
            raise ValueError("No valid O(2)/SO(2) tensor-product paths")
        third = representation_copies(self.irreps_out)
        fans = Counter(record[2] for record in records)
        result = []
        for first, second, output, branch in sorted(records):
            i, copy1, _ = copies[0][first]
            j, copy2, _ = copies[1][second]
            k, copy3, _ = third[output]
            left, right, out = (
                self.irreps_in1[i][1],
                self.irreps_in2[j][1],
                self.irreps_out[k][1],
            )
            scale = 1.0
            if irrep_normalization == "component" and left.m > 0 and right.m > 0:
                scale /= math.sqrt(2)
            if path_normalization == "element":
                scale /= math.sqrt(fans[output] * (channels if mode == "uu1" else 1))
            result.append(
                ProductCopyPathO2(
                    (first, second),
                    output,
                    (i, j),
                    (copy1, copy2),
                    k,
                    copy3,
                    (left, right, out),
                    branch,
                    scale,
                )
            )
        self.copy_paths = tuple(result)
        self.execution_groups = tensor_product_execution_groups(self.copy_paths)
        self.weight_paths = tuple(
            (*path.inputs, path.output, path.branch) for path in result
        )
        self.paths = tuple(
            sorted(
                {
                    (*path.input_blocks, path.output_block, path.branch)
                    for path in result
                }
            )
        )


so2_couplings = o2_couplings
SO2ProductCopyPath = ProductCopyPathO2
SO2TensorProductPlan = TensorProductPlanO2
