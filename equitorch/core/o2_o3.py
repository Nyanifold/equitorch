r"""表示系数的固定重排、笛卡尔顺序与局部旋转投影。

纯重排模块在构造时准备索引，按显式声明的普通或通道布局选择系数。
对齐模块另消费旋转矩阵，组合局部频率选择、来源副本路由和逆向零嵌入。
支持 O(3)<->O(2) 的 s0 = p*(-1)^l 奇偶拆分与 J-twist 标准基化，以及 SO(3)<->SO(2)。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..irreps.o2 import IrrepsO2
from ..irreps.o3 import Irreps
from ..irreps.spherical import SphericalLayout
from ..irreps.blocks import IrrepsLayout
from ..irreps.channeled import ChanneledIrreps
from ._indexing import gather_axis, overwrite_axis


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _parity_sign(ir) -> int:
    p = 1 if ir.p is None else ir.p
    return p * (-1 if ir.l % 2 else 1)


def _apply_sign(x: torch.Tensor, sign: torch.Tensor | None, *, channeled: bool) -> torch.Tensor:
    if sign is None:
        return x
    s = sign.to(dtype=x.dtype, device=x.device)
    return x * (s.unsqueeze(-1) if channeled else s)


class _IndexRemapping(nn.Module):
    r"""在固定分量收集前验证构造时声明的存储。"""

    def _remap(self, x):
        self.input_layout.validate(x)
        out = gather_axis(x, self.perm, dim=-2 if self.input_layout.channeled else -1)
        return _apply_sign(
            out, getattr(self, "sign_mask", None), channeled=self.input_layout.channeled
        )


def _match_layouts(source, target):
    if source.channels != target.channels:
        raise ValueError("o3/o2 channel mismatch")
    if source.channeled != target.channeled:
        raise ValueError("o3/o2 storage declarations must both be plain or channeled")


def _retained_order(mmax, maximum):
    if isinstance(mmax, bool) or not isinstance(mmax, int) or mmax < 0:
        raise ValueError("mmax must be a nonnegative integer")
    return min(mmax, max(0, maximum))


def _cartesian_permutation(layout, components):
    indices = []
    for block in layout.blocks:
        mu = block.multiplicity
        if block.irrep.l == 1:
            for component in components:
                indices.extend(
                    range(
                        block.start + component * mu, block.start + (component + 1) * mu
                    )
                )
        else:
            indices.extend(range(block.start, block.stop))
    return indices


def _o3_to_o2_plan(
    o3_irreps: Irreps, mmax: int, *, include_orders: set[int] | None = None
) -> tuple[list[int], list[float], list[tuple[int, int]], IrrepsO2]:
    r"""构造从 O(3) 完整 l_major 到标准 O(2) IrrepsO2 的索引与符号。"""
    plan = SphericalLayout.from_irreps(o3_irreps, mmax, order="m_block")
    full_label_to_idx = {
        label: idx for label, idx in zip(plan.components, plan.full_indices)
    }
    degree_offsets = [0] * (max(0, o3_irreps.lmax) + 1)
    block_copy_global = {}
    for b_idx, (mul, ir) in enumerate(o3_irreps):
        off = degree_offsets[ir.l]
        for c in range(mul):
            block_copy_global[(b_idx, c)] = off + c
        degree_offsets[ir.l] += mul

    by_m: dict[int, list] = {}
    for cs in plan.copy_sources:
        by_m.setdefault(cs.order, []).append(cs)

    perm: list[int] = []
    signs: list[float] = []
    o2_blocks: list[tuple[int, str | int]] = []
    labels_out: list[tuple[int, int]] = []

    if 0 in by_m and (include_orders is None or 0 in include_orders):
        even_copies = [cs for cs in by_m[0] if _parity_sign(cs.irrep) == 1]
        odd_copies = [cs for cs in by_m[0] if _parity_sign(cs.irrep) == -1]
        if even_copies:
            o2_blocks.append((len(even_copies), "0e"))
            for cs in even_copies:
                gcopy = block_copy_global[(cs.block, cs.copy)]
                perm.append(full_label_to_idx[(cs.irrep.l, gcopy, 0)])
                signs.append(1.0)
                labels_out.append((cs.irrep.l, gcopy))
        if odd_copies:
            o2_blocks.append((len(odd_copies), "0o"))
            for cs in odd_copies:
                gcopy = block_copy_global[(cs.block, cs.copy)]
                perm.append(full_label_to_idx[(cs.irrep.l, gcopy, 0)])
                signs.append(1.0)
                labels_out.append((cs.irrep.l, gcopy))

    for m in sorted(k for k in by_m if k > 0):
        if include_orders is not None and m not in include_orders:
            continue
        copies_m = by_m[m]
        o2_blocks.append((len(copies_m), m))
        # cos (+m) 槽位先排，sin (-m) 槽位后排
        for cs in copies_m:
            gcopy = block_copy_global[(cs.block, cs.copy)]
            s0 = _parity_sign(cs.irrep)
            if s0 == 1:
                perm.append(full_label_to_idx[(cs.irrep.l, gcopy, m)])
                signs.append(1.0)
            else:
                perm.append(full_label_to_idx[(cs.irrep.l, gcopy, -m)])
                signs.append(-1.0)
            labels_out.append((cs.irrep.l, gcopy))
        for cs in copies_m:
            gcopy = block_copy_global[(cs.block, cs.copy)]
            s0 = _parity_sign(cs.irrep)
            if s0 == 1:
                perm.append(full_label_to_idx[(cs.irrep.l, gcopy, -m)])
                signs.append(1.0)
            else:
                perm.append(full_label_to_idx[(cs.irrep.l, gcopy, m)])
                signs.append(1.0)
            labels_out.append((cs.irrep.l, gcopy))

    return perm, signs, labels_out, IrrepsO2(o2_blocks, o2=True)


# ---------------------------------------------------------------------------
# O3ToO2 / O2ToO3 (别名 SO3ToSO2 / SO2ToSO3)
# ---------------------------------------------------------------------------


class O3ToO2(_IndexRemapping):
    r"""将规范角动量系数选择并重排为 O(2) / SO(2) 实表示块。

    正频块按 `cos/sin`（先 `+m` 后 `-m`）排列。在 O(2) 模式下，
    `m = 0` 按 $s_0 = p(-1)^l$ 拆分为 `0e` 与 `0o`，
    `m > 0` 对 $s_0 = -1$ 块执行 $J$-twist 标准基化。

    Args:
        o3_irreps (Irreps | ChanneledIrreps | str | tuple): 完整来源表示。
        o2_irreps (IrrepsO2 | ChanneledIrreps | str | tuple | None): 目标表示，
            通道声明须与来源一致。
        mmax (int | None): 非负保留频率上限，实际截至 L。
    """

    def __init__(self, o3_irreps, o2_irreps=None, mmax=None, *, o2: bool | None = None):
        super().__init__()
        self.input_layout = IrrepsLayout(o3_irreps)
        self.so3_irreps = self.input_layout.irreps
        self.o3_irreps = self.so3_irreps
        C3 = self.input_layout.channels
        if mmax is not None:
            mmax = _retained_order(mmax, self.so3_irreps.lmax)
        if o2_irreps is None:
            if mmax is None:
                raise ValueError("O3ToO2: 必须提供 o2_irreps/so2_irreps 或 mmax 之一")
            if o2 is True:
                _, _, _, inferred = _o3_to_o2_plan(self.so3_irreps, mmax)
                o2_irreps = inferred
            else:
                muls = SphericalLayout.from_irreps(
                    self.so3_irreps, mmax
                ).order_multiplicities
                o2_irreps = IrrepsO2(
                    " + ".join(f"{muls[m]}x{m}" for m in range(mmax + 1))
                )
            if self.input_layout.channeled:
                o2_irreps = ChanneledIrreps(o2_irreps, C3)
        self.output_layout = IrrepsLayout(o2_irreps, group=IrrepsO2)
        _match_layouts(self.input_layout, self.output_layout)
        self.so2_irreps = self.output_layout.irreps
        self.o2_irreps = self.so2_irreps
        if self.o2_irreps.has_parity and len(self.so3_irreps) > 0 and not self.so3_irreps.has_parity:
            raise ValueError("O(2) target irreps require O(3) source irreps with parity")
        if mmax is not None and mmax != max(0, self.so2_irreps.mmax):
            raise ValueError("mmax must match the declared O2/SO2 maximum order")
        self.mmax = max(0, self.so2_irreps.mmax)
        self.num_channels = C3
        perm, signs = self._build_perm_and_signs(self.so3_irreps, self.so2_irreps)
        self.register_buffer("perm", torch.tensor(perm, dtype=torch.long))
        if signs is not None:
            self.register_buffer("sign_mask", torch.tensor(signs, dtype=torch.float64))
        else:
            self.sign_mask = None

    @staticmethod
    def _build_perm_and_signs(
        so3_irreps: Irreps, o2_irreps: IrrepsO2
    ) -> tuple[list[int], list[float] | None]:
        if not o2_irreps.has_parity:
            plan = SphericalLayout.from_irreps(
                so3_irreps, max(0, min(o2_irreps.mmax, so3_irreps.lmax)), order="m_block"
            )
            for multiplicity, ir in o2_irreps:
                expected = plan.order_multiplicities[ir.m] if ir.m <= plan.mmax else 0
                if multiplicity != expected:
                    raise ValueError(
                        f"o2_irreps {multiplicity}x{ir} inconsistent with "
                        f"o3_irreps {so3_irreps}: expected mul {expected}"
                    )
            orders = {ir.m for _, ir in o2_irreps}
            perm = [
                index
                for index, label in zip(plan.full_indices, plan.components)
                if abs(label[2]) in orders
            ]
            return perm, None

        orders = {ir.m for _, ir in o2_irreps}
        perm, signs, _, expected_irreps = _o3_to_o2_plan(
            so3_irreps,
            max(0, min(o2_irreps.mmax, so3_irreps.lmax)),
            include_orders=orders,
        )
        if expected_irreps != o2_irreps:
            raise ValueError(
                f"o2_irreps {o2_irreps} inconsistent with o3_irreps {so3_irreps}: "
                f"expected {expected_irreps}"
            )
        return perm, signs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r"""选择来源系数并形成所声明的 O(2) / SO(2) 块顺序。"""
        return self._remap(x)

    def extra_repr(self) -> str:
        return f"{self.so3_irreps} → {self.so2_irreps} | C={self.num_channels}"


class O2ToO3(_IndexRemapping):
    r"""将完整保留频率重排（并逆向去扭转）为角动量主序的保留分量。"""

    def __init__(self, o2_irreps, o3_irreps, mmax=None):
        super().__init__()
        self.input_layout = IrrepsLayout(o2_irreps, group=IrrepsO2)
        self.output_layout = IrrepsLayout(o3_irreps)
        _match_layouts(self.input_layout, self.output_layout)
        self.so2_irreps = self.input_layout.irreps
        self.o2_irreps = self.so2_irreps
        self.so3_irreps = self.output_layout.irreps
        self.o3_irreps = self.so3_irreps
        if self.o2_irreps.has_parity and len(self.so3_irreps) > 0 and not self.so3_irreps.has_parity:
            raise ValueError("O(2) source irreps require O(3) target irreps with parity")
        if mmax is None:
            self.mmax = max(0, self.so3_irreps.lmax)
        else:
            self.mmax = _retained_order(mmax, self.so3_irreps.lmax)
        self.num_channels = self.input_layout.channels
        perm, signs = self._build_perm_and_signs(
            self.so2_irreps, self.so3_irreps, self.mmax
        )
        self.register_buffer("perm", torch.tensor(perm, dtype=torch.long))
        if signs is not None:
            self.register_buffer("sign_mask", torch.tensor(signs, dtype=torch.float64))
        else:
            self.sign_mask = None

    @staticmethod
    def _build_perm_and_signs(
        o2_irreps: IrrepsO2, so3_irreps: Irreps, mmax: int
    ) -> tuple[list[int], list[float] | None]:
        if not o2_irreps.has_parity:
            plan = SphericalLayout.from_irreps(so3_irreps, mmax, order="l_major")
            seen = set()
            for multiplicity, ir in o2_irreps:
                if ir.m > mmax:
                    raise ValueError(f"o2_irreps contains |m|={ir.m} > mmax={mmax}")
                if multiplicity != plan.order_multiplicities[ir.m]:
                    raise ValueError(
                        f"o2_irreps {multiplicity}x{ir} inconsistent with "
                        f"o3_irreps {so3_irreps}: expected mul "
                        f"{plan.order_multiplicities[ir.m]}"
                    )
                seen.add(ir.m)
            missing = [
                m
                for m in range(mmax + 1)
                if m not in seen and plan.order_multiplicities[m]
            ]
            if missing:
                raise ValueError(f"o2_irreps missing |m| blocks: {missing}")
            return list(plan.component_order), None

        for _, ir in o2_irreps:
            if ir.m > mmax:
                raise ValueError(f"o2_irreps contains |m|={ir.m} > mmax={mmax}")
        fwd_perm, fwd_signs, _, expected_irreps = _o3_to_o2_plan(so3_irreps, mmax)
        if expected_irreps != o2_irreps:
            raise ValueError(
                f"o2_irreps {o2_irreps} inconsistent with o3_irreps {so3_irreps}: "
                f"expected {expected_irreps}"
            )
        reduced = SphericalLayout.from_irreps(so3_irreps, mmax, order="l_major")
        full_to_reduced = {
            full_idx: red_idx for red_idx, full_idx in enumerate(reduced.full_indices)
        }
        inv_perm = [0] * len(fwd_perm)
        inv_signs = [1.0] * len(fwd_perm)
        for o2_idx, (full_idx, sgn) in enumerate(zip(fwd_perm, fwd_signs)):
            red_idx = full_to_reduced[full_idx]
            inv_perm[red_idx] = o2_idx
            inv_signs[red_idx] = sgn
        return inv_perm, inv_signs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r"""将保留频率还原为角动量主序。"""
        return self._remap(x)

    def extra_repr(self) -> str:
        return f"{self.so2_irreps} → {self.so3_irreps} | C={self.num_channels}"


# ---------------------------------------------------------------------------
# O3ToO2Aligned / O2AlignedToO3 (别名 SO3ToSO2Aligned / SO2AlignedToSO3)
# ---------------------------------------------------------------------------


class _AlignedRotation(nn.Module):
    r"""构造时建立并共享的表示及矩阵存储计划。"""

    def __init__(
        self,
        so3_irreps,
        mmax,
        *,
        order="m_block",
        matrix_format="dense",
        coefficient_layout=None,
        o2: bool = False,
    ):
        super().__init__()
        self.feature_layout = IrrepsLayout(so3_irreps)
        self.so3_irreps = self.feature_layout.irreps
        self.o3_irreps = self.so3_irreps
        self.num_channels = self.feature_layout.channels
        if isinstance(mmax, bool) or not isinstance(mmax, int) or mmax < 0:
            raise ValueError("mmax must be a nonnegative integer")
        if matrix_format not in ("dense", "packed", "full"):
            raise ValueError("matrix_format must be dense, packed or full")
        self.mmax = min(mmax, max(0, self.so3_irreps.lmax))
        self.matrix_format = matrix_format
        self.o2 = bool(o2)
        if self.o2:
            if order != "m_block":
                raise ValueError("O(2) aligned mode requires order='m_block'")
            if coefficient_layout is not None:
                raise ValueError("O(2) aligned mode does not support custom coefficient_layout")
            if len(self.so3_irreps) > 0 and not self.so3_irreps.has_parity:
                raise ValueError("O(2) aligned mode requires O(3) irreps with parity")
        uniform = SphericalLayout.from_irreps(
            self.so3_irreps, self.mmax, order=order
        )
        if coefficient_layout is not None and (
            not isinstance(coefficient_layout, SphericalLayout)
            or coefficient_layout.source_irreps != self.so3_irreps
            or (coefficient_layout.mmax, coefficient_layout.order) != (self.mmax, order)
        ):
            raise ValueError("Coefficient layout differs from aligned source/order/M declaration")
        self.layout = uniform if coefficient_layout is None else coefficient_layout
        reduced = SphericalLayout.from_irreps(
            self.so3_irreps, self.mmax, order="l_major"
        )
        if self.o2:
            fwd_full_perm, fwd_signs, _, irreps_o2 = _o3_to_o2_plan(
                self.so3_irreps, self.mmax
            )
            full_to_red = {
                full_idx: red_idx for red_idx, full_idx in enumerate(reduced.full_indices)
            }
            permutation = [full_to_red[full_idx] for full_idx in fwd_full_perm]
            inverse = [0] * len(permutation)
            for destination, source in enumerate(permutation):
                inverse[source] = destination
            self.irreps_o2 = irreps_o2
            self.register_buffer(
                "sign_mask", torch.tensor(fwd_signs, dtype=torch.float64), persistent=False
            )
            full_indices = fwd_full_perm
            retained_indices = list(range(reduced.dim))
        else:
            selected = set(self.layout.components)
            components = tuple(
                label for label in reduced.components if label in selected
            )
            if len(components) != self.layout.dim:
                raise ValueError(
                    "Aligned retained components must be a subset of the matrix layout"
                )
            lookup = {label: i for i, label in enumerate(components)}
            permutation = [lookup[label] for label in self.layout.components]
            inverse = [0] * len(permutation)
            for destination, source in enumerate(permutation):
                inverse[source] = destination
            self.irreps_o2 = None
            self.sign_mask = None
            full_indices = self.layout.full_indices
            retained_indices = [
                index
                for index, label in enumerate(reduced.components)
                if label in selected
            ]

        for name, indices in (
            ("perm", permutation),
            ("inv_perm", inverse),
            ("full_indices", full_indices),
            ("retained_indices", retained_indices),
        ):
            self.register_buffer(
                name, torch.tensor(indices, dtype=torch.long), persistent=False
            )
        self.dim_full, self.dim_red = self.layout.full_dim, self.layout.dim
        self.uniform_reduced_dim = reduced.dim
        self.has_copy_truncation = self.dim_red != reduced.dim
        self._blocks = []
        full = reduced_offset = matrix_full = matrix_red = packed = 0
        for mu, ir in self.so3_irreps:
            d = ir.dim
            count = 2 * min(self.mmax, ir.l) + 1
            self._blocks.append(
                (mu, d, count, full, reduced_offset, matrix_full, matrix_red, packed)
            )
            full += mu * d
            reduced_offset += mu * count
            matrix_full += d
            matrix_red += count
            packed += d * count
        self.dim_full_irrep, self.dim_red_irrep = matrix_full, matrix_red
        self.flat_numel_fwd = self.flat_numel_inv = packed

    def _transform(self, x, matrix, *, inverse):
        dimension = self.dim_red if inverse else self.dim_full
        channeled = self.feature_layout.channeled
        trailing = (dimension, self.num_channels) if channeled else (dimension,)
        if x.ndim < len(trailing) + 1 or tuple(x.shape[-len(trailing) :]) != trailing:
            raise ValueError(
                f"Aligned features must have trailing shape {trailing} and a batch axis"
            )
        value = x if channeled else x.unsqueeze(-1)
        prefix = value.shape[:-2]
        full, red = self.dim_full_irrep, self.dim_red_irrep
        shape = (
            (self.dim_full, self.dim_full)
            if self.matrix_format == "full"
            else ((full, red) if inverse else (red, full))
            if self.matrix_format == "dense"
            else (self.flat_numel_inv if inverse else self.flat_numel_fwd,)
        )
        if tuple(matrix.shape) != (*prefix, *shape):
            raise ValueError(
                f"Aligned {self.matrix_format} matrix must have shape {(*prefix, *shape)}"
            )
        if self.matrix_format == "full":
            if inverse:
                value = _apply_sign(value, self.sign_mask, channeled=True)
            operator = gather_axis(matrix, self.full_indices, dim=-1 if inverse else -2)
            output = torch.matmul(operator, value)
            if not inverse:
                output = _apply_sign(output, self.sign_mask, channeled=True)
        else:
            if inverse:
                value = _apply_sign(value, self.sign_mask, channeled=True)
                value = gather_axis(value, self.inv_perm, dim=-2)
                if self.has_copy_truncation:
                    value = overwrite_axis(
                        value.new_zeros(*prefix, self.uniform_reduced_dim, self.num_channels),
                        self.retained_indices,
                        value,
                        dim=-2,
                    )
            parts = []
            for mu, d, count, fs, rs, dfs, drs, offset in self._blocks:
                if self.matrix_format == "dense":
                    block = (
                        matrix[..., dfs : dfs + d, drs : drs + count]
                        if inverse
                        else matrix[..., drs : drs + count, dfs : dfs + d]
                    )
                else:
                    block = matrix[..., offset : offset + d * count].reshape(
                        *prefix, *((d, count) if inverse else (count, d))
                    )
                features = (
                    value[..., rs : rs + mu * count, :]
                    if inverse
                    else value[..., fs : fs + mu * d, :]
                )
                features = features.reshape(
                    *prefix, count if inverse else d, mu * self.num_channels
                )
                parts.append(
                    torch.matmul(block, features).reshape(
                        *prefix, mu * (d if inverse else count), self.num_channels
                    )
                )
            output = (
                torch.cat(parts, dim=-2)
                if parts
                else value.square() + matrix.square().sum() * 0
            )
            if not inverse:
                if self.has_copy_truncation:
                    output = gather_axis(output, self.retained_indices, dim=-2)
                output = gather_axis(output, self.perm, dim=-2)
                output = _apply_sign(output, self.sign_mask, channeled=True)
        return output if channeled else output.squeeze(-1)

    def extra_repr(self):
        return (
            f"{self.so3_irreps} | M={self.mmax} | C={self.num_channels} | "
            f"{self.layout.order} | {self.matrix_format} | o2={self.o2}"
        )


class O3ToO2Aligned(_AlignedRotation):
    r"""旋转完整系数并保留声明的局部 O(2) / SO(2) 布局。"""

    def forward(self, x, D_fwd):
        r"""应用声明的矩阵格式，再按固定计划选择保留行（及 O(2) J-twist）。"""
        return self._transform(x, D_fwd, inverse=False)


class O2AlignedToO3(_AlignedRotation):
    r"""通过显式逆向矩阵将声明的局部 O(2) / SO(2) 布局恢复至完整空间。"""

    def forward(self, x_m, D_inv):
        r"""应用固定保留列计划（及 O(2) 逆 J-twist）和声明的逆向变换。"""
        return self._transform(x_m, D_inv, inverse=True)


SO3ToSO2 = O3ToO2
SO2ToSO3 = O2ToO3
SO3ToSO2Aligned = O3ToO2Aligned
SO2AlignedToSO3 = O2AlignedToO3


# ---------------------------------------------------------------------------
# ToEuc / FromEuc（l=1 块分量序重排）
# ---------------------------------------------------------------------------


class ToEuc(_IndexRemapping):
    r"""将一阶表示系数由 y/z/x 顺序改为 xyz 顺序。"""

    def __init__(self, irreps):
        super().__init__()
        self.input_layout = IrrepsLayout(irreps)
        self.irreps = self.input_layout.irreps
        self.num_channels = self.input_layout.channels
        self.register_buffer(
            "perm",
            torch.tensor(
                _cartesian_permutation(self.input_layout, (2, 0, 1)), dtype=torch.long
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._remap(x)

    def extra_repr(self) -> str:
        return f"{self.irreps} | C={self.num_channels}"


class FromEuc(_IndexRemapping):
    r"""将一阶 xyz 分量改为实表示的 y/z/x 顺序。"""

    def __init__(self, irreps):
        super().__init__()
        self.input_layout = IrrepsLayout(irreps)
        self.irreps = self.input_layout.irreps
        self.num_channels = self.input_layout.channels
        self.register_buffer(
            "perm",
            torch.tensor(
                _cartesian_permutation(self.input_layout, (1, 2, 0)), dtype=torch.long
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._remap(x)

    def extra_repr(self) -> str:
        return f"{self.irreps} | C={self.num_channels}"
