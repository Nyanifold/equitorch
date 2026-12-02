r"""DeePTB-E3 轨道基组、上三角壳层对与约化矩阵元（RME）索引规划。

所有索引与掩码表均以纯 Python 容器（`list[int]`、`list[bool]`、`tuple`）表示，
不在表示规格层创建或持有任何 `torch.Tensor`。支持字符串基组（如 `"2s2p1d"`）
与壳层列表基组（如 `["2s", "2p", "3d"]`），覆盖 `s(0)` 至 `g(4)` 轨道
（最高耦合角动量 $L_{\max} = 8$）。
"""

from __future__ import annotations

from collections.abc import Mapping
import re

from ....constants.elements import SYMBOL_TO_ATOMIC_NUMBER
from ....irreps import Irrep, Irreps, IrrepsOrderPlan

#: 支持的轨道角动量符号（按 $l = 0, 1, 2, 3, 4$ 升序排列）。
ORBITAL_SYMBOLS: tuple[str, ...] = ("s", "p", "d", "f", "g")

#: 轨道字母到角量子数 $l$ 的映射。
ORBITAL_TO_L: dict[str, int] = {sym: idx for idx, sym in enumerate(ORBITAL_SYMBOLS)}

#: 角量子数 $l$ 到轨道字母的映射。
L_TO_ORBITAL: dict[int, str] = {idx: sym for idx, sym in enumerate(ORBITAL_SYMBOLS)}

_STRING_ORB_PATTERN = re.compile(r"[1-9][0-9]*[A-Za-z]")
_LETTER_PATTERN = re.compile(r"[A-Za-z]")
_SHELL_KEY_PATTERN = re.compile(r"[1-9*]")


def _parse_orbital_letter(shell_name: str) -> str:
    letters = _LETTER_PATTERN.findall(shell_name)
    if len(letters) != 1 or letters[0] not in ORBITAL_TO_L:
        raise ValueError(
            f"Unsupported orbital shell {shell_name!r}; expected one of {ORBITAL_SYMBOLS}"
        )
    return letters[0]


def _shell_sort_key(shell_name: str) -> tuple[int, str]:
    orb = _parse_orbital_letter(shell_name)
    shell_ids = _SHELL_KEY_PATTERN.findall(shell_name)
    return (ORBITAL_TO_L[orb], shell_ids[0] if shell_ids else "0")


class OrbitalPairSpec:
    r"""DeePTB-E3 轨道基组与上三角约化矩阵元（RME）布局规格。

    将各元素的字符串或列表轨道基组统一规范化为覆盖全部物种的公共基组
    `full_basis`，按 $(l_1, l_2)$ 上三角顺序排列壳层对，并生成规范 `ir_mul`
    耦合不可约表示 `orbpair_irreps` 与原版上三角 RME / 展开轨道块之间的纯
    Python 索引计划。

    数学定义为

    $$
    \mathcal{I}_{\text{pair}} = \bigoplus_{\alpha \le \beta}
    \bigoplus_{l_3 = |l_\alpha - l_\beta|}^{l_\alpha + l_\beta}
    \bigl(l_3,\ (-1)^{l_\alpha + l_\beta}\bigr),
    \qquad
    D_{\text{RME}} = \frac{1}{2}\left(N_{\text{orb}}^2 + \sum_{\alpha}(2l_\alpha + 1)^2\right).
    $$

    Args:
        basis (Mapping[str, str | list[str]]): 化学符号到轨道基组的映射，如
            `{"H": "2s1p", "C": "2s2p1d"}` 或 `{"H": ["1s", "2s", "2p"]}`。
            字符串形式 `"2s1p"` 表示 2 个 `s` 与 1 个 `p` 壳层；列表形式按壳层名
            直接声明。所有元素须统一使用字符串或列表形式。
        chemical_symbol_to_type (Mapping[str, int] | None): 可选显式物种编号映射
            （值须为 `0..num_types-1` 的连续整数）；为 `None` 时按原子序数 $Z$
            升序自动编号（与原版 DeePTB `OrbitalMapper` 一致）。

    Attributes:
        basis (dict[str, list[str]]): 规范化并排序后的每元素壳层列表。
        type_names (tuple[str, ...]): 按物种索引排序的化学符号元组。
        chemical_symbol_to_type (dict[str, int]): 化学符号到物种索引的映射。
        type_to_chemical_symbol (dict[int, str]): 物种索引到化学符号的映射。
        atomic_numbers (tuple[int, ...]): 各物种索引对应的原子序数 $Z$。
        num_types (int): 物种总数。
        bond_types (tuple[str, ...]): 有向键类型 `"A-B"` 元组，索引为 `ai * num_types + bi`。
        bond_to_type (dict[str, int]): 有向键类型字符串到编号的映射。
        orbtype_count (dict[str, int]): 公共基组中各轨道角动量 `s..g` 的壳层数。
        full_basis (tuple[str, ...]): 公共基组壳层名元组，如 `("1s", "2s", "1p", ...)`。
        full_basis_norb (int): 公共基组总磁量子数轨道数 $N_{\text{orb}}$。
        reduced_matrix_element (int): 上三角 RME 与展开块总维数 $D_{\text{RME}}$。
        atom_norb (list[int]): 各物种的实际轨道数（纯 Python `list[int]`）。
        pair_types (tuple[str, ...]): 出现的上三角角动量对类型（如 `"s-s"`, `"s-p"`, ...）。
        pair_type_angular_momenta (dict[str, tuple[int, int]]): 各对类型对应的 `(l1, l2)`。
        pair_type_counts (dict[str, int]): 各对类型包含的上三角壳层对数量。
        orbpairtype_maps (dict[str, slice]): 各对类型在上三角打包张量中的切片。
        orbpair_maps (dict[str, slice]): 各公共壳层对 `"1s-1p"` 在打包张量中的切片。
        orbital_maps (dict[str, dict[str, slice]]): 各物种在自身轨道轴上的壳层切片。
        raw_orbpair_blocks (tuple[tuple[int, Irrep], ...]): 与原版 `idp.orbpair_irreps`
            完全同序的未排序、未合并 `(1, Irrep)` 块序列。
        orbpair_irreps (Irreps): 规范化排序并合并后的 $O(3)$ 不可约表示。
        rme_order_plan (IrrepsOrderPlan): 原版 `mul_ir` RME 与规范 `ir_mul` RME 间的置换计划。
        pair_type_canonical_indices (dict[str, list[int]]): 各对类型从规范 `ir_mul`
            RME 收集到 `(n_pairs, (2*l1+1)*(2*l2+1))` 耦合顺序的索引列表。
        mask_to_basis (list[list[bool]]): 形状 `(num_types, full_basis_norb)` 的有效轨道掩码。
        mask_to_nrme (list[list[bool]]): 形状 `(num_types, reduced_matrix_element)` 的节点 RME 掩码。
        mask_to_erme (list[list[bool]]): 形状 `(num_types**2, reduced_matrix_element)` 的边 RME 掩码。
    """

    def __init__(
        self,
        basis: Mapping[str, str | list[str]],
        *,
        chemical_symbol_to_type: Mapping[str, int] | None = None,
    ) -> None:
        if not isinstance(basis, Mapping) or len(basis) == 0:
            raise ValueError("basis must be a non-empty mapping from element symbol to orbitals")

        for sym in basis:
            if sym not in SYMBOL_TO_ATOMIC_NUMBER:
                raise ValueError(f"Unknown chemical symbol {sym!r} in basis")

        if chemical_symbol_to_type is not None:
            if set(chemical_symbol_to_type.keys()) != set(basis.keys()):
                raise ValueError("chemical_symbol_to_type keys must match basis keys")
            values = list(chemical_symbol_to_type.values())
            if set(values) != set(range(len(basis))):
                raise ValueError(
                    "chemical_symbol_to_type values must be contiguous integers 0..num_types-1"
                )
            sym_to_type = {str(k): int(v) for k, v in chemical_symbol_to_type.items()}
            type_names_list = [""] * len(sym_to_type)
            for sym, tid in sym_to_type.items():
                type_names_list[tid] = sym
            type_names = tuple(type_names_list)
        else:
            sorted_syms = sorted(basis.keys(), key=lambda s: SYMBOL_TO_ATOMIC_NUMBER[s])
            type_names = tuple(sorted_syms)
            sym_to_type = {sym: idx for idx, sym in enumerate(type_names)}

        self.type_names: tuple[str, ...] = type_names
        self.chemical_symbol_to_type: dict[str, int] = sym_to_type
        self.type_to_chemical_symbol: dict[int, str] = {
            idx: sym for sym, idx in sym_to_type.items()
        }
        self.atomic_numbers: tuple[int, ...] = tuple(
            SYMBOL_TO_ATOMIC_NUMBER[sym] for sym in type_names
        )
        self.num_types: int = len(type_names)

        # Build directed bond-type mapping matching DeePTB BondMapper (ai * num_types + bi)
        bond_types = [""] * (self.num_types * self.num_types)
        for asym, ai in sym_to_type.items():
            for bsym, bi in sym_to_type.items():
                bond_types[ai * self.num_types + bi] = f"{asym}-{bsym}"
        self.bond_types: tuple[str, ...] = tuple(bond_types)
        self.bond_to_type: dict[str, int] = {bt: i for i, bt in enumerate(self.bond_types)}
        self.type_to_bond: dict[int, str] = {i: bt for i, bt in enumerate(self.bond_types)}

        # Parse string or list basis definitions
        first_spec = basis[type_names[0]]
        orbtype_count: dict[str, int] = {sym: 0 for sym in ORBITAL_SYMBOLS}
        normalized_basis: dict[str, list[str]] = {}

        if isinstance(first_spec, str):
            for sym in type_names:
                spec = basis[sym]
                if not isinstance(spec, str):
                    raise TypeError("All entries in basis must consistently be str or list[str]")
                letters = [ch for ch in spec if ch.isalpha()]
                if len(letters) != len(set(letters)):
                    raise ValueError(f"Duplicate orbital letters in basis {spec!r} for {sym}")
                tokens = _STRING_ORB_PATTERN.findall(spec)
                if "".join(tokens) != spec or len(tokens) == 0:
                    raise ValueError(f"Invalid string orbital basis {spec!r} for {sym}")
                counts_for_atom: dict[str, int] = {}
                for tok in tokens:
                    orb = tok[-1]
                    if orb not in ORBITAL_TO_L:
                        raise ValueError(
                            f"Unsupported orbital {orb!r} in basis {spec!r}; supported: {ORBITAL_SYMBOLS}"
                        )
                    cnt = int(tok[:-1])
                    counts_for_atom[orb] = cnt
                    if cnt > orbtype_count[orb]:
                        orbtype_count[orb] = cnt
                shells: list[str] = []
                for orb in ORBITAL_SYMBOLS:
                    if orb in counts_for_atom:
                        shells.extend(f"{i}{orb}" for i in range(1, counts_for_atom[orb] + 1))
                normalized_basis[sym] = shells
        elif isinstance(first_spec, (list, tuple)):
            for sym in type_names:
                spec = basis[sym]
                if not isinstance(spec, (list, tuple)) or len(spec) == 0:
                    raise TypeError("All entries in basis must consistently be str or non-empty list[str]")
                per_atom_counts = {orb: 0 for orb in ORBITAL_SYMBOLS}
                shells = []
                for shell_name in spec:
                    if not isinstance(shell_name, str):
                        raise TypeError(f"Orbital shell names must be str, got {type(shell_name)}")
                    orb = _parse_orbital_letter(shell_name)
                    per_atom_counts[orb] += 1
                    shells.append(shell_name)
                for orb, cnt in per_atom_counts.items():
                    if cnt > orbtype_count[orb]:
                        orbtype_count[orb] = cnt
                normalized_basis[sym] = sorted(shells, key=_shell_sort_key)
        else:
            raise TypeError(
                f"basis values must be str or list[str], got {type(first_spec)}"
            )

        self.basis: dict[str, list[str]] = normalized_basis
        self.orbtype_count: dict[str, int] = orbtype_count

        # Public full basis covering all species
        full_basis: list[str] = []
        full_basis_norb = 0
        total_onsite_block_elements = 0
        for orb in ORBITAL_SYMBOLS:
            cnt = orbtype_count[orb]
            dim_l = 2 * ORBITAL_TO_L[orb] + 1
            full_basis_norb += cnt * dim_l
            total_onsite_block_elements += cnt * dim_l * dim_l
            full_basis.extend(f"{i}{orb}" for i in range(1, cnt + 1))

        self.full_basis: tuple[str, ...] = tuple(full_basis)
        self.full_basis_norb: int = full_basis_norb
        self.reduced_matrix_element: int = (
            full_basis_norb * full_basis_norb + total_onsite_block_elements
        ) // 2

        # Per-species basis <-> full_basis maps & orbital slices
        basis_to_full: dict[str, dict[str, str]] = {}
        full_to_basis: dict[str, dict[str, str]] = {}
        orbital_maps: dict[str, dict[str, slice]] = {}
        atom_norb = [0] * self.num_types
        for sym in type_names:
            tid = sym_to_type[sym]
            seen = {orb: 0 for orb in ORBITAL_SYMBOLS}
            b2f: dict[str, str] = {}
            f2b: dict[str, str] = {}
            omap: dict[str, slice] = {}
            cursor = 0
            for shell_name in normalized_basis[sym]:
                orb = _parse_orbital_letter(shell_name)
                seen[orb] += 1
                full_name = f"{seen[orb]}{orb}"
                b2f[shell_name] = full_name
                f2b[full_name] = shell_name
                width = 2 * ORBITAL_TO_L[orb] + 1
                omap[shell_name] = slice(cursor, cursor + width)
                cursor += width
            basis_to_full[sym] = b2f
            full_to_basis[sym] = f2b
            orbital_maps[sym] = omap
            atom_norb[tid] = cursor

        self.basis_to_full_basis: dict[str, dict[str, str]] = basis_to_full
        self.full_basis_to_basis: dict[str, dict[str, str]] = full_to_basis
        self.orbital_maps: dict[str, dict[str, slice]] = orbital_maps
        self.atom_norb: list[int] = atom_norb

        # Full-basis shell slices
        full_orbital_maps: dict[str, slice] = {}
        cursor = 0
        for full_name in self.full_basis:
            l_val = ORBITAL_TO_L[full_name[-1]]
            width = 2 * l_val + 1
            full_orbital_maps[full_name] = slice(cursor, cursor + width)
            cursor += width
        self.full_orbital_maps: dict[str, slice] = full_orbital_maps

        # Upper-triangular pairtype maps and shell-pair maps (exact DeePTB order)
        orbpairtype_maps: dict[str, slice] = {}
        pair_type_angular_momenta: dict[str, tuple[int, int]] = {}
        pair_type_counts: dict[str, int] = {}
        raw_blocks: list[tuple[int, Irrep]] = []
        cursor = 0
        for i_idx, io in enumerate(ORBITAL_SYMBOLS):
            if orbtype_count[io] == 0:
                continue
            for jo in ORBITAL_SYMBOLS[i_idx:]:
                if orbtype_count[jo] == 0:
                    continue
                pair_type = f"{io}-{jo}"
                l1, l2 = ORBITAL_TO_L[io], ORBITAL_TO_L[jo]
                n_rme = (2 * l1 + 1) * (2 * l2 + 1)
                if io == jo:
                    n_pairs = orbtype_count[io] * (orbtype_count[io] + 1) // 2
                else:
                    n_pairs = orbtype_count[io] * orbtype_count[jo]
                span = n_pairs * n_rme
                orbpairtype_maps[pair_type] = slice(cursor, cursor + span)
                pair_type_angular_momenta[pair_type] = (l1, l2)
                pair_type_counts[pair_type] = n_pairs
                parity = (-1) ** (l1 + l2)
                pair_irreps = [
                    (1, Irrep(l3, parity)) for l3 in range(abs(l1 - l2), l1 + l2 + 1)
                ]
                raw_blocks.extend(pair_irreps * n_pairs)
                cursor += span

        self.pair_types: tuple[str, ...] = tuple(orbpairtype_maps.keys())
        self.pair_type_angular_momenta: dict[str, tuple[int, int]] = pair_type_angular_momenta
        self.pair_type_counts: dict[str, int] = pair_type_counts
        self.orbpairtype_maps: dict[str, slice] = orbpairtype_maps

        # Shell-pair maps (e.g. "1s-1p" -> slice)
        orbpair_maps: dict[str, slice] = {}
        for i_idx, io in enumerate(self.full_basis):
            ir = int(io[:-1])
            iio = io[-1]
            l1 = ORBITAL_TO_L[iio]
            for jo in self.full_basis[i_idx:]:
                jr = int(jo[:-1])
                jjo = jo[-1]
                l2 = ORBITAL_TO_L[jjo]
                n_feat = (2 * l1 + 1) * (2 * l2 + 1)
                pt_start = orbpairtype_maps[f"{iio}-{jjo}"].start
                if iio == jjo:
                    pair_idx = ((2 * orbtype_count[jjo] + 2 - ir) * (ir - 1)) // 2 + (jr - ir)
                else:
                    pair_idx = (ir - 1) * orbtype_count[jjo] + (jr - 1)
                start = pt_start + n_feat * pair_idx
                orbpair_maps[f"{io}-{jo}"] = slice(start, start + n_feat)
        self.orbpair_maps: dict[str, slice] = orbpair_maps

        # Canonical coupled irreps & order plan between raw mul_ir RME and canonical ir_mul RME
        self.raw_orbpair_blocks: tuple[tuple[int, Irrep], ...] = tuple(raw_blocks)
        self.rme_order_plan: IrrepsOrderPlan = IrrepsOrderPlan(
            self.raw_orbpair_blocks, storage="mul_ir"
        )
        self.orbpair_irreps: Irreps = self.rme_order_plan.canonical_irreps

        # Per pair_type indices from canonical ir_mul -> raw pairtype RME order
        # Note: rme_order_plan.from_canonical[raw_idx] gives the canonical ir_mul index!
        pair_type_canonical_indices: dict[str, list[int]] = {}
        for pair_type, sli in self.orbpairtype_maps.items():
            pair_type_canonical_indices[pair_type] = [
                self.rme_order_plan.from_canonical[pos]
                for pos in range(sli.start, sli.stop)
            ]
        self.pair_type_canonical_indices: dict[str, list[int]] = pair_type_canonical_indices

        # Masks (pure Python list[list[bool]])
        mask_to_basis = [[False] * self.full_basis_norb for _ in range(self.num_types)]
        for sym in type_names:
            tid = sym_to_type[sym]
            present = set(basis_to_full[sym].values())
            for full_name in self.full_basis:
                if full_name in present:
                    sli = full_orbital_maps[full_name]
                    for pos in range(sli.start, sli.stop):
                        mask_to_basis[tid][pos] = True
        self.mask_to_basis: list[list[bool]] = mask_to_basis

        mask_to_nrme = [[False] * self.reduced_matrix_element for _ in range(self.num_types)]
        for sym in type_names:
            tid = sym_to_type[sym]
            shells = normalized_basis[sym]
            for io in shells:
                iof = basis_to_full[sym][io]
                for jo in shells:
                    jof = basis_to_full[sym][jo]
                    sli = orbpair_maps.get(f"{iof}-{jof}")
                    if sli is not None:
                        for pos in range(sli.start, sli.stop):
                            mask_to_nrme[tid][pos] = True
        self.mask_to_nrme: list[list[bool]] = mask_to_nrme

        mask_to_erme = [
            [False] * self.reduced_matrix_element for _ in range(len(self.bond_types))
        ]
        for b_idx, bt in enumerate(self.bond_types):
            asym, bsym = bt.split("-")
            for io in normalized_basis[asym]:
                iof = basis_to_full[asym][io]
                for jo in normalized_basis[bsym]:
                    jof = basis_to_full[bsym][jo]
                    sli = orbpair_maps.get(f"{iof}-{jof}")
                    if sli is None:
                        sli = orbpair_maps.get(f"{jof}-{iof}")
                    if sli is not None:
                        for pos in range(sli.start, sli.stop):
                            mask_to_erme[b_idx][pos] = True
        self.mask_to_erme: list[list[bool]] = mask_to_erme

    @property
    def max_orbital_l(self) -> int:
        """返回基组中出现的最大单轨道角动量 $l_{\\mathrm{orb}}$。"""
        return max(ORBITAL_TO_L[orb] for orb, cnt in self.orbtype_count.items() if cnt > 0)

    @property
    def max_coupled_l(self) -> int:
        """返回上三角壳层对耦合后的最高角动量 $L_{\\mathrm{pair}}$。"""
        return self.orbpair_irreps.lmax

    def raw_copy_to_canonical_copy_perm(self) -> tuple[list[int], list[int]]:
        r"""返回原版 `orbpair_irreps` 副本到规范 `orbpair_irreps` 副本的索引置换。

        Returns:
            tuple[list[int], list[int]]:
                - `scale_perm`: 长度 `orbpair_irreps.num_irreps`，将原版 `scales`
                  （按 `raw_orbpair_blocks` 排列）重排至规范 `orbpair_irreps` 副本顺序。
                - `shift_perm`: 长度 `orbpair_irreps.get_mul(0, 1)`，将原版 `0e` `shifts`
                  重排至规范 `0e` 副本顺序。
        """
        raw_copy_lookup: dict[tuple[str, int], int] = {}
        raw_0e_lookup: dict[int, int] = {}
        scalar_idx = 0
        for raw_idx, ((mul, ir), (c_start, c_stop)) in enumerate(
            zip(self.rme_order_plan.blocks, self.rme_order_plan.copy_ranges)
        ):
            assert mul == 1 and c_stop - c_start == 1
            raw_copy_lookup[(str(ir), c_start)] = raw_idx
            if ir.l == 0 and ir.p == 1:
                raw_0e_lookup[c_start] = scalar_idx
                scalar_idx += 1

        scale_perm: list[int] = []
        shift_perm: list[int] = []
        for mul, ir in self.orbpair_irreps:
            key = str(ir)
            for c in range(mul):
                scale_perm.append(raw_copy_lookup[(key, c)])
                if ir.l == 0 and ir.p == 1:
                    shift_perm.append(raw_0e_lookup[c])
        return scale_perm, shift_perm

    def upper_triangle_unpack_indices(self) -> tuple[list[int], list[int], list[int]]:
        r"""返回将上三角打包块写入 `(full_basis_norb, full_basis_norb)` 矩阵的索引。

        Returns:
            tuple[list[int], list[int], list[int]]:
                - `src_indices`: 打包向量 `(..., reduced_matrix_element)` 中的源位置。
                - `dst_row`: 对应目标行索引（`0..full_basis_norb-1`）。
                - `dst_col`: 对应目标列索引（`0..full_basis_norb-1`）。
        """
        src_indices: list[int] = []
        dst_row: list[int] = []
        dst_col: list[int] = []
        for i_idx, io in enumerate(self.full_basis):
            l1 = ORBITAL_TO_L[io[-1]]
            sli_i = self.full_orbital_maps[io]
            for jo in self.full_basis[i_idx:]:
                l2 = ORBITAL_TO_L[jo[-1]]
                sli_j = self.full_orbital_maps[jo]
                sli_pair = self.orbpair_maps[f"{io}-{jo}"]
                d1, d2 = 2 * l1 + 1, 2 * l2 + 1
                for m1 in range(d1):
                    for m2 in range(d2):
                        src_indices.append(sli_pair.start + m1 * d2 + m2)
                        dst_row.append(sli_i.start + m1)
                        dst_col.append(sli_j.start + m2)
        return src_indices, dst_row, dst_col

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, OrbitalPairSpec):
            return NotImplemented
        return (
            self.basis == other.basis
            and self.chemical_symbol_to_type == other.chemical_symbol_to_type
        )

    def __repr__(self) -> str:
        return (
            f"OrbitalPairSpec(species={self.type_names}, "
            f"full_basis_norb={self.full_basis_norb}, "
            f"rme={self.reduced_matrix_element}, "
            f"orbpair_irreps={self.orbpair_irreps})"
        )
