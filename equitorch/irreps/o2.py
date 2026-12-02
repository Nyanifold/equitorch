r"""按非负频率（及可选 O(2) 宇称）标记的二维正交/旋转实不可约表示。

零频表示为一维标量（SO(2) 为 `0`；O(2) 分为真标量 `0e` 与赝标量 `0o`），
正频表示为余弦、正弦二维对（`cos/sin` 顺序，即 `+m` 在前、`-m` 在后）。
`IrrepO2` 保存频率与宇称标签，`IrrepsO2` 保存按频率与宇称排序合并的
带副本数直和，并严格禁止在同一个表示或模块中混用 SO(2) 与 O(2)。
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Iterator, Sequence, Union


def _parse_irrep_o2_token(token: str) -> "IrrepO2":
    s = token.strip()
    if not s:
        raise ValueError(f"Empty O(2)/SO(2) irrep token: {token!r}")
    if s.endswith(("e", "o")):
        p = 1 if s[-1] == "e" else -1
        m_str = s[:-1].strip()
        if not m_str:
            raise ValueError(f"Invalid irrep token: {token!r}")
        m = int(m_str)
        if m != 0:
            raise ValueError(
                f"Only m=0 carries parity in O(2); got {token!r}"
            )
        return IrrepO2(0, p)
    return IrrepO2(int(s), 0)


@dataclass(frozen=True, slots=True, init=False, eq=False, repr=False)
class IrrepO2:
    r"""不可变 O(2) / SO(2) 实不可约表示标签。

    标签由非负整数 `m` 与宇称 `p` 组成：
    - `SO(2)`：`p = 0`（无宇称），`m = 0` 维数为 1，`m >= 1` 为 `(cos, sin)` 二维对。
    - `O(2)`：`m = 0` 分为 `0e`（`p = +1`，真标量）与 `0o`（`p = -1`，赝标量）；
      `m >= 1` 只有唯一一类二维不可约表示（`p = 0`）。

    数学定义为

    $$
    \begin{gathered}
    \rho_m(Q)=\begin{cases}
    1,&m=0,\,p\in\{0,+1\},\\
    \det Q,&m=0,\,p=-1,\\
    \begin{pmatrix}\cos(m\phi)&-(\det Q)\sin(m\phi)\\\sin(m\phi)&(\det Q)\cos(m\phi)\end{pmatrix},&m>0,
    \end{cases}
    \quad d_m=1+\mathbf{1}_{m>0}
    \end{gathered}
    $$

    Attributes:
        m (int): 角频率 `|m|`。
        p (int): 宇称标记（`0` 无宇称，`+1` 为 `0e`，`-1` 为 `0o`）。
    """

    m: int
    p: int

    def __init__(self, m: int | str, p: int = 0):
        if isinstance(m, str):
            if p != 0:
                raise ValueError("Cannot pass both string spec and nonzero parity p")
            parsed = _parse_irrep_o2_token(m)
            object.__setattr__(self, "m", parsed.m)
            object.__setattr__(self, "p", parsed.p)
            return
        if isinstance(m, bool) or not isinstance(m, int) or m < 0:
            raise ValueError(f"m must be a nonnegative integer, got {m!r}")
        if isinstance(p, bool) or p not in (0, 1, -1):
            raise ValueError(f"p must be 0, +1, or -1, got {p!r}")
        if m > 0 and p != 0:
            raise ValueError(
                f"Only m=0 carries parity in O(2); got m={m}, p={p}"
            )
        object.__setattr__(self, "m", m)
        object.__setattr__(self, "p", p)

    @property
    def dim(self) -> int:
        r"""返回维数，m=0 为 1，m>=1 为 2。"""
        return 1 if self.m == 0 else 2

    def __repr__(self) -> str:
        if self.m == 0 and self.p == 1:
            return "0e"
        if self.m == 0 and self.p == -1:
            return "0o"
        return str(self.m)

    def __eq__(self, other) -> bool:
        if not isinstance(other, IrrepO2):
            return NotImplemented
        return self.m == other.m and self.p == other.p

    def __hash__(self) -> int:
        return hash((self.m, self.p))

    def __lt__(self, other: "IrrepO2") -> bool:
        return (self.m, -self.p) < (other.m, -other.p)


# ---------------------------------------------------------------------------
# IrrepsO2
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, init=False, eq=False, repr=False)
class IrrepsO2:
    r"""不可变有序 O(2) / SO(2) 实表示集合。

    内部采用不可变 `tuple[tuple[int, IrrepO2], ...]`。基序为
    `[1, cos x, sin x, cos 2x, sin 2x, ...]`，按 `m` 升序（`m=0` 时 `0e` 在 `0o` 前），
    各正频块内余弦（`+m`）在前、正弦（`-m`）在后。
    支持 `"o2:"` 与 `"so2:"` 前缀语法糖，且严格禁止在同一个表示中混用 SO(2) 与 O(2)。

    Args:
        irreps (str | int | IrrepsO2 | typing.Sequence): 频率声明。
            非负整数 `k` 生成从 `0` 到 `k` 的全部不可约表示（`SO(2)` 为
            `0+1+...+k`；`o2=True` 时为 `0e+0o+1+...+k`）。
            字符串支持 `"o2:4x0e + 2x0o + 3x1"`、`"so2:4x0 + 3x1"` 或无前缀形式；
            `O(2)` 模式下字符串与集合中禁止出现无宇称的裸 `0`，须显式写 `0e` 或 `0o`。
        o2 (bool | None): 显式指定群类型（`True` 为 O(2)，`False` 为 SO(2)，
            `None` 由前缀或 `0e/0o` 自动推断）。
    """

    _irreps: tuple[tuple[int, IrrepO2], ...]
    has_parity: bool

    def __init__(
        self,
        irreps: Union[
            str,
            int,
            "IrrepsO2",
            Sequence[Union[tuple[int, IrrepO2], tuple[int, int], tuple[int, str]]],
        ],
        *,
        o2: bool | None = None,
    ):
        pairs, has_parity = self._parse(irreps, o2=o2)
        object.__setattr__(self, "_irreps", tuple(pairs))
        object.__setattr__(self, "has_parity", has_parity)

    @property
    def group_name(self) -> str:
        r"""返回所属群名称 `'O2'` 或 `'SO2'`。"""
        return "O2" if self.has_parity else "SO2"

    def _parse(
        self, irreps, *, o2: bool | None
    ) -> tuple[list[tuple[int, IrrepO2]], bool]:
        if isinstance(irreps, str):
            return self._parse_string(irreps, o2=o2)
        if isinstance(irreps, IrrepsO2):
            if o2 is not None and o2 != irreps.has_parity:
                raise ValueError(
                    f"Cannot mix SO(2) and O(2) irreps (got has_parity={irreps.has_parity}, o2={o2})"
                )
            return list(irreps._irreps), irreps.has_parity
        if isinstance(irreps, int):
            if isinstance(irreps, bool) or irreps < 0:
                raise ValueError("Maximum frequency must be a nonnegative integer")
            has_parity = bool(o2) if o2 is not None else False
            if has_parity:
                return [
                    (1, IrrepO2(0, 1)),
                    (1, IrrepO2(0, -1)),
                ] + [(1, IrrepO2(m, 0)) for m in range(1, irreps + 1)], True
            return [(1, IrrepO2(0, 0))] + [
                (1, IrrepO2(m, 0)) for m in range(1, irreps + 1)
            ], False
        return self._parse_collection(irreps, o2=o2)

    def _parse_string(
        self, s: str, *, o2: bool | None
    ) -> tuple[list[tuple[int, IrrepO2]], bool]:
        raw = s.strip()
        lower = raw.lower()
        prefix_o2: bool | None = None
        if lower.startswith("o2:"):
            prefix_o2 = True
            raw = raw[3:].strip()
        elif lower.startswith("so2:"):
            prefix_o2 = False
            raw = raw[4:].strip()
        if prefix_o2 is not None and o2 is not None and prefix_o2 != o2:
            raise ValueError(
                f"Conflicting group prefix and o2 flag for {s!r} (o2={o2})"
            )
        target_o2 = prefix_o2 if prefix_o2 is not None else o2
        if not raw:
            if target_o2 is None:
                raise ValueError(f"Empty IrrepsO2 string: {s!r}")
            return [], target_o2
        parts = [p.strip() for p in raw.split("+") if p.strip()]
        if not parts:
            raise ValueError(f"Empty IrrepsO2 string: {s!r}")
        parsed = []
        for p in parts:
            if "x" not in p:
                parsed.append((1, _parse_irrep_o2_token(p)))
                continue
            mul_str, ir_str = p.split("x", 1)
            parsed.append((int(mul_str), _parse_irrep_o2_token(ir_str)))
        return self._finalize(parsed, o2=target_o2, check_sort=True)

    def _parse_collection(
        self, items, *, o2: bool | None
    ) -> tuple[list[tuple[int, IrrepO2]], bool]:
        parsed = []
        for item in items:
            if isinstance(item, tuple) and len(item) == 2:
                mul, m_or_ir = item
                if isinstance(m_or_ir, IrrepO2):
                    parsed.append((mul, m_or_ir))
                elif isinstance(m_or_ir, int):
                    parsed.append((mul, IrrepO2(m_or_ir, 0)))
                elif isinstance(m_or_ir, str):
                    parsed.append((mul, _parse_irrep_o2_token(m_or_ir)))
                else:
                    raise ValueError(f"Invalid O(2)/SO(2) irrep spec: {item!r}")
            else:
                raise ValueError(f"Invalid O(2)/SO(2) irrep spec: {item!r}")
        return self._finalize(parsed, o2=o2, check_sort=False)

    def _finalize(
        self,
        pairs: list[tuple[int, IrrepO2]],
        *,
        o2: bool | None,
        check_sort: bool,
    ) -> tuple[list[tuple[int, IrrepO2]], bool]:
        for mul, _ in pairs:
            if isinstance(mul, bool) or not isinstance(mul, int) or mul < 0:
                raise ValueError("Multiplicities must be nonnegative integers")

        has_signed_zero = any(ir.m == 0 and ir.p != 0 for _, ir in pairs)
        has_bare_zero = any(ir.m == 0 and ir.p == 0 for _, ir in pairs)

        if o2 is False:
            if has_signed_zero:
                raise ValueError("SO(2) irreps cannot contain parity labels (0e/0o)")
            has_parity = False
        elif o2 is True:
            if has_bare_zero:
                raise ValueError(
                    "O(2) irreps require explicit zero-frequency parity ('0e' or '0o'); bare '0' is not allowed"
                )
            has_parity = True
        else:
            if has_signed_zero and has_bare_zero:
                raise ValueError(
                    "Cannot mix SO(2) (0) and O(2) (0e/0o) irreps in the same IrrepsO2"
                )
            has_parity = has_signed_zero

        if check_sort:
            sorted_pairs = sorted(pairs, key=lambda x: x[1])
            if pairs != sorted_pairs:
                warnings.warn(
                    "IrrepsO2 string input is not sorted; auto-sorting. "
                    f"Input: {_o2_pairs_to_str(pairs)}, "
                    f"sorted: {_o2_pairs_to_str(sorted_pairs)}",
                    stacklevel=4,
                )

        merged: dict[IrrepO2, int] = {}
        for mul, ir in pairs:
            if mul == 0:
                continue
            merged[ir] = merged.get(ir, 0) + mul

        return [(mul, ir) for ir, mul in sorted(merged.items(), key=lambda kv: kv[0])], has_parity

    # ---- public properties ------------------------------------------------

    @property
    def dim(self) -> int:
        r"""返回总维数 Σ mul_m × dim(m)。"""
        return sum(mul * ir.dim for mul, ir in self._irreps)

    @property
    def num_irreps(self) -> int:
        r"""返回规范表示块数量。"""
        return len(self._irreps)

    @property
    def ms(self) -> list[int]:
        r"""返回逐块 |m| 标签列表。"""
        return [ir.m for _, ir in self._irreps]

    @property
    def mmax(self) -> int:
        r"""返回最大 |m|，空表示返回 -1。"""
        return max((ir.m for _, ir in self._irreps), default=-1)

    # ---- index functions -------------------------------------------------

    def irrep_segments(self) -> list[tuple[int, int]]:
        r"""返回各规范块的扁平起止区间。"""
        segments = []
        offset = 0
        for mul, ir in self._irreps:
            size = mul * ir.dim
            segments.append((offset, offset + size))
            offset += size
        return segments

    def irrep_indices(self) -> list[int]:
        r"""返回各扁平元素的块索引。"""
        indices = []
        for blk_idx, (mul, ir) in enumerate(self._irreps):
            indices.extend([blk_idx] * (mul * ir.dim))
        return indices

    def element_orders(self) -> list[int]:
        r"""返回各扁平元素的角阶数，正弦分量记为 -m。"""
        orders = []
        for mul, ir in self._irreps:
            if ir.m == 0:
                orders.extend([0] * mul)
            else:
                orders.extend([ir.m] * mul)  # cos
                orders.extend([-ir.m] * mul)  # sin
        return orders

    def element_mus(self) -> list[int]:
        r"""返回各扁平元素的分量索引，0 为余弦，1 为正弦。"""
        mus = []
        for mul, ir in self._irreps:
            if ir.m == 0:
                mus.extend([0] * mul)
            else:
                mus.extend([0] * mul)  # cos
                mus.extend([1] * mul)  # sin
        return mus

    def slices(self) -> list[slice]:
        r"""返回各规范块的扁平切片。"""
        result = []
        offset = 0
        for mul, ir in self._irreps:
            result.append(slice(offset, offset + mul * ir.dim))
            offset += mul * ir.dim
        return result

    def expand_index(self, m: int) -> list[int]:
        r"""返回属于给定 |m| 的全部扁平索引。"""
        result = []
        segs = self.irrep_segments()
        for blk_idx, (mul, ir) in enumerate(self._irreps):
            if ir.m == m:
                start, end = segs[blk_idx]
                result.extend(range(start, end))
        return result

    # ---- containment & look-up --------------------------------------------

    def __contains__(self, m: int | IrrepO2) -> bool:
        if isinstance(m, IrrepO2):
            return any(ir == m for _, ir in self._irreps)
        return any(ir.m == m for _, ir in self._irreps)

    def get_mul(self, m: int, p: int | None = None) -> int:
        r"""返回给定 |m|（及可选宇称 p）的副本数总和，缺失时返回零。"""
        if p is None:
            return sum(mul for mul, ir in self._irreps if ir.m == m)
        return sum(mul for mul, ir in self._irreps if ir.m == m and ir.p == p)

    # ---- iteration & access -----------------------------------------------

    def __iter__(self) -> Iterator[tuple[int, IrrepO2]]:
        return iter(self._irreps)

    def __len__(self) -> int:
        return len(self._irreps)

    def __getitem__(self, key: int | slice) -> tuple[int, IrrepO2] | "IrrepsO2":
        if isinstance(key, int):
            return self._irreps[key]
        if isinstance(key, slice):
            return IrrepsO2(self._irreps[key], o2=self.has_parity)
        raise TypeError(f"Invalid index type: {type(key)}")

    def __eq__(self, other) -> bool:
        if not isinstance(other, IrrepsO2):
            return NotImplemented
        return self.has_parity == other.has_parity and self._irreps == other._irreps

    def __hash__(self) -> int:
        return hash((self.has_parity, tuple(self._irreps)))

    def __repr__(self) -> str:
        body = " + ".join(f"{mul}x{ir}" for mul, ir in self._irreps)
        if self.has_parity and not any(ir.m == 0 for _, ir in self._irreps):
            return f"o2:{body}" if body else "o2:"
        return body

    def __str__(self) -> str:
        return repr(self)

    # ---- arithmetic -------------------------------------------------------

    def __add__(self, other: "IrrepsO2") -> "IrrepsO2":
        if not isinstance(other, IrrepsO2):
            return NotImplemented
        if self.has_parity != other.has_parity:
            raise ValueError("Cannot add SO(2) and O(2) IrrepsO2")
        return IrrepsO2(list(self._irreps) + list(other._irreps), o2=self.has_parity)

    def __radd__(self, other) -> "IrrepsO2":
        if other == 0:
            return self
        return NotImplemented

    def __mul__(self, scalar: int) -> "IrrepsO2":
        if isinstance(scalar, bool) or isinstance(scalar, int) and scalar < 0:
            raise ValueError("Multiplicity scale must be a nonnegative integer")
        if not isinstance(scalar, int):
            return NotImplemented
        return IrrepsO2(
            [(mul * scalar, ir) for mul, ir in self._irreps], o2=self.has_parity
        )

    def __rmul__(self, scalar: int) -> "IrrepsO2":
        return self.__mul__(scalar)

    def filter(self, *, mmax: int | None = None, drop: bool = False) -> "IrrepsO2":
        r"""按 mmax 筛选块，并可反转选择。"""
        result = []
        for mul, ir in self._irreps:
            keep = True
            if mmax is not None and ir.m > mmax:
                keep = False
            if drop:
                keep = not keep
            if keep:
                result.append((mul, ir))
        return IrrepsO2(result, o2=self.has_parity)


def _o2_pairs_to_str(pairs: list[tuple[int, IrrepO2]]) -> str:
    return " + ".join(f"{mul}x{ir}" for mul, ir in pairs)


SO2Irrep = IrrepO2
SO2RealIrreps = IrrepsO2
