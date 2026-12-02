# ruff: noqa: E741
# The public mathematical angular-momentum symbol is l (AGENTS.md).
r"""SO(3)/O(3) 不可约表示及其直和。

Irrep 由角动量 l 与宇称 p 标识。p=+1 表示偶宇称，p=-1 表示奇宇称，
p=None 表示 SO(3)。Irreps 保存带 multiplicity 的表示直和，按 l 升序及
同 degree 内偶、奇宇称的顺序排序并合并相同表示。
规范块内按表示分量、基础副本排列，独立通道由 ChanneledIrreps 声明。
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Iterator, Sequence, Union


@dataclass(frozen=True, slots=True, init=False, eq=False, repr=False)
class Irrep:
    r"""不可变 SO(3)/O(3) 不可约表示标签。

    特征按 $x\mapsto\rho(g)x$ 变换，矩阵族满足
    $\rho(g_1g_2)=\rho(g_1)\rho(g_2)$。只有零空间和全空间在全部群作用下
    保持封闭时，该作用为不可约表示。$D^l(R)$ 是实正交基中的l阶旋转矩阵。
    数学标签为(l,p)，副本数由Irreps中的(multiplicity,Irrep)对声明。

    数学定义为

    $$
    \begin{gathered}
    \dim(l,p)=2l+1,\qquad \rho_{l,p}(R)=D^l(R),\quad\rho_{l,p}(-I)=pI\ \text{(O(3))}
    \end{gathered}
    $$

    Attributes:
        l: 非负整数角动量，维数为 2l+1。
        p: 宇称，+1 为偶宇称 e，-1 为奇宇称 o，None 为纯 SO(3)。

    Examples:
        ```python
        Irrep(0, 1)  # 0e
        Irrep(1, -1)  # 1o
        Irrep(2, None)  # 2
        ```
    """

    l: int
    p: int | None

    def __init__(self, l: int, p: int | None):
        if isinstance(l, bool) or not isinstance(l, int) or l < 0:
            raise ValueError(f"l must be a nonnegative integer, got {l!r}")
        if p is not None and (type(p) is not int or p not in (-1, 1)):
            raise ValueError(f"p must be +1 (e), -1 (o), or None, got {p}")
        object.__setattr__(self, "l", l)
        object.__setattr__(self, "p", p)

    @property
    def dim(self) -> int:
        r"""返回不可约表示维数 2l+1。"""
        return 2 * self.l + 1

    @property
    def parity_str(self) -> str:
        r"""返回标签后缀 e、o 或空字符串。"""
        if self.p is None:
            return ""
        return "e" if self.p == 1 else "o"

    def __repr__(self) -> str:
        return f"{self.l}{self.parity_str}"

    def __eq__(self, other) -> bool:
        if not isinstance(other, Irrep):
            return NotImplemented
        return self.l == other.l and self.p == other.p

    def __hash__(self) -> int:
        return hash((self.l, self.p))

    def __lt__(self, other: "Irrep") -> bool:
        r"""先按 l 升序，再按宇称 e(+1)<o(-1)<None 排序。"""
        if self.l != other.l:
            return self.l < other.l
        return _parity_sort_key(self.p) < _parity_sort_key(other.p)


def _parity_sort_key(p: int | None) -> int:
    r"""按偶宇称、奇宇称、SO(3) 无宇称排列同 degree 的表示。
    """
    if p is None:
        return 2
    return -p


# ---------------------------------------------------------------------------
# Irreps
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, init=False, eq=False, repr=False)
class Irreps:
    r"""不可变规范 (multiplicity,Irrep) 对序列。

    宇称编码与 e3nn 相同，+1 对应 e，-1 对应 o，字符串语法为 "4x0e+3x1o"。
    构造时合并相同 (l,p)，先按 l 升序、再按 e<o 排序。带宇称与无宇称表示
    分别使用，标签和元组存储保持不可变，以确保哈希及缓存身份稳定。

    数学定义为

    $$
    \begin{gathered}
    \mathcal I=\bigoplus_a\mu_a(l_a,p_a),\quad D_{\mathcal I}=\sum_a\mu_a(2l_a+1),\quad\rho_{\mathcal I}=\bigoplus_a(\rho_{l_a,p_a}\otimes I_{\mu_a})
    \end{gathered}
    $$

    Args:
        irreps: 非负整数 k、表示对象、直和字符串或块集合。整数生成从 0 到 k
            的无宇称 SO(3) 表示，每阶一个副本。字符串如 Irreps("4x0e+3x1o+1x2e")，
            省略副本数时默认为 1。
            乱序时警告并自动排序。集合如 Irreps([(4,Irrep(0,1)),(3,(1,-1))])，
            集合也会排序合并，但不发排序警告。

    Example: 示例
        ```python
        ir = Irreps("4x0e + 3x1o")
        ir.dim  # 13
        [(mul, str(ir)) for mul, ir in ir]  # [(4,"0e"),(3,"1o")]
        ```

    Raises:
        ValueError: 带宇称和无宇称表示混用。
    """

    _irreps: tuple[tuple[int, Irrep], ...]

    def __init__(
        self,
        irreps: Union[
            str,
            int,
            "Irreps",
            Sequence[
                Union[
                    tuple[int, Irrep],
                    tuple[int, tuple[int, int | None]],
                    tuple[int, str],
                ]
            ],
        ],
    ):
        object.__setattr__(self, "_irreps", tuple(self._parse(irreps)))
        self._validate()

    @classmethod
    def spherical(cls, k: int) -> Irreps:
        r"""生成从零阶到 k 阶的实球谐 O(3) 表示直和。

        每阶一个副本，宇称为 $p_l=(-1)^l$。

        Args:
            k: 包含在结果中的最高阶，须为非负整数。

        Returns:
            球谐表示直和，例如 spherical(3) 生成 0e+1o+2e+3o。
        """
        if isinstance(k, bool) or not isinstance(k, int) or k < 0:
            raise ValueError("Maximum degree must be a nonnegative integer")
        return cls([(1, Irrep(l, (-1) ** l)) for l in range(k + 1)])

    @classmethod
    def both_parities(cls, k: int) -> Irreps:
        r"""生成从零阶到 k 阶各含一个偶宇称和一个奇宇称副本的 O(3) 直和。

        Args:
            k: 包含在结果中的最高阶，须为非负整数。

        Returns:
            双宇称表示直和，例如 both_parities(1) 生成 0e+0o+1e+1o。
        """
        if isinstance(k, bool) or not isinstance(k, int) or k < 0:
            raise ValueError("Maximum degree must be a nonnegative integer")
        return cls([(1, Irrep(l, p)) for l in range(k + 1) for p in (1, -1)])

    # ---- parsing ----------------------------------------------------------

    def _parse(self, irreps) -> list[tuple[int, Irrep]]:
        if isinstance(irreps, str):
            return self._parse_string(irreps)
        if isinstance(irreps, Irreps):
            return list(irreps._irreps)
        if isinstance(irreps, int):
            if isinstance(irreps, bool) or irreps < 0:
                raise ValueError("Maximum degree must be a nonnegative integer")
            return [(1, Irrep(l, None)) for l in range(irreps + 1)]
        return self._parse_collection(irreps)

    def _parse_string(self, s: str) -> list[tuple[int, Irrep]]:
        r"""解析形如'4x0e + 3x1o + 1x2e'的表示字符串。
        """
        parts = [p.strip() for p in s.split("+") if p.strip()]
        if not parts:
            raise ValueError(f"Empty Irreps string: {s!r}")
        parsed = []
        for p in parts:
            mul, ir = _parse_one(p)
            parsed.append((mul, ir))
        return self._simplify(parsed, check_sort=True)

    def _parse_collection(self, items) -> list[tuple[int, Irrep]]:
        parsed = []
        for item in items:
            if isinstance(item, tuple) and len(item) == 2:
                mul, ir = item
                if isinstance(ir, Irrep):
                    parsed.append((mul, ir))
                elif isinstance(ir, tuple) and len(ir) == 2:
                    l, p = ir
                    parsed.append((mul, Irrep(l, p)))
                elif isinstance(ir, str):
                    parsed.append((mul, _parse_irrep_str(ir)))
                else:
                    raise ValueError(f"Invalid irrep spec: {item!r}")
            else:
                raise ValueError(f"Invalid irrep spec: {item!r}")
        return self._simplify(parsed, check_sort=False)

    def _simplify(
        self, pairs: list[tuple[int, Irrep]], *, check_sort: bool
    ) -> list[tuple[int, Irrep]]:
        r"""合并重复表示；可对未排序的字符串输入发出警告。
        """
        for mul, _ in pairs:
            if isinstance(mul, bool) or not isinstance(mul, int) or mul < 0:
                raise ValueError("Multiplicities must be nonnegative integers")
        if check_sort:
            sorted_pairs = sorted(pairs, key=lambda x: _pair_sort_key(x[1]))
            if pairs != sorted_pairs:
                warnings.warn(
                    "Irreps string input is not sorted; auto-sorting. "
                    f"Input: {_pairs_to_str(pairs)}, "
                    f"sorted: {_pairs_to_str(sorted_pairs)}",
                    stacklevel=4,
                )

        # Merge by (l, p)
        merged: dict[tuple[int, int | None], int] = {}
        for mul, ir in pairs:
            if mul == 0:
                continue
            key = (ir.l, ir.p)
            merged[key] = merged.get(key, 0) + mul

        result = [
            (mul, Irrep(l=l, p=p))
            for (l, p), mul in sorted(
                merged.items(), key=lambda kv: (kv[0][0], _parity_sort_key(kv[0][1]))
            )
        ]
        return result

    def _validate(self):
        r"""验证表示约束：同一声明不能混合带宇称和不带宇称的表示。
        """
        has_p = any(ir.p is not None for _, ir in self._irreps)
        has_none = any(ir.p is None for _, ir in self._irreps)
        if has_p and has_none:
            raise ValueError(
                "Cannot mix irreps with and without parity in the same "
                f"Irreps. Got: {self!r}"
            )

    # ---- public properties ------------------------------------------------

    @property
    def dim(self) -> int:
        r"""返回总维数 Σ mul_i × (2l_i+1)。"""
        return sum(mul * ir.dim for mul, ir in self._irreps)

    @property
    def num_irreps(self) -> int:
        r"""返回不同 (l,p) 条目数量。"""
        return len(self._irreps)

    @property
    def ls(self) -> list[int]:
        r"""返回逐表示块的 l 值列表。"""
        return [ir.l for _, ir in self._irreps]

    @property
    def lmax(self) -> int:
        r"""返回最大 l，空表示返回 -1。"""
        if not self._irreps:
            return -1
        return max(ir.l for _, ir in self._irreps)

    @property
    def has_parity(self) -> bool:
        r"""返回当前表示是否带宇称标签。"""
        return len(self._irreps) > 0 and self._irreps[0][1].p is not None

    # ---- index functions (return list[int], per §8) -----------------------

    def irrep_segments(self) -> list[tuple[int, int]]:
        r"""返回各表示块的扁平起止区间。"""
        segments = []
        offset = 0
        for mul, ir in self._irreps:
            size = mul * ir.dim
            segments.append((offset, offset + size))
            offset += size
        return segments

    def irrep_indices(self) -> list[int]:
        r"""返回扁平索引到不可约表示块索引的映射。"""
        indices = []
        for blk_idx, (mul, ir) in enumerate(self._irreps):
            indices.extend([blk_idx] * (mul * ir.dim))
        return indices

    def element_orders(self) -> list[int]:
        r"""返回 ir_mul 布局中扁平索引到 m 阶数的映射。"""
        orders = []
        for mul, ir in self._irreps:
            for m in range(-ir.l, ir.l + 1):
                orders.extend([m] * mul)
        return orders

    def slices(self) -> list[slice]:
        r"""返回扁平张量中各表示块的切片对象。"""
        result = []
        offset = 0
        for mul, ir in self._irreps:
            size = mul * ir.dim
            result.append(slice(offset, offset + size))
            offset += size
        return result

    def expand_index(self, l: int) -> list[int]:
        r"""返回给定 l 的全部 m 分量扁平索引。"""
        result = []
        segs = self.irrep_segments()
        for blk_idx, (mul, ir) in enumerate(self._irreps):
            if ir.l == l:
                start, end = segs[blk_idx]
                result.extend(range(start, end))
        return result

    # ---- containment & look-up --------------------------------------------

    def __contains__(self, item: Irrep | tuple[int, int | None]) -> bool:
        r"""检查是否包含指定 (l,p)。"""
        if isinstance(item, Irrep):
            key = (item.l, item.p)
        else:
            key = (item[0], item[1])
        return any(ir.l == key[0] and ir.p == key[1] for _, ir in self._irreps)

    def get_mul(self, l: int, p: int | None) -> int:
        r"""返回 (l,p) 的副本数，缺失时返回零。"""
        for mul, ir in self._irreps:
            if ir.l == l and ir.p == p:
                return mul
        return 0

    # ---- iteration & access -----------------------------------------------

    def __iter__(self) -> Iterator[tuple[int, Irrep]]:
        return iter(self._irreps)

    def __len__(self) -> int:
        return len(self._irreps)

    def __getitem__(self, key: int | slice) -> tuple[int, Irrep] | "Irreps":
        if isinstance(key, int):
            return self._irreps[key]
        if isinstance(key, slice):
            return Irreps(self._irreps[key])
        raise TypeError(f"Invalid index type: {type(key)}")

    def __eq__(self, other) -> bool:
        if not isinstance(other, Irreps):
            return NotImplemented
        return self._irreps == other._irreps

    def __hash__(self) -> int:
        return hash(tuple(self._irreps))

    def __repr__(self) -> str:
        return " + ".join(f"{mul}x{ir}" for mul, ir in self._irreps)

    def __str__(self) -> str:
        return repr(self)

    # ---- arithmetic -------------------------------------------------------

    def __add__(self, other: "Irreps") -> "Irreps":
        if not isinstance(other, Irreps):
            return NotImplemented
        return Irreps(list(self._irreps) + list(other._irreps))

    def __radd__(self, other) -> "Irreps":
        if other == 0:
            return self
        return NotImplemented

    def __mul__(self, scalar: int) -> "Irreps":
        r"""缩放全部副本数。"""
        if isinstance(scalar, bool) or isinstance(scalar, int) and scalar < 0:
            raise ValueError("Multiplicity scale must be a nonnegative integer")
        if not isinstance(scalar, int):
            return NotImplemented
        return Irreps([(mul * scalar, ir) for mul, ir in self._irreps])

    def __rmul__(self, scalar: int) -> "Irreps":
        return self.__mul__(scalar)

    # ---- utility ----------------------------------------------------------

    def filter(
        self, *, lmax: int | None = None, parity: int | None = None, drop: bool = False
    ) -> "Irreps":
        r"""返回表示子集。"""
        result = []
        for mul, ir in self._irreps:
            keep = True
            if lmax is not None and ir.l > lmax:
                keep = False
            if parity is not None and ir.p != parity:
                keep = False
            if drop:
                keep = not keep
            if keep:
                result.append((mul, ir))
        return Irreps(result)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _parse_one(s: str) -> tuple[int, Irrep]:
    r"""将'4x0e'解析为(4, Irrep(0,1))。
    """
    s = s.strip()
    if "x" not in s:
        return 1, _parse_irrep_str(s)
    mul_str, rest = s.split("x", 1)
    mul = int(mul_str)
    return mul, _parse_irrep_str(rest.strip())


def _parse_irrep_str(s: str) -> Irrep:
    r"""将'0e'、'1o'和'1'分别解析为Irrep(0,1)、Irrep(1,-1)和Irrep(1,None)。
    """
    if not s:
        raise ValueError("An irrep label must not be empty")
    if s[-1] in ("e", "o"):
        l = int(s[:-1])
        p = 1 if s[-1] == "e" else -1
    else:
        l = int(s)
        p = None
    return Irrep(l, p)


def _pair_sort_key(ir: Irrep):
    return (ir.l, _parity_sort_key(ir.p))


def _pairs_to_str(pairs: list[tuple[int, Irrep]]) -> str:
    return " + ".join(f"{mul}x{ir}" for mul, ir in pairs)
