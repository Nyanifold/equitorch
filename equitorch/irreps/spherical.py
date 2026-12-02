"""完整或截断球面存储的阶数、副本与顺序计划。"""

from __future__ import annotations

from dataclasses import dataclass

from .o2 import SO2RealIrreps
from .o3 import Irrep, Irreps


@dataclass(frozen=True)
class SphericalCopy:
    r"""记录限制到 SO(2) 后各规范副本的来源。

    数学定义为

    $$
    \begin{gathered}
    \lambda=(l,p,b,a,m),\qquad 0\le m\le\min(l,M),\quad 0\le a<\mu_b
    \end{gathered}
    $$

    Attributes:
        irrep: 含宇称的实际来源 SO(3)/O(3) 标签。
        block: 来源规范表示块索引。
        copy: 来源块内副本索引，与通道及特征组轴独立。
        order: 绝对 SO(2) 阶数，作为球面布局计划元数据。
    """

    irrep: Irrep
    block: int
    copy: int
    order: int


class SphericalLayout:
    r"""描述完整或截断球面系数的存储布局。

    数学定义为

    $$
    \begin{gathered}
    \mathcal J=\{(l,a,m):0\le l\le L,\ 0\le a<\mu_l,\ |m|\le M_{l,a}\},\\D=\sum_l\sum_{a=0}^{\mu_l-1}(2M_{l,a}+1)
    \end{gathered}
    $$

    $M_{l,a}$ 是第 $l$ 阶副本 $a$ 的截断上限，统一截断时取 $\min(l,M)$。

    Args:
        lmax: 最高角动量 L。
        mmax: 保留的最大绝对阶数 M，满足 0<=M<=L。
        order: l_major 将各阶存为 (m,copy)，有符号 m 升序。m_block 先存 m=0，
            再按 +m/-m 及角动量、副本升序排列。m_negative 使用 SeZM 的 -m/+m 顺序。
        multiplicities (typing.Sequence[int] | None): 各角动量阶的基础副本数，独立
            于通道及特征组轴，默认每阶一个副本，零表示移除该阶。

    Attributes:
        components: 存储系数的有序 (l,copy,signed_m) 标签。
        component_order: 各存储位置的规范 SO(2) 分量索引。
        copy_degrees: 各规范 SO(2) 副本的来源角动量阶，独立于实部与虚部分量。
        copy_sources: 保留来源宇称、块和副本的 SphericalCopy 元数据。
        order_multiplicities: 0..M 各绝对阶数的副本数。
        order_sizes: 0..M 各阶的规范 m 块系数长度。
        source_irreps: 限制之前的实际完整来源表示。
        full_indices: 存储系数在完整规范 l 布局中的位置。
        full_dim: 包含省略 m 分量的完整系数维数。
        is_full_so3: 是否保留全部已声明角动量阶的每个分量。
        copy_mmax: 各完整规范来源副本保留的阶数，相同 l 的不同分辨率可保留不同 M。

    Note: 说明
        通道、特征组和坐标系轴独立于该系数计划，须由调用方声明。截断布局的逆向
        嵌入需将省略的 full_indices 位置填零。
    """

    def __init__(
        self, lmax: int, mmax: int, *, order: str = "l_major", multiplicities=None
    ):
        if (
            any(
                isinstance(value, bool) or not isinstance(value, int)
                for value in (lmax, mmax)
            )
            or not 0 <= mmax <= lmax
        ):
            raise ValueError("Require integer 0 <= mmax <= lmax")
        if order not in ("l_major", "m_block", "m_negative"):
            raise ValueError("Unknown spherical coefficient order")
        counts = (1,) * (lmax + 1) if multiplicities is None else tuple(multiplicities)
        if len(counts) != lmax + 1 or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in counts
        ):
            raise ValueError("multiplicities must contain L+1 nonnegative integers")
        source = Irreps(
            [(count, (degree, None)) for degree, count in enumerate(counts) if count]
        )
        self._initialize(source, lmax, mmax, order, counts)

    @classmethod
    def from_irreps(cls, irreps, mmax, *, order="l_major"):
        r"""规划任意规范 SO(3)/O(3) 块的阶数限制。

        Args:
            irreps (Irreps | str | typing.Iterable): 完整规范来源表示，包含混合宇称与副本。
            mmax (int): 保留的绝对阶数 M，满足 0<=M<=来源 L。
            order (str): l_major、m_block 或 m_negative 存储顺序。

        Returns:
            SphericalLayout: 保留实际来源块序及副本来源的布局。l_major 使用包含宇称
                分块的规范来源块序。
        """
        source = Irreps(irreps)
        lmax = max(0, source.lmax)
        if (
            isinstance(mmax, bool)
            or not isinstance(mmax, int)
            or not 0 <= mmax <= lmax
        ):
            raise ValueError("Require integer 0 <= mmax <= lmax")
        if order not in ("l_major", "m_block", "m_negative"):
            raise ValueError("Unknown spherical coefficient order")
        counts = tuple(
            sum(mul for mul, ir in source if ir.l == degree)
            for degree in range(lmax + 1)
        )
        result = cls.__new__(cls)
        result._initialize(source, lmax, mmax, order, counts)
        return result

    @classmethod
    def from_resolutions(cls, lmax_list, mmax_list, *, order="m_block"):
        r"""规划各分辨率独立、逐副本截断的球面布局。

        Args:
            lmax_list (typing.Sequence[int]): 非空的逐分辨率最高角动量序列。
            mmax_list (typing.Sequence[int]): 匹配的保留阶数，每项位于 [0,L]。
            order (str): 系数存储顺序 l_major、m_block 或 m_negative。

        Returns:
            SphericalLayout: 包含各分辨率实际 m 支撑域的规范角动量与副本存储。
                resolution_components 记录来源分辨率优先的 l 主序标签，供显式数据格式转换。
        """
        degrees, orders = tuple(lmax_list), tuple(mmax_list)
        if not degrees or len(degrees) != len(orders) or any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in (*degrees, *orders)
        ) or any(not 0 <= retained <= degree for degree, retained in zip(degrees, orders)):
            raise ValueError("Resolutions require matching nonempty integer 0 <= M <= L lists")
        if order not in ("l_major", "m_block", "m_negative"):
            raise ValueError("Unknown spherical coefficient order")
        lmax, mmax = max(degrees), max(orders)
        counts = tuple(sum(limit >= degree for limit in degrees) for degree in range(lmax + 1))
        source = Irreps([(count, (degree, None)) for degree, count in enumerate(counts)])
        copy_numbers, limits = {}, {}
        for degree in range(lmax + 1):
            for copy, resolution in enumerate(r for r, limit in enumerate(degrees) if limit >= degree):
                copy_numbers[resolution, degree] = copy
                limits[degree, copy] = min(orders[resolution], degree)
        result = cls.__new__(cls)
        result._initialize(source, lmax, mmax, order, counts, copy_limits=limits)
        result.resolution_components = tuple(
            (degree, copy_numbers[resolution, degree], m)
            for resolution, (limit, retained) in enumerate(zip(degrees, orders))
            for degree in range(limit + 1)
            for m in range(-min(degree, retained), min(degree, retained) + 1)
        )
        return result

    def _initialize(self, source, lmax, mmax, order, counts, *, copy_limits=None):
        self.source_irreps = source
        self.lmax, self.mmax, self.order, self.multiplicities = (
            lmax,
            mmax,
            order,
            counts,
        )
        full, block_copies = [], []
        degree_copies = [0] * (lmax + 1)
        for block, (count, ir) in enumerate(source):
            offset = degree_copies[ir.l]
            for m in range(-ir.l, ir.l + 1):
                full.extend((ir.l, offset + copy, m) for copy in range(count))
            block_copies.extend(
                (ir.l, offset + copy, ir, block, copy) for copy in range(count)
            )
            degree_copies[ir.l] += count
        if copy_limits is None:
            copy_limits = {(degree, copy): min(degree, mmax) for degree, copy, *_ in block_copies}
        self.copy_mmax = tuple(copy_limits[degree, copy] for degree, copy, *_ in block_copies)
        l_major = [label for label in full if abs(label[2]) <= copy_limits[label[:2]]]
        canonical, copy_degrees, copy_sources, so2_blocks = [], [], [], []
        order_multiplicities = []
        for m in range(mmax + 1):
            sources = [item for item in block_copies if copy_limits[item[:2]] >= m]
            copies = [(degree, copy) for degree, copy, *_ in sources]
            order_multiplicities.append(len(copies))
            if not copies:
                continue
            so2_blocks.append((len(copies), m))
            copy_degrees.extend(degree for degree, _ in copies)
            copy_sources.extend(
                SphericalCopy(ir, block, copy, m) for _, _, ir, block, copy in sources
            )
            for signed in (0,) if m == 0 else (m, -m):
                canonical.extend((degree, copy, signed) for degree, copy in copies)
        negative = sorted(
            canonical,
            key=lambda label: (abs(label[2]), int(label[2] > 0), label[0], label[1]),
        )
        self.components = tuple(
            l_major
            if order == "l_major"
            else (negative if order == "m_negative" else canonical)
        )
        self.so2_irreps = SO2RealIrreps(so2_blocks)
        self.copy_degrees = tuple(copy_degrees)
        self.copy_sources = tuple(copy_sources)
        self.order_multiplicities = tuple(order_multiplicities)
        self.order_sizes = tuple(
            count * (1 if m == 0 else 2) for m, count in enumerate(order_multiplicities)
        )
        canonical_index = {label: index for index, label in enumerate(canonical)}
        self.component_order = tuple(
            canonical_index[label] for label in self.components
        )
        inverse = [0] * len(canonical)
        for storage_index, canonical_index in enumerate(self.component_order):
            inverse[canonical_index] = storage_index
        self.inverse_component_order = tuple(inverse)
        full_index = {label: index for index, label in enumerate(full)}
        self.full_indices = tuple(full_index[label] for label in self.components)
        self.full_dim = len(full)
        self.dim = len(self.components)
        self.is_full_so3 = self.dim == self.full_dim

    def require(self, lmax, mmax, *, order, multiplicities=None):
        r"""在构造时验证组合声明的球面存储。

        Args:
            lmax (int): 要求的最高角动量 L。
            mmax (int): 要求保留的绝对阶数 M。
            order (str): 要求的系数存储顺序。
            multiplicities (typing.Sequence[int] | None): 可选的 0..L 各阶来源副本数要求。

        Returns:
            SphericalLayout: 验证通过的当前计划。

        Raises:
            ValueError: 几何、存储顺序或副本数与要求不同。
        """
        if (
            (self.lmax, self.mmax, self.order) != (lmax, mmax, order)
            or multiplicities is not None
            and self.multiplicities != tuple(multiplicities)
        ):
            raise ValueError(
                "Spherical coefficient layout differs from the composition"
            )
        return self

    @property
    def so3_irreps(self) -> Irreps:
        r"""对未截断的 l 主序布局返回完整 SO(3) 表示块。"""
        if not self.is_full_so3 or self.order != "l_major":
            raise ValueError("Only complete l_major coefficients are SO(3) storage")
        return self.source_irreps
