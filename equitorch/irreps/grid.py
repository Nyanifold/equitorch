"""固定函数空间投影的系数、副本与坐标架计划。"""

from .o3 import Irreps
from .spherical import SphericalLayout


class SphericalGridLayout:
    r"""声明独立球面函数的系数与副本布局。

    $$
     J=\sum_l\mu_l[2\min(l,M)+1],\qquad P=\max_l\mu_l.
    $$

    Args:
        irreps (Irreps | str | typing.Sequence): 非空 SO(3) 基础表示，允许缺失阶及非均匀副本。
        mmax (int | None): 最大保留绝对频率，None 保留全部。
        order (str): l_major、m_block 或 m_negative。

    Attributes:
        components (tuple): 当前存储的 (l,copy,m) 标签。
        num_functions (int): 最大副本数 P，缺失的阶和副本槽按零函数解释。
        dim (int): 系数宽度 J，与独立通道及特征组无关。
        full_indices (tuple[int, ...]): 各存储系数在完整规范表示中的索引。

    Note:
        网格场按 (point,function_copy) 展平为一轴，形状为 (...,G*P,C)。
    """

    def __init__(self, irreps, *, mmax=None, order="l_major"):
        self.irreps = Irreps(irreps)
        if not self.irreps or self.irreps.has_parity:
            raise ValueError("Spherical functions require nonempty SO(3) base irreps")
        self.lmax = self.irreps.lmax
        self.mmax = self.lmax if mmax is None else mmax
        counts = [0] * (self.lmax + 1)
        for mul, ir in self.irreps:
            counts[ir.l] = mul
        self.spherical = SphericalLayout(
            self.lmax, self.mmax, order=order, multiplicities=counts
        )
        self.components = self.spherical.components
        self.full_indices = self.spherical.full_indices
        self.dim = self.spherical.dim
        self.num_functions = max(counts)
        self.order = order


class SO3FrameLayout:
    r"""在规则球面系数后存储坐标架索引与结构支撑。

    $$
     \mathcal J=\{(l,a,m,k):(l,a,m)\in\mathcal J_{S^2},\ -K\le k\le K\},
     \qquad\operatorname{support}_{lamk}=\mathbf1_{|k|\le l}.
    $$

    Args:
        irreps (Irreps | str | typing.Sequence): 非空 SO(3) 基础表示。
        mmax (int | None): 保留绝对频率 M。
        kmax (int): 非负坐标架阶数上限，存储顺序为 0,-1,+1,-2,+2,...。
        order (str): l_major、m_block 或 m_negative。

    Attributes:
        components (tuple): (l,copy,m,k) 系数标签，含 |k|>l 的规则存储槽。
        support (tuple[bool, ...]): 各槽是否满足 |k|<=l。
        dim (int): 球面系数宽度乘以坐标架数。
        num_frames (int): 2*kmax+1，与函数副本、特征组及通道独立。
    """

    def __init__(self, irreps, *, mmax=None, kmax=1, order="l_major"):
        if isinstance(kmax, bool) or not isinstance(kmax, int) or kmax < 0:
            raise ValueError("kmax must be a nonnegative integer")
        self.spherical = SphericalGridLayout(irreps, mmax=mmax, order=order)
        self.irreps = self.spherical.irreps
        self.lmax, self.mmax = self.spherical.lmax, self.spherical.mmax
        self.kmax, self.order = kmax, order
        self.frame_set = (0, *[value for k in range(1, kmax + 1) for value in (-k, k)])
        self.num_frames = len(self.frame_set)
        self.components = tuple(
            (*coordinate, k)
            for coordinate in self.spherical.components
            for k in self.frame_set
        )
        self.support = tuple(abs(k) <= degree for degree, copy, m, k in self.components)
        self.dim = len(self.components)
        self.num_functions = self.spherical.num_functions
