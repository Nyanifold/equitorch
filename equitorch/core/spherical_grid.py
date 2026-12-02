r"""显式函数副本、频率截断和归一化下的 S² 固定投影。

Lebedev 与等角规则均构造合成及分析矩阵。线性恢复取决于求积精度与缩放，
有限非线性网格的带宽由上层组合声明。Lebedev 数据来源为 deepmd-kit，
其许可及来源记录与内置规则数据共同保存。
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from ..irreps.o3 import Irreps
from ..irreps.grid import SphericalGridLayout
from .grid import GridProjection

_DATA_DIR = Path(__file__).parent / "data"
_LEBEDEV_RULES_FILE = _DATA_DIR / "lebedev_rules.npz"  # 来源: deepmd-kit (MIT)

# 代数精度 → Lebedev 点数（DPA-4 数据文件）
_LEBEDEV_PRECISION_TO_NPOINTS = {
    3: 6,
    5: 14,
    7: 26,
    9: 38,
    11: 50,
    13: 74,
    15: 86,
    17: 110,
    19: 146,
    21: 170,
    23: 194,
    25: 230,
    27: 266,
    29: 302,
    31: 350,
    35: 434,
    41: 590,
    47: 770,
    53: 974,
    59: 1202,
    65: 1454,
    71: 1730,
    77: 2030,
    83: 2354,
    89: 2702,
    95: 3074,
    101: 3470,
    107: 3890,
    113: 4334,
    119: 4802,
    125: 5294,
    131: 5810,
}


def load_lebedev_rule(precision: int) -> tuple[np.ndarray, np.ndarray]:
    r"""读取 deepmd-kit 来源的内置 Lebedev 原始规则数组。

    Args:
        precision (int): NPZ 中存在的代数精度，规则键以 int(precision) 的三位数格式生成。

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: 单位球点 (G,3) 与权重 (G,)，权重和为一，
            球面积分为 4*pi*sum(w*f)。

    Raises:
        FileNotFoundError: 内置规则文件缺失。
        KeyError: 指定规则键不存在。
    """
    rule_key = f"{int(precision):03d}"
    if not _LEBEDEV_RULES_FILE.exists():
        raise FileNotFoundError(
            f"Lebedev quadrature data file is missing: {_LEBEDEV_RULES_FILE}"
        )
    with np.load(_LEBEDEV_RULES_FILE) as rules:
        points = rules[f"points_{rule_key}"]
        weights = rules[f"weights_{rule_key}"]
    return points, weights


def _choose_precision(lmax: int) -> int:
    """代数精度 ≥ 3·lmax 的最小规则。"""
    need = 3 * lmax
    for p in sorted(_LEBEDEV_PRECISION_TO_NPOINTS):
        if p >= need:
            return p
    raise ValueError(f"lmax={lmax} 需要精度 {need}，超出数据范围")


class _GridProjector(GridProjection):
    r"""在声明布局中构造球面投影算子。
    """

    def __init__(
        self,
        irreps,
        grid_precision=None,
        grid="lebedev",
        normalization="component",
        mmax=None,
        grid_scale=1,
        *,
        order="l_major",
        projection_scale="harmonic",
        rescale_truncated=True,
        dtype=None,
    ):
        if not isinstance(irreps, (str, Irreps)):
            raise ValueError("Spherical projection requires SO(3) irreps")
        layout = SphericalGridLayout(irreps, mmax=mmax, order=order)
        if normalization not in (
            "component",
            "norm",
            "integral",
        ) or projection_scale not in ("harmonic", "e3nn"):
            raise ValueError("Unknown spherical normalization/scaling convention")
        if (
            isinstance(grid_scale, bool)
            or not isinstance(grid_scale, int)
            or grid_scale < 1
        ):
            raise ValueError("grid_scale must be a positive integer")
        import e3nn.o3 as o3

        L = layout.lmax
        construction_dtype = torch.get_default_dtype() if dtype is None else dtype
        if grid == "lebedev":
            precision = (
                _choose_precision(L) if grid_precision is None else grid_precision
            )
            if (
                isinstance(precision, bool)
                or not isinstance(precision, int)
                or precision not in _LEBEDEV_PRECISION_TO_NPOINTS
            ):
                raise ValueError("Lebedev precision must name a packaged integer rule")
            points, weights = load_lebedev_rule(precision)
            points = torch.tensor(points, dtype=torch.float64)
            weights = torch.tensor(weights, dtype=torch.float64)
            harmonics = o3.spherical_harmonics(
                list(range(L + 1)), points, normalize=True, normalization="norm"
            )
            G = points.shape[0]
            synth = []
            analysis = []
            for degree in range(L + 1):
                dim = 2 * degree + 1
                if projection_scale == "e3nn":
                    scale = (
                        1 / math.sqrt(L + 1)
                        if normalization == "component"
                        else (
                            math.sqrt(dim / (L + 1))
                            if normalization == "norm"
                            else math.sqrt(dim / (4 * math.pi))
                        )
                    )
                else:
                    scale = (
                        math.sqrt(dim)
                        if normalization == "component"
                        else (
                            1.0
                            if normalization == "norm"
                            else math.sqrt(dim / (4 * math.pi))
                        )
                    )
                block = harmonics[:, degree * degree : (degree + 1) ** 2]
                synth.append(block * scale)
                analysis.append((block * (weights[:, None] * dim / scale)).T)
            base_to = torch.cat(synth, dim=1)
            base_from = torch.cat(analysis, dim=0)
            lat = lon = None
        elif grid == "equiangular":
            lat = 2 * (L + 1) * grid_scale
            lon = (
                3 if L == 0 else (2 * layout.mmax + 1 if layout.mmax < L else 2 * L + 3)
            ) * grid_scale
            if grid_precision is not None:
                if isinstance(grid_precision, (tuple, list)):
                    if len(grid_precision) != 2:
                        raise ValueError("Equiangular precision must be (lat,lon)")
                    lat, lon = grid_precision
                else:
                    lat = lon = grid_precision
            if any(
                isinstance(value, bool) or not isinstance(value, int) or value < 1
                for value in (lat, lon)
            ):
                raise ValueError("Grid resolutions must be positive integers")
            to = o3.ToS2Grid(
                L,
                (lat, lon),
                normalization=normalization,
                dtype=torch.float64,
                device="cpu",
            )
            base_to = torch.einsum("mbi,am->bai", to.shb, to.sha).reshape(
                lat * lon, (L + 1) ** 2
            )
            # Explicit fp64 product quadrature. e3nn's current helper performs
            # integer divisions at ambient default dtype before its final cast.
            theta = (torch.arange(lat, dtype=torch.float64) + 0.5) * (math.pi / lat)
            odd = 2 * torch.arange(lat // 2, dtype=torch.float64) + 1
            polar = (
                (2.0 / lat)
                * theta.sin()
                * (torch.sin(theta[:, None] * odd) / odd).sum(-1)
            )
            weights = (polar[:, None] / lon).expand(lat, lon).reshape(-1)
            points = to.grid.reshape(lat * lon, 3)
            base_from = base_to.T * weights
            for degree in range(L + 1):
                factor = (
                    (2 * degree + 1) * (L + 1)
                    if normalization == "component"
                    else ((L + 1) if normalization == "norm" else 4 * math.pi)
                )
                base_from[degree * degree : (degree + 1) ** 2] *= factor
            if projection_scale == "harmonic":
                for degree in range(L + 1):
                    factor = (
                        math.sqrt((2 * degree + 1) * (L + 1))
                        if normalization == "component"
                        else (
                            math.sqrt((L + 1) / (2 * degree + 1))
                            if normalization == "norm"
                            else 1.0
                        )
                    )
                    base_to[:, degree * degree : (degree + 1) ** 2] *= factor
                    base_from[degree * degree : (degree + 1) ** 2] /= factor
            precision = grid_precision
            G = lat * lon
        else:
            raise ValueError("grid must be lebedev or equiangular")
        # e3nn 的采样几何以 +Y 为极轴。投影系数按 equitorch 的 y/z/x 实基解释时，
        # 对应的物理点为 (z,x,y)，使 theta 从 +Z、phi 从 +X 向 +Y 计量。
        points = points[:, (2, 0, 1)]
        K = layout.num_functions
        to_grid = torch.zeros(G, K, layout.dim, dtype=torch.float64)
        from_grid = torch.zeros(layout.dim, G, K, dtype=torch.float64)
        for column, (degree, copy, m) in enumerate(layout.components):
            full = degree * degree + degree + m
            scale = (
                math.sqrt((2 * degree + 1) / (2 * layout.mmax + 1))
                if rescale_truncated and degree > layout.mmax
                else 1.0
            )
            to_grid[:, copy, column] = base_to[:, full] * scale
            from_grid[column, :, copy] = base_from[full, :] * scale
        super().__init__(
            to_grid.reshape(G * K, layout.dim).to(construction_dtype),
            from_grid.reshape(layout.dim, G * K).to(construction_dtype),
            layout=layout,
            grid_shape=(G, K),
        )
        self.irreps = layout.irreps
        self.lmax, self.mmax = layout.lmax, layout.mmax
        self.grid, self.normalization, self.projection_scale = (
            grid,
            normalization,
            projection_scale,
        )
        self.grid_precision, self.lat_resolution, self.long_resolution = (
            precision,
            lat,
            lon,
        )
        self.num_points, self.num_functions, self.G = G, K, G * K
        self.rescale_truncated = bool(rescale_truncated)
        self.register_buffer(
            "points", None if points is None else points.to(construction_dtype)
        )
        self.register_buffer(
            "quadrature_weights",
            None if weights is None else weights.to(construction_dtype),
        )


class ToSphericalGrid(_GridProjector):
    r"""由规范球谐系数合成固定 S² 网格采样。

    数学定义为

    $$
    \begin{gathered}
    f_{gac}=\sum_{l,m}A_{g,lm,a}x^{l,a}_{mc},\qquad A_{g,lm,a}=s_{la}Y^l_m(\widehat{\mathbf r}_g)
    \end{gathered}
    $$

    a 为独立函数副本，输出按 (g,a) 展平。缺失的 degree/copy 组合按布局补零。

    Args:
        irreps_in (Irreps | str): SO(3) 基础表示，包含实际独立副本。
        grid_precision (int | tuple[int, int] | None): Lebedev 精度或等角度 (lat,lon) 分辨率。
        grid (str): lebedev 或 equiangular。
        normalization (str): component、norm 或 integral 球谐归一化约定。
        mmax (int | None): 保留的磁量子数阶数 M，None 使用 L。
        grid_scale (int): 默认等角度分辨率倍数。
        order (str): 系数存储顺序 l_major、m_block 或 m_negative。
        projection_scale (str): harmonic 使用原始球谐函数，e3nn 使用其网格方差约定。
        rescale_truncated (bool): 是否应用显式逐阶截断振幅因子。
        dtype (torch.dtype | None): 投影矩阵存储精度，数学构造采用 CPU fp64。

    Shape: 形状
        (...,D,C) 映射至 (...,G*K,C)，K 为独立函数副本数。K=1 时为常用的
        (...,G,C)，特征组轴保留为独立前导维。

    Note:
        points 为 equitorch 笛卡尔 (x,y,z)，theta 从 +Z 起算，phi 从 +X 向 +Y。
        harmonic 模式的合成列等于原生 SphericalHarmonics 在这些点的采样，
        按声明布局排列，并应用逐阶截断因子。e3nn 模式另应用网格方差缩放。
    """

    def __init__(
        self,
        irreps_in,
        grid_precision=None,
        grid="lebedev",
        normalization="component",
        mmax=None,
        grid_scale=1,
        *,
        order="l_major",
        projection_scale="harmonic",
        rescale_truncated=True,
        dtype=None,
    ):
        super().__init__(
            irreps_in,
            grid_precision,
            grid,
            normalization,
            mmax,
            grid_scale,
            order=order,
            projection_scale=projection_scale,
            rescale_truncated=rescale_truncated,
            dtype=dtype,
        )

    def forward(self, x):
        r"""应用构造期生成的合成矩阵。"""
        return self.to_grid(x)


class FromSphericalGrid(_GridProjector):
    r"""使用匹配的固定求积规则分析 S² 网格采样。

    数学定义为

    $$
    \begin{gathered}
    x^{l,a}_{mc}=\sum_gB_{lm,a,g}f_{gac}
    \end{gathered}
    $$

    Args:
        irreps_out (Irreps | str): SO(3) 基础表示及副本数。
        grid_precision (int | tuple[int, int] | None): Lebedev 精度或等角度 (lat,lon) 分辨率。
        grid (str): lebedev 或 equiangular。
        normalization (str): component、norm 或 integral。
        mmax (int | None): 保留的磁量子数阶数。
        grid_scale (int): 默认分辨率倍数。
        order (str): l_major、m_block 或 m_negative。
        projection_scale (str): harmonic 或 e3nn 网格方差约定。
        rescale_truncated (bool): 是否应用声明的来源截断振幅因子。
        dtype (torch.dtype | None): 投影矩阵存储精度。

    Note: 说明
        points 使用规范 (x,y,z)，theta 从 +Z 起算，phi 从 +X 向 +Y。
        分析采用求积投影。足够精确的求积对完整线性系数给出恒等恢复，双向
        同时应用截断缩放时得到相应阶度量的平方。有限网格非多项式非线性可能发生混叠。
    """

    def __init__(
        self,
        irreps_out,
        grid_precision=None,
        grid="lebedev",
        normalization="component",
        mmax=None,
        grid_scale=1,
        *,
        order="l_major",
        projection_scale="harmonic",
        rescale_truncated=True,
        dtype=None,
    ):
        super().__init__(
            irreps_out,
            grid_precision,
            grid,
            normalization,
            mmax,
            grid_scale,
            order=order,
            projection_scale=projection_scale,
            rescale_truncated=rescale_truncated,
            dtype=dtype,
        )

    def forward(self, x):
        r"""应用构造期生成的求积分析矩阵。"""
        return self.from_grid(x)
