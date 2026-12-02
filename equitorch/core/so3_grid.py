"""显式球面系数与坐标架张量的 Haar 求积投影。"""

import math
import torch
from ..irreps.grid import SO3FrameLayout
from .grid import GridProjection
from .spherical_grid import (
    load_lebedev_rule,
    _choose_precision,
    _LEBEDEV_PRECISION_TO_NPOINTS,
)
from .rotation import build_edge_quaternion, _quaternion_multiply
from .wigner_d import WignerD


class SO3GridProjection(GridProjection):
    r"""将 (l,m,k) 坐标系系数投影至 SO(3) 采样网格。

    数学定义为

    $$
    \begin{gathered}
    f_{gac}=\sum_{l,m,k}D^l_{km}(R_g)x^l_{makc},\qquad x^{l,a,\prime}_{mkc}=(2l+1)\sum_gw_gD^l_{km}(R_g)f_{gac}
    \end{gathered}
    $$

    上述式采用 basis='equitorch'，R_g 对应 sample_quaternions 中的 global-to-local 旋转，w_g 为 Haar 求积权重。SeZM 的固定系数基变换在构造期吸入 A/B，函数副本及结构零槽由布局声明。

    Args:
        irreps (Irreps | str | typing.Sequence): SO(3) 基础表示，包含独立函数副本。
        mmax (int | None): 保留的磁量子数阶数 M，截断域由该值明确声明。
        kmax (int): 坐标系集合 0,-1,+1,...,-K,+K，|k|>l 的无效槽保持零。
        precision (int | None): 内置 Lebedev 球面积分精度，None 自动选择至少 3L。
        gamma_samples (int | None): 第三个角的均匀采样数，None 选择 3K+1，K=0 时为 1。
        order (str): 系数布局 l_major、m_block 或 m_negative。
        basis (str): equitorch 或显式 sezm 实基约定。
        dtype (torch.dtype | None): 持久投影精度，数学构造采用 fp64。

    Shape: 形状
        系数 (...,J,C)，J=stored_D*num_frames，坐标系索引位于各系数行内部。
        采样输出 (...,G*num_functions,C)，特征组与通道轴独立于坐标系索引。

    Note: 说明
        Haar 分析按 2l+1 加权各角动量阶。足够精确的求积可恢复支持的线性
        系数，缺失坐标系保持结构性零值，有限非线性乘积需单独声明带宽与求积预算。
    """

    def __init__(
        self,
        irreps,
        *,
        mmax=None,
        kmax=1,
        precision=None,
        gamma_samples=None,
        order="l_major",
        basis="equitorch",
        dtype=None,
    ):
        layout = SO3FrameLayout(irreps, mmax=mmax, kmax=kmax, order=order)
        if basis not in ("equitorch", "sezm"):
            raise ValueError("Unknown real frame basis convention")
        precision = _choose_precision(layout.lmax) if precision is None else precision
        if (
            isinstance(precision, bool)
            or not isinstance(precision, int)
            or precision not in _LEBEDEV_PRECISION_TO_NPOINTS
        ):
            raise ValueError("SO3 precision must name a packaged Lebedev rule")
        gamma_samples = (
            (1 if kmax == 0 else 3 * kmax + 1)
            if gamma_samples is None
            else gamma_samples
        )
        if (
            isinstance(gamma_samples, bool)
            or not isinstance(gamma_samples, int)
            or gamma_samples < 1
        ):
            raise ValueError("gamma_samples must be positive integer")
        points, weights = load_lebedev_rule(precision)
        points = torch.tensor(points, dtype=torch.float64)
        sphere_weights = torch.tensor(weights, dtype=torch.float64)
        gamma = torch.arange(gamma_samples, dtype=torch.float64) * (
            2 * math.pi / gamma_samples
        )
        edge = build_edge_quaternion(points, eps=1e-14).repeat_interleave(
            gamma_samples, dim=0
        )
        half = gamma / 2
        roll = torch.stack(
            (half.cos(), torch.zeros_like(half), torch.zeros_like(half), half.sin()),
            dim=-1,
        ).repeat(points.shape[0], 1)
        quaternion = _quaternion_multiply(roll, edge)
        # SeZM's packed real basis is the fixed X-pi conjugate of equitorch's basis.
        # Apply that basis convention before the shared Wigner polynomial kernel.
        argument = (
            quaternion
            if basis == "equitorch"
            else quaternion * quaternion.new_tensor([1, 1, -1, -1])
        )
        flat = WignerD(layout.lmax).double()(argument)
        offsets = []
        offset = 0
        for degree in range(layout.lmax + 1):
            dim = 2 * degree + 1
            offsets.append(offset)
            offset += dim * dim
        G = quaternion.shape[0]
        K = layout.num_functions
        synthesis = torch.zeros(G, K, layout.dim, dtype=torch.float64)
        analysis = torch.zeros(layout.dim, G, K, dtype=torch.float64)
        haar = sphere_weights.repeat_interleave(gamma_samples) / gamma_samples
        for column, (degree, copy, m, k) in enumerate(layout.components):
            if abs(k) > degree:
                continue
            dim = 2 * degree + 1
            # Phi_mk = D(global->local)^T_mk; do not treat this as a vector readout permutation.
            element = offsets[degree] + (k + degree) * dim + (m + degree)
            value = flat[:, element]
            synthesis[:, copy, column] = value
            analysis[column, :, copy] = (2 * degree + 1) * haar * value
        target_dtype = torch.get_default_dtype() if dtype is None else dtype
        super().__init__(
            synthesis.reshape(G * K, layout.dim).to(target_dtype),
            analysis.reshape(layout.dim, G * K).to(target_dtype),
            layout=layout,
            grid_shape=(points.shape[0], gamma_samples, K),
        )
        self.num_points, self.num_functions = G, K
        self.lmax, self.mmax, self.kmax = layout.lmax, layout.mmax, layout.kmax
        self.num_frames = layout.num_frames
        self.frame_set = layout.frame_set
        self.basis, self.precision, self.gamma_samples = basis, precision, gamma_samples
        self.register_buffer("sample_quaternions", quaternion.to(target_dtype))
        self.register_buffer("haar_weights", haar.to(target_dtype))
        self.register_buffer(
            "frame_support", torch.tensor(layout.support, dtype=torch.bool)
        )
