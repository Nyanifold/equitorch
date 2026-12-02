"""表示矩阵与表示作用：SO(3)/O(3) 的 Wigner-D 矩阵。

规范依据: dev-docs/07-rotation-spec.md.

实现路径（§1.3/§1.5 唯一路径）：
- 边对齐: DPA-4 四元数双 chart（C^∞ blend）
- Wigner-D: WignerD（Cayley-Klein 多项式，l=1 旋转矩阵 + yzx 置换）
- 欧拉角 → 四元数（ZYZ 主动旋转）

矩阵格式（§2.0 摊平分块对角）：
- D_flat (..., Σ(2l+1)²) — 按 irrep 顺序拼接每块，mul 不复制
- RepresentationAction 分片变换（mul 广播）
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from ..irreps.o3 import Irreps
from ..irreps.blocks import IrrepsLayout
from .wigner_d import WignerD
from ._indexing import gather_axis
from .segment import segment_sum


# ---------------------------------------------------------------------------
# 四元数工具（DPA-4 移植）
# ---------------------------------------------------------------------------


def _safe_norm(x: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    return torch.sqrt((x * x).sum(dim=-1, keepdim=True) + eps * eps)


def _quaternion_normalize(q: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    return q / _safe_norm(q, eps)


def _quaternion_multiply(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def _quaternion_to_rotation_matrix(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return torch.stack(
        [
            torch.stack(
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                dim=-1,
            ),
            torch.stack(
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                dim=-1,
            ),
            torch.stack(
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
                dim=-1,
            ),
        ],
        dim=-2,
    )


def _smooth_step_cinf(x: torch.Tensor) -> torch.Tensor:
    eps = torch.finfo(x.dtype).eps
    x_c = x.clamp(0.0, 1.0)
    left = torch.exp(-1.0 / x_c.clamp(min=eps))
    right = torch.exp(-1.0 / (1.0 - x_c).clamp(min=eps))
    interior = left / (left + right)
    return torch.where(
        x_c <= 0,
        torch.zeros_like(x_c),
        torch.where(x_c >= 1, torch.ones_like(x_c), interior),
    )


def _quaternion_nlerp(
    q0: torch.Tensor, q1: torch.Tensor, weight: torch.Tensor, eps: float = 1e-7
) -> torch.Tensor:
    dot = (q0 * q1).sum(dim=-1, keepdim=True)
    q1_a = torch.where(dot < 0, -q1, q1)
    blended = (1 - weight.unsqueeze(-1)) * q0 + weight.unsqueeze(-1) * q1_a
    return _quaternion_normalize(blended, eps)


def build_edge_quaternion(
    edge_vec: torch.Tensor,
    eps: float = 1e-7,
    *,
    edge_len: torch.Tensor | None = None,
) -> torch.Tensor:
    r"""由边向量构建平滑双图册全局至局部四元数。

    Args:
        edge_vec (torch.Tensor): 笛卡尔向量 (...,3)。
        eps (float): 范数和图册插值的正平滑常数。
        edge_len (torch.Tensor | None): 同前导轴的预计算长度 (...,1)，内部按
            sqrt(edge_len**2+eps**2) 正则化。

    Returns:
        torch.Tensor: w,x,y,z 顺序的主动四元数 (...,4)，局部轴由平滑边方向确定。
    """
    if edge_vec.shape[-1:] != (3,):
        raise ValueError("edge_vec must have a trailing Cartesian axis of size 3")
    if edge_len is not None and edge_len.shape != edge_vec.shape[:-1] + (1,):
        raise ValueError("edge_len must have shape (..., 1) matching edge_vec")
    edge_len = (
        _safe_norm(edge_vec, eps)
        if edge_len is None
        else torch.sqrt(edge_len.square() + eps * eps)
    ).squeeze(-1)
    v = edge_vec / edge_len.unsqueeze(-1)
    x, y, z = v[..., 0], v[..., 1], v[..., 2]

    q_pos = _quaternion_normalize(
        torch.stack([1 + z, y, -x, torch.zeros_like(x)], dim=-1), eps
    )
    q_neg = _quaternion_normalize(
        torch.stack([-x, torch.zeros_like(x), 1 - z, y], dim=-1), eps
    )

    blend = _smooth_step_cinf(0.5 * (z + 1))
    return _quaternion_nlerp(q_neg, q_pos, blend, eps)


def _eulers_to_quaternion(alpha, beta, gamma) -> torch.Tensor:
    """ZYZ 主动旋转 R = Z(α)·Y(β)·Z(γ) → 四元数。

    q = q_z(α) ⊗ q_y(β) ⊗ q_z(γ)（Hamilton 积，主动旋转复合）。
    """
    ha, hb, hg = 0.5 * alpha, 0.5 * beta, 0.5 * gamma
    qz_a = torch.stack(
        [torch.cos(ha), torch.zeros_like(ha), torch.zeros_like(ha), torch.sin(ha)],
        dim=-1,
    )
    qy_b = torch.stack(
        [torch.cos(hb), torch.zeros_like(hb), torch.sin(hb), torch.zeros_like(hb)],
        dim=-1,
    )
    qz_g = torch.stack(
        [torch.cos(hg), torch.zeros_like(hg), torch.zeros_like(hg), torch.sin(hg)],
        dim=-1,
    )
    return _quaternion_multiply(_quaternion_multiply(qz_a, qy_b), qz_g)


# ---------------------------------------------------------------------------
# representation_from_* — 几何 → 摊平 D_flat (§3.1)
# ---------------------------------------------------------------------------


class RotationBlockPlan(nn.Module):
    r"""规划打包 Wigner 矩阵的截取、稠密嵌入与逆向缩放。

    数学定义为

    $$
    \begin{gathered}
    D=\bigoplus_{(l,p)}D^l(R),\qquad F=P_MD,\qquad G=D^{\mathsf T}P_M^{\mathsf T}S_M
    \end{gathered}
    $$

    $P_M$ 选择每块的保留频率，$S_M$ 是可选逆向尺度。$F,G$ 为正向矩阵和逆向提升。各表示块只计一次。

    Args:
        irreps (Irreps | str | typing.Sequence): 规范 SO(3)/O(3) 块，每个 (l,p)
            矩阵保存一次，基础副本和独立通道共享其变换。
        mmax (int): 保留的最大绝对阶数 M，须非负，实际取 min(M,L)。
        inverse_rescale (bool): l>M 时对逆向保留列应用 T7 因子。True 保留
            表示与 Equiformer 策略，UMA 显式使用 False，与实际逆向选择一致。

    Shape: 形状
        输入 (...,packed_dim)，每个表示块采用行优先方阵。matrix() 返回
        (...,reduced_dim,full_dim)，inverse=True 时两轴交换。flat=True 按规范
        块序拼接矩形块，省略块外零值。forward() 返回稠密正向与逆向矩阵对。
        inverse_rescale=True 时，l>M 的逆向列带 sqrt((2l+1)/(2M+1)) 缩放。
        截断后的矩阵对仅表示所声明的投影与恢复运算。

    Attributes:
        source_index: 按正向矩形块顺序选取的打包方阵元素索引。
        inverse_source_index: 按逆向块顺序选取的打包方阵元素索引。
        target_index: 正向元素在稠密矩形存储中的位置。
        packed_dim: 打包方阵元素数，与副本数独立。
        rectangular_dim: 打包矩形元素数。
        full_dim: 每个 (l,p) 块的 2l+1 之和。
        reduced_dim: 相同块上的 2min(M,l)+1 之和。
    """

    def __init__(self, irreps, mmax, *, inverse_rescale=True):
        super().__init__()
        self.irreps = Irreps(irreps)
        if not isinstance(inverse_rescale, bool):
            raise ValueError("inverse_rescale must be bool")
        self.inverse_rescale = inverse_rescale
        if isinstance(mmax, bool) or not isinstance(mmax, int) or mmax < 0:
            raise ValueError("mmax must be a nonnegative integer")
        self.mmax = min(mmax, max(0, self.irreps.lmax))
        self.full_dim = sum(ir.dim for _, ir in self.irreps)
        self.reduced_dim = sum(2 * min(self.mmax, ir.l) + 1 for _, ir in self.irreps)
        source, inverse_source, target, scales, compact_scales = [], [], [], [], []
        packed = full = reduced = 0
        for _, ir in self.irreps:
            d = ir.dim
            r = min(self.mmax, ir.l)
            count = 2 * r + 1
            for row in range(count):
                for col in range(d):
                    source.append(packed + (ir.l - r + row) * d + col)
                    target.append((reduced + row) * self.full_dim + full + col)
            inverse_source.extend(
                packed + (ir.l - r + row) * d + col
                for col in range(d)
                for row in range(count)
            )
            scale = (
                math.sqrt(d / (2 * self.mmax + 1))
                if inverse_rescale and ir.l > self.mmax
                else 1.0
            )
            scales.extend([scale] * count)
            compact_scales.extend([scale] * (count * d))
            packed += d * d
            full += d
            reduced += count
        self.packed_dim, self.rectangular_dim = packed, len(source)
        self._scale_values = tuple(scales)
        self._compact_scale_values = tuple(compact_scales)
        for name, value in (
            ("source_index", source),
            ("inverse_source_index", inverse_source),
            ("target_index", target),
        ):
            self.register_buffer(
                name, torch.tensor(value, dtype=torch.long), persistent=False
            )
        self.register_buffer(
            "inverse_scale", torch.tensor(scales, dtype=torch.float64), persistent=False
        )
        self.register_buffer(
            "compact_inverse_scale",
            torch.tensor(compact_scales, dtype=torch.float64),
            persistent=False,
        )

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        for name, values in (
            ("inverse_scale", self._scale_values),
            ("compact_inverse_scale", self._compact_scale_values),
        ):
            buffer = getattr(self, name)
            setattr(
                self,
                name,
                torch.tensor(values, device=buffer.device, dtype=buffer.dtype),
            )
        return self

    def matrix(self, packed, *, inverse=False, flat=False):
        r"""将打包方阵变换截取为声明的矩阵存储。

        Args:
            packed (torch.Tensor): 位于计划设备上的浮点 Wigner 块 (...,packed_dim)。
            inverse (bool): 转置各保留块并应用声明的缩放。
            flat (bool): 是否直接拼接矩形块。

        Returns:
            torch.Tensor: 保留前导轴和精度的矩阵存储。
        """
        if not isinstance(inverse, bool) or not isinstance(flat, bool):
            raise ValueError("inverse and flat must be bool")
        if (
            packed.ndim < 1
            or packed.shape[-1] != self.packed_dim
            or not packed.is_floating_point()
        ):
            raise ValueError(
                "Packed Wigner blocks require floating storage matching the declared plan"
            )
        if flat and inverse:
            return gather_axis(
                packed, self.inverse_source_index, dim=-1
            ) * self.compact_inverse_scale.to(packed)
        values = gather_axis(packed, self.source_index, dim=-1)
        if flat:
            return values
        # target_index is unique by construction: additive zero embedding is
        # the same map, with transformable scatter_add rather than index_copy.
        result = (
            segment_sum(
                values.movedim(-1, 0),
                self.target_index,
                self.reduced_dim * self.full_dim,
            )
            .movedim(0, -1)
            .reshape(*packed.shape[:-1], self.reduced_dim, self.full_dim)
        )
        return (
            result.transpose(-1, -2) * self.inverse_scale.to(packed)
            if inverse
            else result
        )

    def forward(self, packed):
        r"""通过一次打包索引提取返回稠密正向与逆向矩阵对。"""
        result = self.matrix(packed)
        return result, result.transpose(-1, -2) * self.inverse_scale.to(packed)


def _rectangular_from_flat(irreps, D_flat, mmax, inverse, flat=False):
    r"""为无状态表示矩阵构造器应用共享限制计划。
    """
    plan = RotationBlockPlan(irreps, mmax).to(device=D_flat.device)
    return plan.matrix(D_flat, inverse=inverse, flat=flat)


def representation_from_eulers(
    irreps: Irreps,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
    mmax: Optional[int] = None,
    inverse: bool = False,
    flat: bool = False,
) -> torch.Tensor:
    r"""由主动 ZYZ 欧拉角一次性构建表示矩阵。

    Args:
        irreps (Irreps | str): 规范 SO(3)/O(3) 表示。
        alpha (torch.Tensor): ZYZ 的第一个角度，弧度。
        beta (torch.Tensor): ZYZ 的第二个角度，弧度，与其余角度可广播。
        gamma (torch.Tensor): ZYZ 的第三个角度，弧度。
        mmax (int | None): 非负最大保留阶数，实际截至 L。None 返回打包方阵。
        inverse (bool): 显式 M 时转置保留块并使用默认逆向缩放。
        flat (bool): 显式 M 时将矩形块按对应方向行优先拼接。

    Returns:
        torch.Tensor: 默认 (...,sum_b d_b**2)，显式 M 时为 (...,R,F)，
            inverse=True 时交换矩阵轴，flat=True 时为 (...,sum_b r_b*d_b)。
            mmax=None 时 inverse 和 flat 不参与格式选择。
    """
    q = _eulers_to_quaternion(alpha, beta, gamma)
    D_flat = representation_from_quaternion(irreps, q)
    if mmax is None:
        return D_flat
    return _rectangular_from_flat(irreps, D_flat, mmax, inverse, flat=flat)


def representation_from_quaternion(
    irreps: Irreps,
    q: torch.Tensor,
) -> torch.Tensor:
    r"""由四元数一次性构建实表示矩阵。

    Args:
        irreps (Irreps | str): 每个规范 (l,p) 块保存一次矩阵。
        q (torch.Tensor): w,x,y,z 顺序的四元数 (...,4)，使用 WignerD 默认单位化。

    Returns:
        torch.Tensor: 行优先拼接的 (...,sum_b (2*l_b+1)**2) 矩阵块。
    """
    if not isinstance(irreps, Irreps):
        irreps = Irreps(irreps)
    calc = WignerD(lmax=max(0, irreps.lmax), irreps=irreps)
    if q.device.type != "cpu":
        calc = calc.to(device=q.device)
    return calc(q)


def representation_from_matrix(
    irreps: Irreps,
    R: torch.Tensor,
    mmax: Optional[int] = None,
    inverse: bool = False,
    flat: bool = False,
) -> torch.Tensor:
    r"""由主动笛卡尔旋转矩阵一次性构建表示矩阵。

    Args:
        irreps (Irreps | str): 规范 SO(3)/O(3) 表示。
        R (torch.Tensor): 主动旋转 (...,3,3)，O(3) 标签支持非正旋转。
        mmax (int | None): 非负最大保留阶数，实际截至 L。None 返回打包方阵。
        inverse (bool): 显式 M 时转置保留块并使用默认逆向缩放。
        flat (bool): 显式 M 时将矩形块按对应方向行优先拼接。

    Returns:
        torch.Tensor: 默认 (...,sum_b d_b**2)，显式 M 时为 (...,R,F)，
            inverse=True 时交换矩阵轴，flat=True 时为 (...,sum_b r_b*d_b)。
            mmax=None 时 inverse 和 flat 不参与格式选择。
    """
    if not isinstance(irreps, Irreps):
        irreps = Irreps(irreps)
    calculator = WignerD(lmax=max(0, irreps.lmax), irreps=irreps).to(device=R.device)
    packed = _matrix_representation(irreps, R, calculator)
    return (
        packed
        if mmax is None
        else _rectangular_from_flat(irreps, packed, mmax, inverse, flat=flat)
    )


def _matrix_representation(irreps, R, calculator):
    r"""将预构造的角阶计划应用于正旋转或非正笛卡尔正交矩阵。
    """
    det = torch.det(R)
    # proper 部分：det<0 时 h = -R（-I 与 R 可交换，h 仍为旋转）
    R_proper = torch.where(det.unsqueeze(-1).unsqueeze(-1) < 0, -R, R)
    q = _matrix_to_quaternion(R_proper)
    D = calculator(q)
    # O(3): det=-1 → 每 irrep 块乘 p^k, k=1
    if irreps.has_parity:
        # 逐块乘 parity：p=+1(e)→+1, p=-1(o)→-1
        offsets = _flat_offsets(irreps)
        D = D.clone()
        for (mul, ir), (s, e) in zip(irreps, offsets):
            if ir.p == -1:  # odd → flip sign for inversion
                D[..., s:e] = torch.where(
                    det.unsqueeze(-1) < 0, -D[..., s:e], D[..., s:e]
                )
    return D


def representation_from_vector(
    irreps: Irreps,
    v: torch.Tensor,
    mmax: Optional[int] = None,
    inverse: bool = False,
    flat: bool = False,
) -> torch.Tensor:
    r"""由平滑边向量坐标架一次性构建表示矩阵。

    Args:
        irreps (Irreps | str): 规范 SO(3)/O(3) 表示。
        v (torch.Tensor): 笛卡尔边向量 (...,3)，经平滑双图册四元数求值。
        mmax (int | None): 非负最大保留阶数，实际截至 L。None 返回打包方阵。
        inverse (bool): 显式 M 时转置保留块并使用默认逆向缩放。
        flat (bool): 显式 M 时将矩形块按对应方向行优先拼接。

    Returns:
        torch.Tensor: 默认 (...,sum_b d_b**2)，显式 M 时为 (...,R,F)，
            inverse=True 时交换矩阵轴，flat=True 时为 (...,sum_b r_b*d_b)。
            mmax=None 时 inverse 和 flat 不参与格式选择。
    """
    q = build_edge_quaternion(v)
    D = representation_from_quaternion(irreps, q)
    if mmax is None:
        return D
    return _rectangular_from_flat(irreps, D, mmax, inverse, flat=flat)


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------


def _flat_offsets(irreps: Irreps) -> list[tuple[int, int]]:
    """摊平 D_flat 的每 irrep 块起止（Σ(2l+1)² 单位）。"""
    offsets = []
    off = 0
    for mul, ir in irreps:
        d2 = ir.dim * ir.dim
        offsets.append((off, off + d2))
        off += d2
    return offsets


def _matrix_to_quaternion(R: torch.Tensor) -> torch.Tensor:
    r"""将主动 proper 旋转矩阵转换为 w,x,y,z 四元数。

    使用基于迹和最大对角元的稳定分支，并对四元数归一化。

    Args:
        R (torch.Tensor): 行列式为 +1 的旋转矩阵 (...,3,3)。

    Returns:
        torch.Tensor: 单位四元数 (...,4)。
    """
    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    diag = torch.stack([R[..., 0, 0], R[..., 1, 1], R[..., 2, 2]], dim=-1)
    max_idx = diag.argmax(dim=-1)
    cond = trace > 0
    use1 = (max_idx == 0) & ~cond
    use2 = (max_idx == 1) & ~cond
    use3 = ~cond & ~use1 & ~use2
    # Every selected chart has a radicand >= 1 for a proper rotation.
    # Inactive charts use a well-conditioned constant before sqrt/division;
    # zero cotangents never encounter a singular or tiny denominator.
    one = torch.ones_like(trace)
    two = torch.sqrt(torch.where(cond, trace + 1, one)) * 2

    # 分支 0: trace > 0
    w0 = 0.25 * two
    x0 = (R[..., 2, 1] - R[..., 1, 2]) / two
    y0 = (R[..., 0, 2] - R[..., 2, 0]) / two
    z0 = (R[..., 1, 0] - R[..., 0, 1]) / two

    # 分支 1: R[0,0] 最大（trace ≤ 0）
    s1 = (
        torch.sqrt(
            torch.where(use1, 1 + R[..., 0, 0] - R[..., 1, 1] - R[..., 2, 2], one)
        )
        * 2
    )
    w1 = (R[..., 2, 1] - R[..., 1, 2]) / s1
    x1 = 0.25 * s1
    y1 = (R[..., 0, 1] + R[..., 1, 0]) / s1
    z1 = (R[..., 0, 2] + R[..., 2, 0]) / s1

    # 分支 2: R[1,1] 最大（trace ≤ 0）
    s2 = (
        torch.sqrt(
            torch.where(use2, 1 + R[..., 1, 1] - R[..., 0, 0] - R[..., 2, 2], one)
        )
        * 2
    )
    w2 = (R[..., 0, 2] - R[..., 2, 0]) / s2
    x2 = (R[..., 0, 1] + R[..., 1, 0]) / s2
    y2 = 0.25 * s2
    z2 = (R[..., 1, 2] + R[..., 2, 1]) / s2

    # 分支 3: R[2,2] 最大（trace ≤ 0）
    s3 = (
        torch.sqrt(
            torch.where(use3, 1 + R[..., 2, 2] - R[..., 0, 0] - R[..., 1, 1], one)
        )
        * 2
    )
    w3 = (R[..., 1, 0] - R[..., 0, 1]) / s3
    x3 = (R[..., 0, 2] + R[..., 2, 0]) / s3
    y3 = (R[..., 1, 2] + R[..., 2, 1]) / s3
    z3 = 0.25 * s3

    # cond=False 时 use1/use2/use3 划分全集，所有候选分支均有限。

    w = torch.where(cond, w0, torch.where(use1, w1, torch.where(use2, w2, w3)))
    x = torch.where(cond, x0, torch.where(use1, x1, torch.where(use2, x2, x3)))
    y = torch.where(cond, y0, torch.where(use1, y1, torch.where(use2, y2, y3)))
    z = torch.where(cond, z0, torch.where(use1, z1, torch.where(use2, z2, z3)))

    q = torch.stack([w, x, y, z], dim=-1)
    return q / q.norm(dim=-1, keepdim=True).clamp(min=1e-10)


# ---------------------------------------------------------------------------
# RepresentationMatrix / RepresentationAction
# ---------------------------------------------------------------------------


class RepresentationMatrix(nn.Module):
    r"""使用固定角度缓冲区构建 SO(3)/O(3) 表示矩阵。

    输出打包块对角 Wigner-D 矩阵 `(...,Σ(2l+1)²)`，每个 (l,p) 保存一个块，
    同 l 的两种宇称分别保存，副本维在变换时广播。
    基底采用 equitorch 球谐约定，一阶采用 y/z/x 顺序。

    数学定义为

    $$
    \begin{gathered}
    Y^l_m(R\widehat{\mathbf r})=\sum_{m^\prime}D^l_{mm^\prime}(R)Y^l_{m^\prime}(\widehat{\mathbf r}),\qquad D^l(R_1R_2)=D^l(R_1)D^l(R_2)
    \end{gathered}
    $$

    返回每种 irrep 的实 Wigner-D 矩阵，副本及通道共享同一旋转。

    Args:
        irreps: 规范表示块，每个 (l,p) 矩阵由基础副本和独立通道共享。
        mmax (int | None): None 返回打包方块。非负整数声明保留的最大阶数 M，
            以 L 为上限，并构建 RotationBlockPlan。
        inverse (bool): 转置保留块并应用逆向缩放，需要显式 M。
        flat (bool): 打包矩形块，需要显式 M。

    Shape: 形状
        各输入方法使用相同的构造期输出布局。方块模式为 (...,sum_l (2l+1)^2)，
        每个 (l,p) 一个矩阵。矩形模式为 (...,D_reduced,D_full)，inverse=True
        时两轴交换。打包矩形模式为 (...,sum_l (2min(M,l)+1)(2l+1))。

    Note: 说明
        角度表在构造时生成并注册为缓冲区。执行前需将模块迁移到输入设备，
        与 WignerD 相同。模块仅保存固定角度常量。

    Example: 示例
        ```python
        rm = RepresentationMatrix(Irreps("1x0e + 1x1o"))
        D = rm.from_eulers(torch.tensor([0.7]), torch.tensor([1.2]),
                           torch.tensor([0.3]))
        D.shape  # torch.Size([1,10])，即批次轴与 1+9 个矩阵元素
        ```
    """

    def __init__(self, irreps: Irreps, *, mmax=None, inverse=False, flat=False):
        super().__init__()
        if not isinstance(inverse, bool) or not isinstance(flat, bool):
            raise ValueError("inverse and flat must be bool")
        if mmax is None and (inverse or flat):
            raise ValueError("inverse/flat require an explicit mmax matrix layout")
        self.irreps = Irreps(irreps)
        self.plan = None if mmax is None else RotationBlockPlan(self.irreps, mmax)
        self.mmax = None if self.plan is None else self.plan.mmax
        self.inverse, self.flat = inverse, flat
        self.calculator = WignerD(lmax=max(0, self.irreps.lmax), irreps=self.irreps)

    def _format(self, packed):
        return (
            packed
            if self.plan is None
            else self.plan.matrix(packed, inverse=self.inverse, flat=self.flat)
        )

    def forward(self, R):
        r"""由 (...,3,3) 矩阵构建符合构造期声明的表示矩阵存储。"""
        return self.from_matrix(R)

    def from_eulers(self, alpha, beta, gamma):
        r"""由主动 ZYZ 欧拉角构建声明的矩阵存储。"""
        return self.from_quaternion(_eulers_to_quaternion(alpha, beta, gamma))

    def from_quaternion(self, q):
        r"""由 (...,4) 且顺序为 w,x,y,z 的四元数构建声明的矩阵存储。"""
        return self._format(self.calculator(q))

    def from_matrix(self, R):
        r"""由主动 O(3) 笛卡尔矩阵构建声明的矩阵存储。"""
        return self._format(_matrix_representation(self.irreps, R, self.calculator))

    def from_vector(self, v):
        r"""构建将笛卡尔向量对齐至 +Z 的表示矩阵存储。"""
        return self.from_quaternion(build_edge_quaternion(v))


class RepresentationAction(nn.Module):
    r"""按不可约表示块应用 SO(3)/O(3) 变换。

    每个打包方阵作用于对应规范块，全部基础副本及独立通道共享该矩阵。

    数学定义为

    $$
    \begin{gathered}
    y^{(l,p)}_{a m c}=\sum_nD^l_{mn}(R)x^{(l,p)}_{a n c}
    \end{gathered}
    $$

    Args:
        irreps (Irreps | ChanneledIrreps | str | tuple): 普通 Irreps 声明 (...,D)，
            ChanneledIrreps 或 (irreps,C) 声明 (...,D,C)，包含 C=1。
            基础副本和独立通道共享各不可约表示矩阵。

    Shape: 形状
        特征形状保持一致。打包矩阵尾部长度为 sum(ir.dim**2)，前导轴可广播到
        特征前导轴，包括全局矩阵，但须满足既有批次轴声明。存储在构造时固定。
        空表示保留 (...,0) 或 (...,0,C)，零维矩阵乘法保留输入和矩阵导数形状。

    Example: 示例
        ```python
        act = RepresentationAction(Irreps("1x0e + 1x1o"))
        x_rot = act(x, D)  # D 由 RepresentationMatrix 生成
        ```
    """

    def __init__(self, irreps):
        super().__init__()
        self.layout = IrrepsLayout(irreps)
        self.irreps = self.layout.irreps
        self.matrix_slices = tuple(_flat_offsets(self.irreps))
        self.matrix_dim = sum(ir.dim**2 for _, ir in self.irreps)

    def forward(
        self,
        x: torch.Tensor,
        rep: Optional[torch.Tensor] = None,
        alpha=None,
        beta=None,
        gamma=None,
    ) -> torch.Tensor:
        r"""将表示矩阵作用于特征，或先按角度构建矩阵。"""
        if rep is not None:
            return self._apply_flat(x, rep)
        q = _eulers_to_quaternion(alpha, beta, gamma)
        rep = representation_from_quaternion(self.irreps, q)
        return self._apply_flat(x, rep)

    def _apply_flat(self, x: torch.Tensor, rep: torch.Tensor) -> torch.Tensor:
        r"""仅按构造时声明的轴应用共享不可约表示矩阵。
        """
        self.layout.validate(x)
        if rep.ndim < 1 or rep.shape[-1] != self.matrix_dim:
            raise ValueError(
                f"Representation must have trailing shape ({self.matrix_dim},)"
            )
        value = x if self.layout.channeled else x.unsqueeze(-1)
        prefix = value.shape[:-2]
        if torch.broadcast_shapes(prefix, rep.shape[:-1]) != prefix:
            raise ValueError(
                "Representation batch axes must broadcast into the feature batch axes"
            )
        parts = []
        for block, (start, stop) in zip(self.layout.blocks, self.matrix_slices):
            d, mu = block.irrep.dim, block.multiplicity
            matrix = rep[..., start:stop].reshape(*rep.shape[:-1], d, d)
            features = value[..., block.start : block.stop, :].reshape(
                *prefix, d, mu * self.layout.channels
            )
            parts.append(
                (matrix @ features).reshape(*prefix, mu * d, self.layout.channels)
            )
        result = (
            torch.cat(parts, dim=-2)
            if parts
            else rep.reshape(*rep.shape[:-1], 0, 0) @ value
        )
        return result if self.layout.channeled else result.squeeze(-1)
