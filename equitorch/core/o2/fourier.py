r"""SO(2) 角特征与频率旋转矩阵。

FourierBasis 按 m 升序生成余弦、正弦对，ZRotation 生成相应频率的
二维旋转块。with_one 声明是否包含 m=0 常数项。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from ..scalar_functions import sin_cos
from ...irreps.blocks import IrrepsLayout
from ...irreps.o2 import IrrepsO2


def _check_basis_configuration(mmax, with_one):
    """校验最大阶数及是否包含常数项，避免静默截断非法输入。"""
    if isinstance(mmax, bool) or not isinstance(mmax, int) or mmax < 0:
        raise ValueError("mmax must be a nonnegative integer")
    if not isinstance(with_one, bool):
        raise ValueError("with_one must be a boolean")


class FourierBasis(nn.Module):
    r"""按正频率顺序求值实 Fourier 角特征。

    $$
     \Phi(\phi)=(1,\sqrt2\cos\phi,\sqrt2\sin\phi,\ldots,
     \sqrt2\cos(M\phi),\sqrt2\sin(M\phi)).
    $$

    Args:
        mmax (int): 非负整数最大频率 M，拒绝 bool 与浮点数。
        with_one (bool): 是否保留零频常数一。

    Shape:
        角度 (...) 输出 (...,1+2*M)，省略零频时为 (...,2*M)。

    Note:
        平方根二尺度使正频分量在均匀圆周测度下二阶矩为一。
    """

    def __init__(self, mmax: int, with_one: bool = True):
        super().__init__()
        _check_basis_configuration(mmax, with_one)
        self.mmax = mmax
        self.with_one = with_one

    def forward(self, phi: torch.Tensor) -> torch.Tensor:
        """`(...,) → (..., 1+2·mmax)`（with_one=False 时 2·mmax）。"""
        if self.mmax == 0:
            return torch.ones_like(phi).unsqueeze(-1) if self.with_one \
                else torch.empty_like(phi).unsqueeze(-1).expand(
                    *phi.shape, 0)
        parts = []
        if self.with_one:
            parts.append(torch.ones_like(phi))
        for m in range(1, self.mmax + 1):
            s, c = sin_cos(m * phi)
            parts.append(math.sqrt(2) * c)
            parts.append(math.sqrt(2) * s)
        return torch.stack(parts, dim=-1)

    def extra_repr(self) -> str:
        """返回模块配置的简短摘要。"""
        return f"mmax={self.mmax}, with_one={self.with_one}"


class ZRotation(nn.Module):
    r"""按频率拼接绕轴 SO(2) 旋转矩阵。

    $$
     Z(\phi)=1\oplus\bigoplus_{m=1}^M
     \begin{pmatrix}\cos m\phi&-\sin m\phi\\\sin m\phi&\cos m\phi\end{pmatrix}.
    $$

    Args:
        mmax (int): 非负整数最大频率 M，拒绝 bool 与浮点数。
        with_one (bool): 是否保留零频单位块。

    Shape:
        角度 (...) 输出行优先打包的 (...,1+4*M)，省略零频时为 (...,4*M)。
    """

    def __init__(self, mmax: int, with_one: bool = True):
        super().__init__()
        _check_basis_configuration(mmax, with_one)
        self.mmax = mmax
        self.with_one = with_one

    def forward(self, phi: torch.Tensor) -> torch.Tensor:
        """`(...,) → (..., 1+4·mmax)`（紧凑块对角：m=0 的 1 +
        每 m≥1 的 [c, −s, s, c] 展平；with_one=False 时 4·mmax）。"""
        parts = []
        if self.with_one:
            parts.append(torch.ones_like(phi))
        for m in range(1, self.mmax + 1):
            s, c = sin_cos(m * phi)
            parts.extend([c, -s, s, c])
        if not parts:
            return torch.zeros(*phi.shape, 0, dtype=phi.dtype,
                               device=phi.device)
        return torch.stack(parts, dim=-1)

    def extra_repr(self) -> str:
        r"""返回最大频率与零频配置摘要。
        """
        return f"mmax={self.mmax}, with_one={self.with_one}"


def _o2_angle_and_sign(
    Q: torch.Tensor, *, has_parity: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    if Q.ndim < 2 or Q.shape[-2:] != (2, 2):
        raise ValueError(f"Expected O(2)/SO(2) matrix of shape (..., 2, 2), got {tuple(Q.shape)}")
    det = Q[..., 0, 0] * Q[..., 1, 1] - Q[..., 0, 1] * Q[..., 1, 0]
    if not has_parity and bool((det < 0).any().item()):
        raise ValueError("SO(2) representation requires det(Q) > 0")
    s = torch.where(det < 0, -torch.ones_like(det), torch.ones_like(det))
    phi = torch.atan2(Q[..., 1, 0], Q[..., 0, 0])
    return phi, s


def representation_from_matrix_o2(
    irreps: IrrepsO2 | str,
    Q: torch.Tensor,
) -> torch.Tensor:
    r"""由 2x2 正交矩阵 `Q` 一次性构建 `IrrepsO2` 分块对角表示矩阵。

    Args:
        irreps (IrrepsO2 | str): `O(2)` 或 `SO(2)` 表示。
        Q (torch.Tensor): 形状为 `(..., 2, 2)` 的正交矩阵（`cos/sin` 顺序）。

    Returns:
        torch.Tensor: 形状为 `(..., D, D)` 的分块对角表示矩阵。
    """
    return RepresentationMatrixO2(irreps)(Q)


class RepresentationMatrixO2(nn.Module):
    r"""构建 `IrrepsO2` 在二维正交/旋转矩阵 `Q` 下的分块对角表示矩阵。

    对 `Q in O(2)`，分解为 `s = det(Q)` 与 `phi = atan2(Q[...,1,0], Q[...,0,0])`：
    `0e`/`0` 为 `1`，`0o` 为 `s`，`m >= 1` 按 `(cos, sin)` 顺序为
    `[[cos(m*phi), -s*sin(m*phi)], [sin(m*phi), s*cos(m*phi)]]`。
    """

    def __init__(self, irreps: IrrepsO2 | str):
        super().__init__()
        self.irreps = IrrepsO2(irreps)

    def forward(self, Q: torch.Tensor) -> torch.Tensor:
        phi, s = _o2_angle_and_sign(Q, has_parity=self.irreps.has_parity)
        prefix = Q.shape[:-2]
        D = self.irreps.dim
        out = Q.new_zeros(*prefix, D, D)
        offset = 0
        for mul, ir in self.irreps:
            if ir.m == 0:
                val = s if ir.p == -1 else torch.ones_like(s)
                for a in range(mul):
                    out[..., offset + a, offset + a] = val
            else:
                sn, cs = sin_cos(ir.m * phi)
                for a in range(mul):
                    c_idx = offset + a
                    s_idx = offset + mul + a
                    out[..., c_idx, c_idx] = cs
                    out[..., c_idx, s_idx] = -s * sn
                    out[..., s_idx, c_idx] = sn
                    out[..., s_idx, s_idx] = s * cs
            offset += mul * ir.dim
        return out

    def extra_repr(self) -> str:
        return f"irreps={self.irreps}"


class RepresentationActionO2(nn.Module):
    r"""将二维正交/旋转矩阵 `Q in O(2)/SO(2)` 直接作用到 `IrrepsO2` 特征张量。"""

    def __init__(self, irreps):
        super().__init__()
        self.layout = IrrepsLayout(irreps, group=IrrepsO2)
        self.irreps = self.layout.irreps

    def forward(self, x: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
        self.layout.validate(x)
        channeled = self.layout.channeled
        value = x if channeled else x.unsqueeze(-1)
        phi, s = _o2_angle_and_sign(Q, has_parity=self.irreps.has_parity)
        prefix = torch.broadcast_shapes(value.shape[:-2], Q.shape[:-2])
        value = value.expand(*prefix, self.layout.dim, self.layout.channels)
        phi = phi.expand(*prefix)
        s = s.expand(*prefix)
        parts = []
        for block in self.layout.blocks:
            blk = value[..., block.start : block.stop, :]
            if block.irrep.m == 0:
                if block.irrep.p == -1:
                    blk = blk * s.unsqueeze(-1).unsqueeze(-1)
                parts.append(blk)
            else:
                sn, cs = sin_cos(block.irrep.m * phi)
                row0 = torch.stack((cs, -s * sn), dim=-1)
                row1 = torch.stack((sn, s * cs), dim=-1)
                mat = torch.stack((row0, row1), dim=-2)
                pair = blk.reshape(*prefix, 2, block.multiplicity * self.layout.channels)
                rotated = torch.matmul(mat, pair).reshape(
                    *prefix, 2 * block.multiplicity, self.layout.channels
                )
                parts.append(rotated)
        out = torch.cat(parts, dim=-2) if parts else value.clone()
        return out if channeled else out.squeeze(-1)

    def extra_repr(self) -> str:
        return f"irreps={self.irreps}, channels={self.layout.channels}"
