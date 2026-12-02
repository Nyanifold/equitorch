"""Shared support extracted from test_so2_so3.py."""

import math


import torch

from equitorch import (
    Irreps,
    SO2RealIrreps,
)

SO3 = Irreps("2x0e + 3x1e + 1x2e")

SO2 = SO2RealIrreps("6x0 + 4x1 + 1x2")

PERM_FULL = [0, 1, 5, 6, 7, 13, 8, 9, 10, 14, 2, 3, 4, 12, 15, 11]

PERM_TRUNC = [0, 1, 5, 6, 7, 13, 8, 9, 10, 14, 2, 3, 4, 12]

def _marker_input(D: int, C: int, N: int, dtype) -> torch.Tensor:
    """每个 D 槽 j、channel c 的标记值 = j·(C+1) + c（可逆编码，捕获维度错乱）。"""
    x = torch.zeros(N, D, C, dtype=dtype)
    for j in range(D):
        for c in range(C):
            x[:, j, c] = j * (C + 1) + c
    return x

def _expected_marker(perm: list[int], C: int, N: int, dtype) -> torch.Tensor:
    y = torch.zeros(N, len(perm), C, dtype=dtype)
    for j, src in enumerate(perm):
        for c in range(C):
            y[:, j, c] = src * (C + 1) + c
    return y

def _rotate_so3_z(x: torch.Tensor, so3_irreps, phi: float) -> torch.Tensor:
    r"""手动 z 旋转（实基 m=-l..+l 摊平）。

    $(c_{\sin}, c_{\cos}) \mapsto \begin{bmatrix} \cos m\phi & \sin m\phi \\
    -\sin m\phi & \cos m\phi \end{bmatrix} (c_{\sin}, c_{\cos})$，
    即 $c'_m = e^{-im\phi}c_m$ 的实化（m=-|m| → sin 分量在前）。
    """
    y = x.clone()
    off = 0
    for mul, ir in so3_irreps:
        mu, ell = mul, ir.l
        for m in range(1, ell + 1):
            c, s = math.cos(m * phi), math.sin(m * phi)
            sin_idx = off + (-m + ell) * mu
            cos_idx = off + (m + ell) * mu
            sl = y[..., sin_idx : sin_idx + mu, :].clone()
            cl = y[..., cos_idx : cos_idx + mu, :].clone()
            y[..., sin_idx : sin_idx + mu, :] = c * sl + s * cl
            y[..., cos_idx : cos_idx + mu, :] = -s * sl + c * cl
        off += mu * ir.dim
    return y

def _rotate_so2_z(x: torch.Tensor, so2_irreps, phi: float) -> torch.Tensor:
    r"""手动 SO2 旋转：m=0 不变；|m|≥1 块 (cos 槽, sin 槽) 乘
    $\begin{bmatrix} \cos m\phi & -\sin m\phi \\ \sin m\phi & \cos m\phi
    \end{bmatrix}$（与 ZRotation 紧凑块同构）。"""
    y = x.clone()
    off = 0
    for mul_m, ir2 in so2_irreps:
        m = ir2.m
        if m == 0:
            off += mul_m
            continue
        c, s = math.cos(m * phi), math.sin(m * phi)
        co = y[..., off : off + mul_m, :].clone()
        si = y[..., off + mul_m : off + 2 * mul_m, :].clone()
        y[..., off : off + mul_m, :] = c * co - s * si
        y[..., off + mul_m : off + 2 * mul_m, :] = s * co + c * si
        off += 2 * mul_m
    return y
