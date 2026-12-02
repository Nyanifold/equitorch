"""Shared support extracted from test_so2_gate.py."""


import math

import torch


from equitorch import SO2RealGate, SO2RealIrreps



MULS = (3, 4, 2)              # m=0,1,2 块 mul(real 模式)

D = MULS[0] + 2 * MULS[1] + 2 * MULS[2]  # 15

MULS_C = (4, 4, 2)

D_C = MULS_C[0] + 2 * MULS_C[1] + 2 * MULS_C[2]  # 16

def _build(mode='real', act=torch.sigmoid, irreps='3x0 + 4x1 + 2x2',
           seed=0):
    torch.manual_seed(seed)
    return SO2RealGate(act, SO2RealIrreps(irreps), mode=mode)

def _manual_apply(gate, x, g, mode='complex'):
    """手动逐块对拍(real: 逐 mul 广播;complex: 配对复乘)。

    x: (..., D) 或 (..., D, C);g: (..., N_g) 或 (..., N_g, C)。
    """
    channeled = x.ndim >= 3
    out = []
    off = off_g = 0
    for mul, ir in gate.irreps_gated:
        d = ir.dim
        # channeled 时 D 是倒数第二维(C 最末)
        blk = (x[..., off:off + mul * d, :] if channeled
               else x[..., off:off + mul * d])
        gv = g[..., off_g:off_g + (mul if mode == 'real' else mul * d), :] \
            if channeled else \
            g[..., off_g:off_g + (mul if mode == 'real' else mul * d)]
        if mode == 'real':
            if channeled:
                blk2 = blk.reshape(*blk.shape[:-2], d, mul, blk.shape[-1])
                y = (gv.unsqueeze(-3) * blk2
                     ).reshape(*blk.shape[:-2], mul * d, blk.shape[-1])
            else:
                blk2 = blk.reshape(*blk.shape[:-1], d, mul)
                y = (gv.unsqueeze(-2) * blk2
                     ).reshape(*blk.shape[:-1], mul * d)
        elif d == 1:  # complex, m=0:μ₀ 个实分量两两配对(偶数)
            ga, gb = gv[..., 0::2], gv[..., 1::2]
            xa, xb = blk[..., 0::2], blk[..., 1::2]
            ya = ga * xa - gb * xb
            yb = ga * xb + gb * xa
            y = torch.stack([ya, yb], dim=-1).reshape(*blk.shape[:-1], mul)
        else:  # complex, m≥1:(c,s) 对,块内 [c_1..c_μ, s_1..s_μ]
            x_c, x_s = blk[..., :mul], blk[..., mul:]
            g_c, g_s = gv[..., :mul], gv[..., mul:]
            y_c = g_c * x_c - g_s * x_s
            y_s = g_c * x_s + g_s * x_c
            y = torch.cat([y_c, y_s], dim=-1)
        out.append(y)
        off += mul * d
        off_g += mul if mode == 'real' else mul * d
    return torch.cat(out, dim=-2 if channeled else -1)

def _rotate(x, phi, muls=MULS):
    """SO(2) 旋转:块 m≥1 的 (c,s) 对按 2×2 旋转, m=0 不变。"""
    out = []
    off = 0
    for m, mul in enumerate(muls):
        d = 1 if m == 0 else 2
        blk = x[..., off:off + mul * d]
        if m == 0:
            out.append(blk)
        else:
            c, s = blk[..., :mul], blk[..., mul:]
            rot_c = math.cos(m * phi) * c - math.sin(m * phi) * s
            rot_s = math.sin(m * phi) * c + math.cos(m * phi) * s
            out.append(torch.cat([rot_c, rot_s], dim=-1))
        off += mul * d
    return torch.cat(out, dim=-1)
