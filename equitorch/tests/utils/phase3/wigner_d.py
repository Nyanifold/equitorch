"""Shared support extracted from test_wigner_d.py."""


import torch

from equitorch import Irreps



def _flat_to_dense(D_flat, irreps):
    """摊平 → 稠密块对角（mul 复制，ir_mul 布局）。"""
    total = irreps.dim
    D = torch.zeros(*D_flat.shape[:-1], total, total,
                    dtype=D_flat.dtype, device=D_flat.device)
    off = 0
    start = 0
    for mul, ir in irreps:
        d = ir.dim
        blk = D_flat[..., off:off+d*d].reshape(*D_flat.shape[:-1], d, d)
        for j in range(mul):
            for m1 in range(d):
                row = start + m1 * mul + j
                for m2 in range(d):
                    col = start + m2 * mul + j
                    D[..., row, col] = blk[..., m1, m2]
        off += d*d
        start += mul * d
    return D

def _flat_apply(D_flat, x):
    """摊平块对角 D (E, Σd²) 作用于 x (E, D)（逐块）。"""
    out = []
    off_d, off_x = 0, 0
    for mul, ir in Irreps('1x0+1x1+1x2+1x3+1x4'):
        d = ir.dim
        Dd = D_flat[:, off_d:off_d + d * d].reshape(-1, d, d)
        blk = torch.einsum('eij,ej->ei', Dd, x[:, off_x:off_x + d])
        out.append(blk)
        off_d += d * d
        off_x += d
    return torch.cat(out, dim=-1)
