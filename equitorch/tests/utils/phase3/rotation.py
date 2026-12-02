# ruff: noqa: E741 - l is the documented angular momentum index
"""Shared support extracted from test_rotation.py."""




import torch



def _flat_to_dense(D_flat, irreps):
    """摊平 → 稠密块对角（mul 复制，ir_mul 布局）。"""
    total = irreps.dim
    D = torch.zeros(
        *D_flat.shape[:-1], total, total, dtype=D_flat.dtype, device=D_flat.device
    )
    off = 0
    start = 0
    for mul, ir in irreps:
        d = ir.dim
        blk = D_flat[..., off : off + d * d].reshape(*D_flat.shape[:-1], d, d)
        for j in range(mul):
            for m1 in range(d):
                row = start + m1 * mul + j
                for m2 in range(d):
                    col = start + m2 * mul + j
                    D[..., row, col] = blk[..., m1, m2]
        off += d * d
        start += mul * d
    return D
