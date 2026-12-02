"""Shared support extracted from test_tensor_product.py."""


import torch



from equitorch.tests.utils.tensor_product_helpers import (
    _declare as _declare,
)

def _eqt_to_e3nn(x, base, C, N):
    """equitorch (N, D_base, C) 块内 (m,i,r) → e3nn 副本段序 mul_ir (i,r,m)。"""
    out = []
    off = 0
    for mul, ir in base:
        d = ir.dim
        blk = x[:, off:off + mul * d, :]
        blk = blk.reshape(N, d, mul, C).permute(0, 2, 1, 3)  # (N, μ, d, C)
        blk = blk.permute(0, 1, 3, 2)  # (N, μ, C, d) mul_ir
        out.append(blk.reshape(N, mul * C * d))
        off += mul * d
    return torch.cat(out, dim=1)

def _e3nn_to_eqt(x, base, C, N):
    """e3nn 副本段序 mul_ir → equitorch (N, D_base, C)。"""
    out = []
    off = 0
    for mul, ir in base:
        d = ir.dim
        blk = x[:, off:off + mul * C * d].reshape(N, mul, C, d)  # (i, r, m)
        blk = blk.permute(0, 3, 1, 2)  # (m, i, r)
        out.append(blk.reshape(N, mul * d, C))
        off += mul * C * d
    return torch.cat(out, dim=1)

def _e3nn_ref(ir_e1, ir_e2, ir_e3, mode):
    """e3nn TensorProduct 指令参考（component+element）。"""
    import e3nn.o3
    instr = []
    for i1, (m1, irA) in enumerate(ir_e1):
        for i2, (m2, irB) in enumerate(ir_e2):
            for i3, (m3, irC) in enumerate(ir_e3):
                if irC in irA * irB:
                    instr.append((i1, i2, i3, mode, True))
    return e3nn.o3.TensorProduct(ir_e1, ir_e2, ir_e3, instr,
                                 irrep_normalization="component",
                                 path_normalization="element",
                                 shared_weights=True, internal_weights=False)
