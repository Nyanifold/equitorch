"""Shared support extracted from test_symmetric_contraction.py."""

import torch

from equitorch import ChanneledIrreps, SymmetricContraction

from equitorch.core.rotation import RepresentationMatrix

IR = '1x0+1x1+1x2'

D = 9   # Each l occurs once here; nonuniform base copies are tested separately.

C = 64

def _ch(C=C):
    return ChanneledIrreps(IR, C)

def _build(C=C, correlation=3, internal_weights=True, seed=0):
    torch.manual_seed(seed)
    return SymmetricContraction(_ch(C), _ch(C), correlation,
                                internal_weights=internal_weights)

def _rot_blocks(irreps, ang):
    full = RepresentationMatrix(irreps).from_eulers(*ang).squeeze(0)
    D = {}
    off = 0
    for mul, ir in irreps:
        d = ir.dim
        D[str(ir)] = full[off:off + d * d].reshape(d, d)
        off += d * d
    return D

def _rotate(x, irreps, C, D_blocks):
    """channeled 输入旋转（块内 m 维转、channel 不动）。"""
    N = x.shape[0]
    out = []
    off = 0
    for mul, ir in irreps:
        d = ir.dim
        blk = x[:, off:off + mul * d, :].reshape(N, d, mul * C)
        blk = torch.einsum('nmd,lm->nld', blk, D_blocks[str(ir)])
        out.append(blk.reshape(N, mul * d, C))
        off += mul * d
    return torch.cat(out, dim=1)
