"""Shared tensor dot helpers.

Kept separate from test modules so callers share state without importing tests.
"""

import torch
import math
from equitorch import ChanneledIrreps
from equitorch.core.rotation import RepresentationMatrix

IR = "4x0+2x1+1x2+1x3+1x4"

C = 128


def _ch(C=C):
    return ChanneledIrreps(IR, C)


def _rot(irreps, ang):
    full = RepresentationMatrix(irreps).from_eulers(*ang).squeeze(0)
    D = {}
    off = 0
    for mul, ir in irreps:
        d = ir.dim
        D[str(ir)] = full[off : off + d * d].reshape(d, d)
        off += d * d
    return D


def _rotate(x, irreps, C, D_blocks):
    N = x.shape[0]
    out = []
    off = 0
    for mul, ir in irreps:
        d = ir.dim
        blk = x[:, off : off + mul * d, :].reshape(N, d, mul * C)
        blk = torch.einsum("nmd,lm->nld", blk, D_blocks[str(ir)])
        out.append(blk.reshape(N, mul * d, C))
        off += mul * d
    return torch.cat(out, dim=1)


def _manual(x, blocks, divided):
    """逐块模方收缩（TensorNorm 除 √(2l+1)）。

    块内 (m, i, r) 展平：逐副本模方 = reshape (d, mul, C) 按 m 维求和。
    """
    out = []
    for block in blocks:
        degree, d, mul, off = (
            block.irrep.l,
            block.irrep.dim,
            block.multiplicity,
            block.start,
        )
        blk = x[..., off : off + mul * d, :].reshape(*x.shape[:-2], d, mul, x.shape[-1])
        z = (blk**2).sum(dim=-3)
        if divided:
            z = z / math.sqrt(2 * degree + 1)
        out.append(z)
    return torch.cat(out, dim=-2)
