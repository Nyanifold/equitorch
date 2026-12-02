"""Shared ggnn layers helpers.

Kept separate from test modules so callers share state without importing tests.
"""

from __future__ import annotations
import torch
from equitorch.irreps.layout import TransposeIrrepsLayout
from equitorch.irreps.o3 import Irrep, Irreps


def _ref_to_eqt(x, blocks):
    parts = []
    off = 0
    for mul, ir in blocks:
        if isinstance(ir, tuple):
            ir = Irrep(ir[0], ir[1])
        length = mul * ir.dim
        lay = TransposeIrrepsLayout(Irreps([(mul, ir)]), device=x.device)
        parts.append(lay.mul_ir_to_ir_mul(x[:, off : off + length]))
        off += length
    return torch.cat(parts, dim=-1)
