"""Shared equiformer v3 layers helpers.

Kept separate from test modules so callers share state without importing tests.
"""

from __future__ import annotations
import torch
from equitorch.irreps.o3 import Irreps
from equitorch.core.rotation import _rectangular_from_flat
from equitorch.core.wigner_d import WignerD


def _wigner_pair(B, lmax, mmax):
    ir = Irreps(" + ".join(f"1x{degree}" for degree in range(lmax + 1)))
    calc = WignerD(lmax=lmax, irreps=ir)
    q = torch.randn(B, 4)
    q = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    D_flat = calc(q)
    w = _rectangular_from_flat(ir, D_flat, mmax, inverse=False)
    w_inv = _rectangular_from_flat(ir, D_flat, mmax, inverse=True)
    return w, w_inv
