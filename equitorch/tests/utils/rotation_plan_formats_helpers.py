"""Shared rotation plan formats helpers.

Kept separate from test modules so callers share state without importing tests.
"""

import math
import torch


def _definition(irreps, packed, mmax, inverse, flat):
    """Restrict rows of each explicitly owned square matrix, then embed blocks."""
    blocks, offset = [], 0
    for _, ir in irreps:
        d, r = ir.dim, min(mmax, ir.l)
        square = packed[..., offset : offset + d * d].reshape(*packed.shape[:-1], d, d)
        block = square[..., ir.l - r : ir.l + r + 1, :]
        if inverse:
            block = block.transpose(-1, -2)
            if ir.l > mmax:
                block = block * math.sqrt(d / (2 * mmax + 1))
        blocks.append(block)
        offset += d * d
    if flat:
        return torch.cat([b.flatten(-2) for b in blocks], dim=-1) if blocks else packed
    rows, columns = sum(b.shape[-2] for b in blocks), sum(b.shape[-1] for b in blocks)
    out = packed.new_zeros((*packed.shape[:-1], rows, columns))
    row = column = 0
    for block in blocks:
        h, w = block.shape[-2:]
        out[..., row : row + h, column : column + w] = block
        row, column = row + h, column + w
    return out if blocks else packed.reshape(*packed.shape[:-1], 0, 0)
