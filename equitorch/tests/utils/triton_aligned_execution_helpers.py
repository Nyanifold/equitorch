"""Shared triton aligned execution helpers.

Kept separate from test modules so callers share state without importing tests.
"""

import torch


def _inputs(dtype, C, E):
    torch.manual_seed(697)
    x = torch.randn(11, 9, C, dtype=dtype, device="cuda", requires_grad=True)
    edges = torch.stack(
        (
            torch.arange(E, device="cuda") % 11,
            (torch.arange(E, device="cuda") * 3 + 1) % 11,
        )
    )
    w = torch.zeros(E, 9, 9, dtype=dtype, device="cuda")
    for start, stop in ((0, 1), (1, 4), (4, 9)):
        w[:, start:stop, start:stop] = (
            torch.randn(E, stop - start, stop - start, dtype=dtype, device="cuda") * 0.1
        )
    return x, edges, w.requires_grad_()
