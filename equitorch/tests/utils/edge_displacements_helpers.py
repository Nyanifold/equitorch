"""Shared edge displacements helpers.

Kept separate from test modules so callers share state without importing tests.
"""

import torch


def _data(dtype, device):
    pos = torch.tensor(
        [
            [0.1, 0.2, 0.3],
            [0.3, 0.4, 0.6],
            [0.9, -0.2, 0.4],
            [-0.2, 0.8, 0.1],
            [0.6, 0.5, -0.1],
            [0.4, -0.3, 0.7],
        ],
        dtype=dtype,
        device=device,
    )
    batch = torch.tensor([0, 2, 0, 2, 0, 2], device=device)
    edges = torch.tensor(
        [[0, 2, 4, 1, 3, 5, 0, 3], [2, 4, 0, 3, 5, 1, 4, 1]], device=device
    )
    cell = torch.eye(3, dtype=dtype, device=device).repeat(4, 1, 1) * 2
    cell[:, 0, 1] = 0.3
    shifts = torch.tensor(
        [
            [1, 0, 0],
            [0, 1, 0],
            [-1, 0, 0],
            [0, -1, 0],
            [0, 0, 1],
            [0, 0, -1],
            [1, 0, 0],
            [-1, 0, 0],
        ],
        dtype=dtype,
        device=device,
    )
    return pos, cell, shifts, batch, edges
