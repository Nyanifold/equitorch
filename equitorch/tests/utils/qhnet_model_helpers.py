"""Shared qhnet model helpers.

Kept separate from test modules so callers share state without importing tests.
"""

import torch


def _data(dtype):
    return dict(
        pos=torch.tensor(
            [[0.0, 0.1, 0.0], [0.7, -0.2, 0.3], [0.2, 0.8, -0.3]], dtype=dtype
        ),
        atoms=torch.tensor([[1], [8], [1]]),
        batch=torch.zeros(3, dtype=torch.long),
        ptr=torch.tensor([0, 3]),
    )


def _target_inputs(prepared, position, anchor):
    result = {
        key: value.to(anchor.device) if isinstance(value, torch.Tensor) else value
        for key, value in prepared.items()
    }
    result["pos"] = position.to(anchor)
    return result
