"""Shared conversion transactions helpers.

Kept separate from test modules so callers share state without importing tests.
"""

import torch


def _snapshot(model):
    return {
        name: value.detach().clone()
        for name, value in (
            *model.named_parameters(remove_duplicate=False),
            *model.named_buffers(remove_duplicate=False),
        )
    }


def _unchanged(model, before):
    current = _snapshot(model)
    assert current.keys() == before.keys()
    for name, value in before.items():
        assert torch.equal(value, current[name]), name
