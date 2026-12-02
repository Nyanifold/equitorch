"""Shared expert merge helpers.

Kept separate from test modules so callers share state without importing tests.
"""

from equitorch.tests.utils.uma_expert_backbone_helpers import _data


def _consistent(dtype, device, *, selected=0):
    data = _data(dtype, device)
    numbers = data["atomic_numbers"].reshape(2, 3)
    data["atomic_numbers"] = (
        numbers[selected : selected + 1].expand(2, 3).clone().reshape(-1)
    )
    for key in ("charge", "spin"):
        data[key] = data[key][selected : selected + 1].expand(2).clone()
    data["dataset"] = [None, None]
    return data
