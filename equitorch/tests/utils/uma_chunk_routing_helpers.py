"""Shared uma chunk routing helpers.

Kept separate from test modules so callers share state without importing tests.
"""

import torch
from equitorch.data import prepare_graph_partition


def _second(data):
    device = data["pos"].device
    result = dict(
        pos=data["pos"][[0, 1, 3, 4]] * 1.1,
        atomic_numbers=data["atomic_numbers"][[0, 1, 3, 4]],
        batch=torch.tensor([0, 0, 1, 1], device=device),
        edge_index=torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]], device=device),
        cell=data["cell"],
        cell_offsets=data["cell_offsets"][:4],
        natoms=torch.tensor([2, 2], device=device),
        nedges=torch.tensor([2, 2], device=device),
        charge=data["charge"] + 1.5,
        spin=data["spin"] + 2,
    )
    result["graph_partition"] = prepare_graph_partition(
        result["batch"], result["edge_index"], 2
    )
    return result


def _native(data, pos):
    result = dict(data, pos=pos)
    result["unit_shifts"] = -result.pop("cell_offsets")
    return result
