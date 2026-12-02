"""Shared fairchem parity helpers.

Kept separate from test modules so callers share state without importing tests.
"""

from __future__ import annotations
import torch


def _data():
    torch.manual_seed(1)
    N, E = 5, 6
    pos = torch.randn(N, 3)
    atomic_numbers = torch.randint(1, 10, (N,))
    batch = torch.zeros(N, dtype=torch.long)
    cell = torch.eye(3).unsqueeze(0) * 10
    cell_offsets = torch.zeros(E, 3, dtype=torch.long)
    edge_index = torch.tensor([[0, 1, 2, 3, 4, 0], [1, 2, 3, 4, 0, 1]])
    natoms = torch.tensor([N])
    nedges = torch.tensor([E])
    charge = torch.zeros(1)
    spin = torch.zeros(1)
    return dict(
        pos=pos,
        atomic_numbers=atomic_numbers,
        batch=batch,
        cell=cell,
        cell_offsets=cell_offsets,
        natoms=natoms,
        nedges=nedges,
        edge_index=edge_index,
        charge=charge,
        spin=spin,
    )


def _small_cfg(**overrides):
    cfg = dict(
        max_num_elements=10,
        sphere_channels=4,
        lmax=2,
        mmax=2,
        cutoff=5.0,
        edge_channels=3,
        num_distance_basis=8,
        num_layers=1,
        hidden_channels=5,
        use_dataset_embedding=False,
        otf_graph=False,
    )
    cfg.update(overrides)
    return cfg
