"""Shared ggnn model helpers.

Kept separate from test modules so callers share state without importing tests.
"""

from __future__ import annotations
import torch
from equitorch.convert.models.ggnn import convert_atomic_data
from equitorch.data import SpeciesTable


def _cfg(num_layers=2, lmax=2, channel=8):
    return dict(
        type_map={1: 0, 6: 1, 7: 2, 8: 3},
        scale=0.1,
        shift=-1.2,
        num_convolution_layer=num_layers,
        channel=channel,
        lmax=lmax,
        is_parity=True,
        cutoff=5.0,
        cutoff_function={"cutoff_function_name": "XPLOR", "cutoff_on": 4.5},
        radial_basis={"bessel_basis_num": 8, "radial_basis_name": "bessel"},
        weight_nn_hidden_neurons=[16, 16],
        use_bias_in_linear=False,
        conv_denominator=2.5,
        train_denominator=False,
        conv_kwargs={"conv_type": "e3nn"},
        normalize_sph=True,
        self_connection="linear",
        act_radial="silu",
        act_scalar={"e": "silu", "o": "tanh"},
        act_gate={"e": "silu", "o": "tanh"},
        regress_forces=True,
        regress_stress=True,
    )


def _data(N=5, E=12):
    zs = torch.tensor([1, 6, 7, 8, 1])
    graph = {
        "atomic_numbers": zs,
        "pos": torch.randn(N, 3),
        "edge_vec": torch.randn(E, 3),
        "edge_index": torch.randint(0, N, (2, E)),
        "batch": torch.zeros(N, dtype=torch.long),
        "natoms": torch.tensor([N]),
        "cell": torch.eye(3).unsqueeze(0),
    }
    return convert_atomic_data(
        graph, species=SpeciesTable.from_type_map(_cfg()["type_map"])
    )
