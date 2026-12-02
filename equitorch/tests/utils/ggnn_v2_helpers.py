"""Shared ggnn v2 helpers.

Kept separate from test modules so callers share state without importing tests.
"""

import copy
import torch
from equitorch.data import SpeciesTable
from equitorch.nn.models.ggnn import EquFlashV2
from equitorch.convert.models.ggnn import convert_atomic_data


def configuration(
    conv="full", nonlinear="gate", architecture="equflash", ff="feedforward"
):
    options = {"contraction_degree": 2} if nonlinear == "symmetric_contraction" else {}
    return dict(
        type_map={1: 0, 6: 1, 8: 2},
        scale=0.1,
        shift=-1.2,
        irreps_manual=["3x0e", "3x0e+3x1o+3x2e", "3x0e"],
        lmax=2,
        cutoff=5.0,
        cutoff_function={"cutoff_function_name": "XPLOR", "cutoff_on": 4.5},
        radial_basis={"radial_basis_name": "bessel", "bessel_basis_num": 4},
        regress_forces=True,
        regress_stress=True,
        interaction_type=architecture,
        interaction_kwargs=dict(
            sc_type="identity" if architecture == "equflash" else "linear",
            conv_type=conv,
            conv_kwargs=dict(
                weight_nn_layers=[5], denominator=2.5, train_denominator=True
            ),
            nonlinear_type=nonlinear,
            nonlinear_kwargs=options,
        ),
        feedforward_type=ff,
        feedforward_kwargs={"nonlinear_type": nonlinear, "nonlinear_kwargs": options},
    )


def data(dtype, device, *, species=None):
    graph = dict(
        atomic_numbers=torch.tensor([1, 6, 8], device=device),
        edge_vec=torch.tensor(
            [
                [0.7, 0.1, 0.2],
                [-0.1, 0.8, 0.2],
                [-0.6, -0.9, -0.4],
                [-0.7, -0.1, -0.2],
                [0.1, -0.8, -0.2],
                [0.6, 0.9, 0.4],
            ],
            dtype=dtype,
            device=device,
        ),
        edge_index=torch.tensor(
            [[0, 1, 2, 0, 1, 2], [1, 2, 0, 2, 0, 1]], device=device
        ),
        batch=torch.zeros(3, dtype=torch.long, device=device),
        natoms=torch.tensor([3], device=device),
        cell=torch.eye(3, dtype=dtype, device=device).unsqueeze(0),
        pos=torch.zeros(3, 3, dtype=dtype, device=device),
    )

    return convert_atomic_data(
        graph,
        species=species or SpeciesTable.from_type_map(configuration()["type_map"]),
    )


def build(cfg, dtype, device):
    from equitorch.tests.utils.ggnn import import_reference_equflash_v2

    original = import_reference_equflash_v2()
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        reference = original.EquFlashV2(copy.deepcopy(cfg)).to(device)
        target = EquFlashV2(copy.deepcopy(cfg)).to(device)
    finally:
        torch.set_default_dtype(previous)
    return reference, target
