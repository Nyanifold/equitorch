"""Shared scale shift models helpers.

Kept separate from test modules so callers share state without importing tests.
"""

import importlib
import torch
from e3nn import o3


def _graph(dtype, device):
    pos = torch.tensor(
        [
            [0.1, -0.2, 0.3],
            [0.8, 0.2, -0.1],
            [-0.3, 0.9, 0.4],
            [0.3, 0.1, -0.2],
            [1.2, -0.4, 0.7],
            [-0.6, 0.5, 0.8],
        ],
        dtype=dtype,
        device=device,
    )
    types = torch.tensor([0, 1, 0, 1, 0, 1], device=device)
    e = torch.tensor([[1, 2, 0, 2, 0, 1], [0, 0, 1, 1, 2, 2]], device=device)
    return dict(
        pos=pos,
        node_attrs=torch.nn.functional.one_hot(types, 2).to(dtype),
        atom_types=types,
        edge_index=torch.cat((e, e + 3), 1),
        batch=torch.arange(2, device=device).repeat_interleave(3),
        cell=torch.eye(3, dtype=dtype, device=device).expand(2, 3, 3) * 5.0,
        unit_shifts=torch.zeros(12, 3, dtype=dtype, device=device),
        head=torch.tensor([0, 1], device=device),
        ptr=torch.tensor([0, 3, 6], device=device),
    )


def _mace(dtype, device, *, multi=True, pair=False):

    reference_module = importlib.import_module("mace.modules.models")
    source_block = importlib.import_module("mace.modules.blocks")
    from equitorch.nn.models.mace import ScaleShiftMACE

    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        args = dict(
            r_max=4.0,
            num_bessel=4,
            num_polynomial_cutoff=6,
            max_ell=1,
            num_interactions=2,
            num_elements=2,
            hidden_irreps="3x0e + 3x1o",
            MLP_irreps="3x0e",
            atomic_energies=[[0.2, 0.5], [0.7, -0.3]] if multi else [0.2, 0.5],
            avg_num_neighbors=3.0,
            atomic_numbers=[1, 6],
            correlation=2,
            radial_MLP=[4],
            heads=["a", "b"] if multi else ["a"],
            pair_repulsion=pair,
        )
        src = dict(
            args,
            hidden_irreps=o3.Irreps(args["hidden_irreps"]),
            MLP_irreps=o3.Irreps(args["MLP_irreps"]),
            interaction_cls=source_block.RealAgnosticResidualInteractionBlock,
            interaction_cls_first=source_block.RealAgnosticResidualInteractionBlock,
            gate=torch.nn.functional.silu,
        )
        scale, shift = ([0.0, -1.3], [0.4, -0.2]) if multi else (1.7, 0.3)
        source = reference_module.ScaleShiftMACE(
            atomic_inter_scale=scale, atomic_inter_shift=shift, **src
        ).to(device)
        target = ScaleShiftMACE(
            atomic_inter_scale=scale, atomic_inter_shift=shift, **args
        ).to(device)
    finally:
        torch.set_default_dtype(previous)
    from equitorch.convert.models.mace import convert_weights

    return source, target, convert_weights(source, target)
