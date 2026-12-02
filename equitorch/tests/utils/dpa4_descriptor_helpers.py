"""Shared dpa4 descriptor helpers.

Kept separate from test modules so callers share state without importing tests.
"""

import importlib
from functools import partial
import torch
from equitorch.tests.utils.metrics import (
    _source,
    _check as _module_check,
)


_check = partial(
    _module_check,
    input_hvp_projections=3,
    input_representation_axes=(-1,),
    objective=lambda value: value.square().sum() / value.shape[0],
)


def _reference(dtype, device, **profile):
    _source("norm")
    cls = importlib.import_module("deepmd.pt.model.descriptor.sezm").DescrptSeZM
    options = dict(
        ntypes=2,
        sel=4,
        channels=3,
        lmax=2,
        n_blocks=1,
        so2_layers=1,
        ffn_neurons=4,
        s2_activation=[False, False],
        n_radial=4,
        radial_mlp=[4],
        use_amp=False,
        random_gamma=False,
        precision="float64" if dtype == torch.float64 else "float32",
    )
    options.update(profile)
    reference = cls(**options).to(device)
    with torch.no_grad():
        for name, parameter in reference.named_parameters():
            if any(
                key in name
                for key in (
                    "so3_linear_2.weight",
                    "post_focus_mix.weight",
                    "output_proj.matrix",
                )
            ):
                parameter.normal_(std=0.08)
            if "query_proj.weight" in name or "pseudo_query" in name:
                parameter.normal_(std=0.03)
    reference.radial_embedding.net[0].matrix.requires_grad_(False)
    return reference


def _graph(dtype, device):
    types = torch.tensor([[0, 1, 0], [1, 0, 1]], device=device)
    edges = torch.tensor([[1, 2, 0, 2, 0, 1], [0, 0, 1, 1, 2, 2]], device=device)
    edges = torch.cat((edges, edges + 3), dim=1)
    mask = torch.ones(12, dtype=torch.bool, device=device)
    mask[1] = False
    pos = torch.randn(6, 1, 1, 3, dtype=dtype, device=device) * 0.5
    pos[:, 0, 0, 0] += torch.tensor([0.0, 1.0, 2.0, 0.0, 1.0, 2.0], device=device)
    return pos, types, edges, mask
