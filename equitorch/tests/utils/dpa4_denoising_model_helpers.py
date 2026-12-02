"""Shared dpa4 denoising model helpers.

Kept separate from test modules so callers share state without importing tests.
"""

import torch
from equitorch.convert.models.dpa4 import (
    to_reference_denoising_inputs,
    from_reference_denoising_outputs,
)
from equitorch.tests.utils.dpa4_energy_model_helpers import (
    _model as _energy_model,
    _inputs as _energy_inputs,
)


def _model(dtype, device, *, condition=False, exclude=False, bridge=False):
    source = _energy_model(
        dtype, device, condition=condition, exclude=exclude, bridge=bridge
    )
    source.set_active_mode("dens")
    source.to(device)  # source materializes new modules on env.DEVICE
    with torch.no_grad():
        source.atomic_model.out_std[0, :, 0] = torch.tensor([2.0, 5.0], device=device)
        source.atomic_model.dens_force_rmsd.fill_(3.7)
        for name, value in source.atomic_model.dens_fitting_net.named_parameters():
            if "projectors" in name:
                value.normal_(std=0.1)
    return source


def _inputs(dtype, device, *, images=False, empty=False, width=3):
    base = _energy_inputs(dtype, device, images=images)
    coord, types = base["coord"], base["atype"]
    if images:
        types = torch.cat((types, types[:, 1:2]), 1)
    nlist = torch.tensor([[[1, 2, -1], [0, 2, -1], [0, 1, -1]]], device=device).repeat(
        2, 1, 1
    )
    if images:
        nlist[:, 0, 0] = 3
    if empty:
        nlist.fill_(-1)
    if width == 6:
        nlist = torch.cat((nlist, nlist), -1)
    mapping = torch.arange(coord.shape[1], device=device).expand(2, -1).clone()
    if images:
        mapping[:, -1] = 1
    return dict(
        extended_coord=coord,
        extended_atype=types,
        nlist=nlist,
        mapping=mapping,
        force_input=torch.randn(2, 3, 3, dtype=dtype, device=device),
        noise_mask=torch.tensor(
            [[True, False, True], [False, True, False]], device=device
        ),
        fparam=base["fparam"],
        aparam=base["aparam"],
    )


def _raw_source_dens(module, inputs):
    raw = inputs["extended_coord"]
    N = inputs["nlist"].shape[1]
    return module.forward_common_lower_dens(
        raw.to(module.global_pt_float_precision),
        inputs["extended_atype"],
        inputs["mapping"],
        inputs["nlist"],
        inputs["extended_atype"][:, :N],
        inputs.get("fparam"),
        inputs.get("aparam"),
        module.reverse_precision_dict[raw.dtype],
        force_input=inputs.get("force_input"),
        noise_mask=inputs.get("noise_mask"),
        charge_spin=inputs.get("charge_spin"),
    )


def _source_dens(module, inputs):
    return from_reference_denoising_outputs(
        _raw_source_dens(module, to_reference_denoising_inputs(inputs))
    )


_OUTPUTS = (
    ("energy", "atomic_energy", False),
    ("energy_redu", "total_energy", False),
    ("dforce", "forces", True),
    ("energy_norm", "normalized_total_energy", False),
    ("atom_energy_norm", "normalized_atomic_energy", False),
    ("dforce_norm", "normalized_forces", True),
    ("clean_dforce_norm", "normalized_clean_forces", True),
    ("denoising_dforce_norm", "normalized_denoising_forces", True),
)
