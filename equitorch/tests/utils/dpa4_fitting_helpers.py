"""Shared dpa4 fitting helpers.

Kept separate from test modules so callers share state without importing tests.
"""

import importlib
import torch
from equitorch.tests.utils.metrics import (
    _source,
)


def _fitting(dtype, device, *, ordinary=False, **config):
    _source("norm")
    cls = (
        importlib.import_module("deepmd.pt.model.task.ener").EnergyFittingNet
        if ordinary
        else importlib.import_module(
            "deepmd.pt.model.task.sezm_ener"
        ).SeZMEnergyFittingNet
    )
    args = dict(
        ntypes=2,
        dim_descrpt=3,
        neuron=[4, 4],
        precision="float64" if dtype == torch.float64 else "float32",
    )
    args.update(config)
    module = cls(**args).to(device)
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            if "projectors" in name:
                parameter.normal_(std=0.1)
        module.bias_atom_e.normal_(std=0.2)
        if module.fparam_avg is not None:
            module.fparam_avg.fill_(0.3)
            module.fparam_inv_std.fill_(1.2)
        if module.aparam_avg is not None:
            module.aparam_avg.fill_(-0.2)
            module.aparam_inv_std.fill_(0.7)
        if module.case_embd is not None:
            module.case_embd.zero_()
            module.case_embd[1] = 1
    next(module.parameters()).requires_grad_(False)
    return module
