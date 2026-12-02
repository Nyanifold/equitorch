"""Actual scalar fitting and case FiLM, with invariant scalar derivatives.

Descriptors, frame/node parameters, case codes, outputs and weight coordinates
are invariant scalars. Node permutations transport types and node inputs; batch
ids explicitly broadcast graph conditions. No Cartesian vector axes occur in
these fitting-only tests. Hessians use three input and three weight directions.
"""

import importlib
from functools import partial
import pytest
import torch

from equitorch.convert.models.dpa4 import from_reference
from equitorch.tests.utils.metrics import (
    _source,
    _check as _module_check,
    _compare,
    _record_metrics,  # noqa: F401 - autouse metrics fixture
)
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils import symmetry

from equitorch.tests.utils.dpa4_fitting_helpers import (
    _fitting as _fitting,
)

dtype, device = symmetry.dtype, symmetry.device
_check = partial(_module_check, input_hvp_projections=3)


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "config",
    [
        {},
        {"neuron": []},
        {"mixed_types": False},
        {"exclude_types": [1]},
        {"numb_fparam": 2, "numb_aparam": 1, "default_fparam": [0.2, 0.8]},
        {"dim_case_embd": 3},
        {"dim_case_embd": 3, "case_film_embd": True},
        {"dim_case_embd": 3, "case_film_embd": True, "mixed_types": False},
        {"atom_ener": [None, [0.2]], "mixed_types": False},
        {"atom_ener": [None, [0.2]], "numb_fparam": 2, "numb_aparam": 1},
        {"numb_aparam": 1, "use_aparam_as_mask": True},
        {"ordinary": True, "resnet_dt": True, "mixed_types": False, "dim_case_embd": 3},
    ],
)
def test_actual_fitting_all_parameters(config, dtype, device):
    reference = _fitting(dtype, device, **config)
    target, report = from_reference(reference)
    types = torch.tensor([[0, 1, 0], [1, 0, 1]], device=device)
    batch = torch.arange(2, device=device).repeat_interleave(3)

    def unpack(value):
        value = value[:, 0, 0]
        return (
            value[:, :3].reshape(2, 3, 3),
            value.reshape(2, 3, -1)[:, 0, 3:5],
            value[:, 5:].reshape(2, 3, 1),
        )

    def rc(module, value):
        descriptor, frame, atomic = unpack(value)
        result = module(
            descriptor, types, fparam=frame, aparam=atomic, return_atomic_feature=True
        )
        return torch.cat(
            (result["energy"].reshape(6, 1), result["atomic_feature"].reshape(6, -1)),
            dim=-1,
        ).to(dtype)[:, None, None]

    def tc(module, value):
        descriptor, frame, atomic = unpack(value)
        result, hidden = module(
            descriptor.reshape(6, 3),
            types.flatten(),
            batch,
            2,
            frame=frame,
            atomic=atomic.reshape(6, 1),
        )
        return torch.cat((result, hidden), dim=-1).to(dtype)[:, None, None]

    value = torch.randn(6, 1, 1, 6, dtype=dtype, device=device)
    _check(reference, target, report, value, reference_call=rc, target_call=tc)
    assert report.complete


@pytest.mark.model
@pytest.mark.parity
def test_fitting_default_graph_parameters(dtype, device):
    reference = _fitting(
        dtype,
        device,
        numb_fparam=2,
        default_fparam=[0.2, 0.8],
        dim_case_embd=3,
        case_film_embd=True,
    )
    target, _ = from_reference(reference)
    x = torch.randn(2, 3, 3, dtype=dtype, device=device)
    t = torch.tensor([[0, 1, 0], [1, 0, 1]], device=device)
    a = reference(x, t)["energy"]
    b, _ = target(
        x.reshape(6, 3),
        t.flatten(),
        torch.arange(2, device=device).repeat_interleave(3),
        2,
    )
    _compare(
        a.reshape(6, 1, 1, 1).to(dtype), b[:, None, None].to(dtype), "default_fparam"
    )


@pytest.mark.model
@pytest.mark.parity
def test_single_type_routing_is_explicit(dtype, device):
    _source("norm")
    cls = importlib.import_module("deepmd.pt.model.task.sezm_ener").SeZMEnergyFittingNet
    source = cls(
        ntypes=1,
        dim_descrpt=3,
        neuron=[4],
        mixed_types=False,
        precision="float64" if dtype == torch.float64 else "float32",
    ).to(device)
    target, _ = from_reference(source)
    x = torch.randn(2, 3, 3, dtype=dtype, device=device)
    types = torch.tensor([[0, -1, 0], [0, 0, -1]], device=device)
    a = source(x, types, return_atomic_feature=True)
    b, h = target(
        x.reshape(6, 3),
        types.flatten(),
        torch.arange(2, device=device).repeat_interleave(3),
        2,
    )
    assert not target.shared_types
    _compare(
        a["energy"].reshape(6, 1, 1, 1).to(dtype),
        b[:, None, None].to(dtype),
        "single_type_property",
    )
    _compare(
        a["atomic_feature"].reshape(6, 1, 1, 4),
        h[:, None, None],
        "single_type_features",
    )
