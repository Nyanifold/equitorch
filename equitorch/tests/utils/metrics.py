"""Shared dpa4 modules helpers.

Kept separate from test modules so callers share state without importing tests.
"""

import importlib
import json
import pytest
import torch
from equitorch.convert.base.verification import compare_tensor, parameter_gradient_check


_METRICS = []


@pytest.fixture(autouse=True)
def _record_metrics(record_property):
    _METRICS.clear()
    yield
    if _METRICS:
        record_property("dpa4_comparisons", json.dumps(_METRICS))


def _source(name):
    from equitorch.tests.utils.norm_unification_helpers import _sezm

    _sezm()
    return importlib.import_module("deepmd.pt.model.descriptor.sezm_nn." + name)


def _compare(
    a, b, name, *, second=False, representation_axes=(-3,), comparison_dtype=None
):
    # A higher-precision readout may accumulate a lower-precision backbone.
    # Its stored output dtype does not declare the computation's error budget.
    precision = a.dtype if comparison_dtype is None else comparison_dtype
    metric = compare_tensor(
        a,
        b,
        representation_axes=representation_axes,
        name=name,
        atol=(1e-8 if second else 1e-10)
        if precision == torch.float64
        else (1e-4 if second else 1e-5),
        rtol=(1e-6 if second else 1e-8)
        if precision == torch.float64
        else (1e-3 if second else 1e-4),
    )
    _METRICS.append(
        dict(
            name=name,
            dtype=str(a.dtype),
            computation_dtype=str(precision),
            worst_l2=metric.worst_l2,
            reference_norm=metric.reference_norm,
        )
    )


def _check(
    reference,
    target,
    conversion,
    x,
    reference_call=None,
    target_call=None,
    input_hvp_projections=1,
    input_representation_axes=(-3,),
    objective=None,
    comparison_dtype=None,
):
    rc = reference_call or (lambda module, value: module(value))
    tc = target_call or (lambda module, value: module(value))
    loss = objective or (lambda value: value.square().sum())
    x = x.detach().requires_grad_(True)
    a, b = rc(reference, x), tc(target, x)
    _compare(a, b, "forward", comparison_dtype=comparison_dtype)
    ga = torch.autograd.grad(loss(a), x, create_graph=True)[0]
    gb = torch.autograd.grad(loss(b), x, create_graph=True)[0]
    _compare(ga, gb, "input_gradient", representation_axes=input_representation_axes)
    for index in range(input_hvp_projections):
        direction = torch.randn_like(x)
        retain = index < input_hvp_projections - 1
        ha = torch.autograd.grad((ga * direction).sum(), x, retain_graph=retain)[0]
        hb = torch.autograd.grad((gb * direction).sum(), x, retain_graph=retain)[0]
        _compare(
            ha,
            hb,
            "input_HVP",
            second=True,
            representation_axes=input_representation_axes,
        )
    checked = parameter_gradient_check(
        conversion,
        reference,
        target,
        reference_objective=lambda module, value: loss(rc(module, value)),
        target_objective=lambda module, value: loss(tc(module, value)),
        variable=x,
        parameter_hvp_projections=3,
    )()
    assert checked
    for name, metric in checked.items():
        _METRICS.append(
            dict(
                name=name,
                dtype=str(x.dtype),
                worst_l2=metric.worst_l2,
                reference_norm=metric.reference_norm,
            )
        )


def _edge_inputs(degree, channels, dtype, device):
    N, E = 5, 8
    index = torch.tensor(
        [[0, 1, 2, 3, 4, 0, 2, 4], [1, 2, 3, 4, 0, 2, 4, 1]], device=device
    )
    envelope = torch.rand(E, 1, dtype=dtype, device=device) * 0.7 + 0.2
    gate = torch.tensor(
        [[1.0], [0.7], [0.0], [1.0], [0.8], [1.0], [0.4], [1.0]],
        dtype=dtype,
        device=device,
    )
    quat = torch.randn(E, 4, dtype=dtype, device=device)
    quat = quat / quat.norm(dim=-1, keepdim=True)
    rotation, inverse = (
        _source("wignerd").WignerDCalculator(degree, dtype=dtype).to(device)(quat)
    )
    deg = torch.zeros(N, dtype=dtype, device=device).index_add(
        0, index[1], envelope.square().squeeze(-1)
    )
    inv = (deg + 1e-7).rsqrt().reshape(N, 1, 1)
    cache = _source("edge_cache").EdgeFeatureCache(
        src=index[0],
        dst=index[1],
        edge_type_feat=torch.zeros(E, channels, dtype=dtype, device=device),
        edge_vec=torch.randn(E, 3, dtype=dtype, device=device),
        edge_rbf=torch.zeros(E, 3, dtype=dtype, device=device),
        edge_env=envelope,
        deg=deg,
        inv_sqrt_deg=inv,
        D_full=rotation,
        Dt_full=inverse,
        edge_src_gate=gate,
        edge_quat=quat,
    )
    return index, cache
