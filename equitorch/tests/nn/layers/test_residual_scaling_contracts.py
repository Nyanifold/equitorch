"""Residual stack axes, signed/frozen scales and actual SeZM compositions.

Node coefficients, input gradients and Hessian indices carry global SO(3).
Radial inputs and local/global LayerScale parameters are invariant scalars;
focus and channel axes remain independent. Edge Wigner matrices carry dual
representation axes. Histories contain the same global node representation.
Source-coordinate parameter checks retain full Frobenius norms. The existing
interaction geometry tests independently transport all live geometry inputs.
"""

import copy

import pytest
import torch
from torch import nn

from equitorch.convert.models.dpa4 import from_reference
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.nn import SphericalInteraction, SphericalMessagePassing
from equitorch.tests.utils.metrics import (
    _source,
    _edge_inputs,
    _compare,
    _record_metrics,  # noqa: F401 - autouse comparison evidence fixture
    _METRICS,
)
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


def _pair(history, scaled, dtype, device):
    source = (
        _source("block")
        .SeZMInteractionBlock(
            lmax=2,
            mmax=1,
            channels=2,
            n_focus=2,
            focus_dim=2,
            so2_layers=2,
            n_atten_head=0,
            ffn_blocks=2,
            ffn_neurons=3,
            ffn_activation_function="silu",
            mlp_bias=True,
            layer_scale=scaled,
            full_attn_res="dependent" if history == "unit" else "none",
            block_attn_res="independent" if history == "block" else "none",
            dtype=dtype,
            seed=None,
            trainable=True,
        )
        .to(device)
    )
    with torch.no_grad():
        source.so2_conv.post_focus_mix.weight.normal_(std=0.2)
        for ffn in source.ffns:
            ffn.so3_linear_2.weight.normal_(std=0.2)
        for name, parameter in source.named_parameters():
            if "query_proj.weight" in name or "adamw_pseudo_query" in name:
                parameter.normal_(std=0.15)
        if scaled:
            for index, value in enumerate(source.so2_conv.adam_so2_layer_scales):
                value.copy_(value.new_tensor([[0.0, -0.7], [0.4, -0.2]]) + 0.1 * index)
            for index, value in enumerate(source.adam_ffn_layer_scales):
                value.copy_(value.new_tensor([0.0, -0.6]) + 0.2 * index)
    if scaled:
        source.so2_conv.adam_so2_layer_scales[1].requires_grad_(False)
        source.adam_ffn_layer_scales[0].requires_grad_(False)
    target, report = from_reference(source)
    assert report.complete
    if scaled:
        assert not target.message.layer_scales[1].requires_grad
        assert not target.ffn_scales[0].requires_grad
        assert target.message.layer_scales[0].requires_grad
        assert target.ffn_scales[1].requires_grad
    index, cache = _edge_inputs(2, 2, dtype, device)
    radial = torch.randn(8, 3, 2, dtype=dtype, device=device) * 0.3

    def original(module, value):
        return module(
            value,
            cache,
            radial,
            unit_history=[value * 0.4, value] if history != "none" else None,
        )[0]

    def native(module, value):
        return module(
            value,
            radial,
            index,
            cache.D_full,
            envelope=cache.edge_env,
            inverse_degree=cache.inv_sqrt_deg,
            source_weight=cache.edge_src_gate,
            rotation_inverse=cache.Dt_full,
            history=[value * 0.4, value] if history != "none" else None,
        )[0]

    return source, target, report, original, native


def _loss(value):
    norm2 = value.square().sum((-3, -2, -1))
    return (0.2 * norm2).sin().sum() + 0.1 * norm2.sum()


@pytest.mark.contract
@pytest.mark.parametrize("history", ["none", "unit", "block"])
@pytest.mark.parametrize("scaled", [False, True])
def test_actual_residual_signed_frozen_scales_and_source_hvps(
    history, scaled, dtype, device
):
    source, target, report, original, native = _pair(history, scaled, dtype, device)
    x = (torch.randn(5, 9, 1, 2, dtype=dtype, device=device) * 0.3).requires_grad_()
    a, b = original(source, x), native(target, x)
    _compare(a, b, "residual signed-scale forward", representation_axes=(-3,))
    ga, gb = [torch.autograd.grad(_loss(y), x, create_graph=True)[0] for y in (a, b)]
    _compare(ga, gb, "residual signed-scale gradient", representation_axes=(-3,))
    for _ in range(3):
        direction = torch.randn_like(x)
        ha, hb = [
            torch.autograd.grad((g * direction).sum(), x, retain_graph=True)[0]
            for g in (ga, gb)
        ]
        _compare(
            ha, hb, "residual signed-scale HVP", second=True, representation_axes=(-3,)
        )
    metrics = parameter_gradient_check(
        report,
        source,
        target,
        variable=x,
        reference_objective=lambda m, v: _loss(original(m, v)),
        target_objective=lambda m, v: _loss(native(m, v)),
        parameter_hvp_projections=3,
    )()
    _METRICS.extend(
        dict(
            name=name,
            dtype=str(dtype),
            worst_l2=m.worst_l2,
            reference_norm=m.reference_norm,
        )
        for name, m in metrics.items()
    )


def _interaction_args(target):
    return {
        name: getattr(target, name)
        for name in (
            "message",
            "ffns",
            "pre_message_norm",
            "post_message_norm",
            "pre_ffn_norms",
            "post_ffn_norms",
            "ffn_scales",
            "attention",
            "depth_message",
            "depth_ffns",
            "node_lmax",
            "checkpoint",
        )
    }


def _message_args(target):
    return {
        name: getattr(target, name)
        for name in (
            "layout",
            "input_linear",
            "output_linear",
            "linears",
            "norms",
            "activations",
            "radial_projection",
            "radial_mixer",
            "attention",
            "competition",
            "depth_residuals",
            "layer_scales",
            "node_product",
            "message_product",
            "inverse_scale",
            "compute_dtype",
        )
    }


@pytest.mark.contract
@pytest.mark.parametrize(
    "problem",
    [
        "local_shape",
        "global_shape",
        "local_count",
        "global_count",
        "local_history",
        "global_history",
        "missing_history",
        "unused_history",
        "node_degree",
        "local_tensor",
        "global_tensor",
    ],
)
def test_residual_stack_rejects_ambiguous_axes_and_incomplete_histories(problem):
    _, target, _, _, _ = _pair("unit", True, torch.float64, "cpu")
    local = problem.startswith("local")
    args = _message_args(target.message) if local else _interaction_args(target)
    key = "layer_scales" if local else "ffn_scales"
    if problem.endswith("shape"):
        args[key] = [
            nn.Parameter(value.flatten() if local else value[:, None])
            for value in args[key]
        ]
    elif problem.endswith("count"):
        args[key] = list(args[key])[:1]
    elif problem.endswith("tensor"):
        args[key] = [value.detach() for value in args[key]]
    elif problem == "local_history":
        args["depth_residuals"] = [nn.Identity()]
    elif problem == "global_history":
        args["depth_ffns"] = list(args["depth_ffns"])[:1]
    elif problem == "missing_history":
        args["depth_message"] = None
    elif problem == "unused_history":
        args["attention"] = None
    else:
        args["node_lmax"] = 1
    with pytest.raises(ValueError):
        (SphericalMessagePassing if local else SphericalInteraction)(**args)


@pytest.mark.contract
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.parametrize("history", ["none", "unit", "block"])
def test_signed_frozen_residual_cuda_compile_move_reload_and_hvps(history, dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    source, target, _, original, native = _pair(history, True, dtype, "cuda")
    restored = copy.deepcopy(target).cpu().cuda()
    restored.load_state_dict(target.state_dict())
    assert not restored.ffn_scales[0].requires_grad
    assert not restored.message.layer_scales[1].requires_grad
    x = (torch.randn(5, 9, 1, 2, dtype=dtype, device="cuda") * 0.3).requires_grad_()
    compiled = torch.compile(lambda value: native(restored, value), fullgraph=True)
    a, b = original(source, x), compiled(x)
    _compare(a, b, "compiled signed-scale source forward", representation_axes=(-3,))
    variables = (x,) + tuple(p for p in target.parameters() if p.requires_grad)
    restored_variables = (x,) + tuple(
        p for p in restored.parameters() if p.requires_grad
    )
    ga = torch.autograd.grad(_loss(native(target, x)), variables)
    gb = torch.autograd.grad(_loss(b), restored_variables)
    for index, (left, right) in enumerate(zip(ga, gb)):
        _compare(
            left,
            right,
            "compiled signed-scale gradient",
            representation_axes=(-3,) if index == 0 else tuple(range(left.ndim)),
        )

    def materialized(value, direction):
        return torch.func.jvp(
            torch.func.grad(lambda v: _loss(native(restored, v))),
            (value,),
            (direction,),
        )[1]

    compiled_hvp = torch.compile(materialized, fullgraph=True)
    gradient = torch.autograd.grad(_loss(a), x, create_graph=True)[0]
    for _ in range(3):
        direction = torch.randn_like(x)
        expected = torch.autograd.grad(
            (gradient * direction).sum(), x, retain_graph=True
        )[0]
        _compare(
            expected,
            compiled_hvp(x, direction),
            "compiled signed-scale input HVP",
            second=True,
            representation_axes=(-3,),
        )
