"""Interaction recomputation retains residual histories and all live geometry.

Node coefficients carry global SO(3); radial channels, edge envelope, source
weights, inverse degree and learned scales are invariant. Wigner matrices and
inverse matrices carry two representation axes. Gradients/HVPs use the dual
actions in the same real basis. Comparisons retain coefficient L2, matrix
Frobenius and worst-vector errors, with original source tolerances.
"""

import copy

import pytest
import torch

from equitorch.convert.models.dpa4 import from_reference
from equitorch.tests.utils.metrics import (
    _source,
    _edge_inputs,
    _compare,
    _record_metrics,  # noqa: F401
)
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device
_AXES = [(-3,), (), (-2, -1), (), (), (), (-2, -1)]


def _setup(history, dtype, device):
    torch.manual_seed(913)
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
            layer_scale=True,
            full_attn_res="dependent" if history == "unit" else "none",
            block_attn_res="dependent" if history == "block" else "none",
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
        for name, value in source.named_parameters():
            if "layer_scales" in name:
                value.uniform_(0.2, 0.9)
            if "query_proj.weight" in name:
                value.normal_(std=0.2)
    plain, report = from_reference(source)
    enabled = copy.deepcopy(plain)
    enabled.checkpoint = "units"
    index, cache = _edge_inputs(2, 2, dtype, device)
    inputs = (
        torch.randn(5, 9, 1, 2, dtype=dtype, device=device) * 0.3,
        torch.randn(8, 3, 2, dtype=dtype, device=device) * 0.3,
        cache.D_full,
        cache.edge_env,
        cache.inv_sqrt_deg,
        cache.edge_src_gate * 0.2 + 0.4,
        cache.Dt_full,
    )

    def native(module, values):
        x, radial, rotation, envelope, degree, weights, inverse = values
        return module(
            x,
            radial,
            index,
            rotation,
            envelope=envelope,
            inverse_degree=degree,
            source_weight=weights,
            rotation_inverse=inverse,
            history=[x * 0.4, x] if history != "none" else None,
        )

    def original(values):
        x, radial, rotation, envelope, degree, weights, inverse = values
        current_cache = cache._replace(
            D_full=rotation,
            Dt_full=inverse,
            edge_env=envelope,
            inv_sqrt_deg=degree,
            edge_src_gate=weights,
        )
        return source(
            x,
            current_cache,
            radial,
            unit_history=[x * 0.4, x] if history != "none" else None,
        )

    return source, plain, enabled, report, inputs, native, original


def _loss(output, probe):
    value = output[0]
    return ((value * probe).sum() / 10).sin() + 0.03 * value.square().sum()


def _outputs(a, b):
    from torch.utils._pytree import tree_flatten

    left, spec = tree_flatten(a)
    right, other = tree_flatten(b)
    assert spec == other
    for i, (u, v) in enumerate(zip(left, right)):
        if u is None:
            assert v is None
        else:
            _compare(
                u, v, f"checkpoint residual/history {i}", representation_axes=(-3,)
            )


@pytest.mark.backend
@pytest.mark.parametrize("history", ["none", "unit", "block"])
def test_actual_interaction_all_inputs_checkpoint_and_multiple_forwards(
    history, dtype, device
):
    source, plain, enabled, report, values, native, original = _setup(
        history, dtype, device
    )
    assert report.complete
    assert set(plain.state_dict()) == set(enabled.state_dict())
    first = tuple(v.detach().requires_grad_() for v in values)
    second = tuple((v.detach() * 0.91 + 0.02).requires_grad_() for v in values)
    probe = torch.randn_like(first[0])
    entries = []
    hook = enabled.message.register_forward_pre_hook(lambda *_: entries.append(1))
    try:
        expected = [original(first), original(second)]
        direct = [native(plain, first), native(plain, second)]
        checked = [native(enabled, first), native(enabled, second)]
        assert len(entries) == 2
        for a, b, c in zip(expected, direct, checked):
            _outputs(a, b)
            _outputs(a, c)
        variables = (*first, *second)
        losses = [
            sum(
                _loss(out, probe) * (1 if i == 0 else 0.7)
                for i, out in enumerate(group)
            )
            for group in (expected, checked)
        ]
        ga, gb = [
            torch.autograd.grad(loss, variables, create_graph=True) for loss in losses
        ]
        assert len(entries) > 2
        for i, (a, b) in enumerate(zip(ga, gb)):
            _compare(
                a,
                b,
                f"all live checkpoint gradient {i}",
                representation_axes=_AXES[i % 7],
            )
        for _ in range(3):
            tangent = tuple(torch.randn_like(v) * 0.1 for v in variables)
            ha, hb = [
                torch.autograd.grad(
                    sum((g * t).sum() for g, t in zip(grad, tangent)),
                    variables,
                    retain_graph=True,
                )
                for grad in (ga, gb)
            ]
            assert ha[0].norm() > 1e-5
            for i, (a, b) in enumerate(zip(ha, hb)):
                _compare(
                    a,
                    b,
                    f"all live checkpoint 3HVP {i}",
                    second=True,
                    representation_axes=_AXES[i % 7],
                )
    finally:
        hook.remove()


@pytest.mark.backend
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("history", ["none", "unit", "block"])
def test_interaction_checkpoint_fullgraph_all_inputs_and_parameters(history, dtype):
    _, plain, enabled, _, values, native, _ = _setup(history, dtype, "cuda")
    torch._dynamo.reset()
    compiled = torch.compile(
        lambda *v: native(enabled, v), fullgraph=True, dynamic=False
    )
    values = tuple(v.detach().requires_grad_() for v in values)
    compiled(*values)
    a, b = compiled(*values), native(plain, values)
    _outputs(a, b)
    probe = torch.randn_like(values[0])
    ga = torch.autograd.grad(_loss(a, probe), (*values, *enabled.parameters()))
    gb = torch.autograd.grad(_loss(b, probe), (*values, *plain.parameters()))
    for i, (u, v) in enumerate(zip(ga, gb)):
        axes = _AXES[i] if i < 7 else tuple(range(u.ndim))
        _compare(
            u,
            v,
            f"interaction compiled live/parameter gradient {i}",
            representation_axes=axes,
        )
