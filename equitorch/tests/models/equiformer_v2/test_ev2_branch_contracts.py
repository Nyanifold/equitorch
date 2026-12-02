"""Actual EV2 nonlinear policy and stochastic placement, beyond state shapes.

Features and feature gradients/HVPs carry SO(3) coefficient axes for invariant
objectives; parameters are invariant coordinates. Finite non-polynomial grid
activations retain source quadrature aliasing, so these compare source-coordinate
values/AD rather than claim exact grid rotation equivariance. Norm comparisons
preserve representation L2 and parameter Frobenius axes.
"""

import copy

import pytest
import torch
from torch import nn

from equitorch.convert import ConversionError
from equitorch.convert.models.equiformer_v2 import convert_ffn, convert_attention, convert_weights
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.tests.utils import equiformer_v2 as utils, symmetry
from equitorch.tests.utils.metrics import _compare, _METRICS, _record_metrics  # noqa: F401
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401

dtype, device = symmetry.dtype, symmetry.device

_MODES = {
    "gate": dict(use_gate_act=True, use_grid_mlp=False, use_sep_s2_act=True),
    "grid": dict(use_gate_act=False, use_grid_mlp=False, use_sep_s2_act=False),
    "separable": dict(use_gate_act=False, use_grid_mlp=False, use_sep_s2_act=True),
    "grid_mlp": dict(use_gate_act=False, use_grid_mlp=True, use_sep_s2_act=False),
    "grid_mlp_separable": dict(
        use_gate_act=False, use_grid_mlp=True, use_sep_s2_act=True
    ),
}


def _models(mode, dtype, device, *, lmax=1):
    cfg = utils.default_cfg(
        lmax=lmax,
        mmax=lmax,
        num_layers=1,
        sphere_channels=3,
        attn_hidden_channels=4,
        num_heads=2,
        attn_alpha_channels=2,
        attn_value_channels=2,
        ffn_hidden_channels=4,
        max_num_elements=10,
        edge_channels=3,
        num_distance_basis=4,
        **_MODES[mode],
    )
    with utils.default_dtype(dtype):
        source = utils.build_reference_model(cfg).to(device)
        target = utils.build_eqt_model(cfg).to(device)
    return source, target


def _source_call(module, x):
    embedding = utils._REF["so3"].SO3_Embedding(
        x.shape[0], [module.max_lmax], 3, x.device, x.dtype
    )
    embedding.embedding = x
    return module(embedding).embedding


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("mode", list(_MODES))
def test_actual_ev2_ffn_active_policies_and_source_parameter_hvps(mode, dtype, device):
    original, native = _models(mode, dtype, device)
    source, target = original.blocks[0].ffn, native.blocks[0].ffn
    report = convert_ffn(source, target)
    x = torch.randn(4, 4, 3, dtype=dtype, device=device, requires_grad=True)
    a, b = _source_call(source, x), target(x)
    _compare(a, b, "actual EV2 branch " + mode, representation_axes=(-2,))

    def loss(value):
        norm2 = value.square().sum((-2, -1))
        return (0.05 * norm2).sin().sum() + 0.1 * norm2.sum()

    ga, gb = [
        torch.autograd.grad(loss(value), x, create_graph=True)[0] for value in (a, b)
    ]
    _compare(ga, gb, "EV2 branch input gradient", representation_axes=(-2,))
    for _ in range(3):
        direction = torch.randn_like(x)
        ha, hb = [
            torch.autograd.grad((g * direction).sum(), x, retain_graph=True)[0]
            for g in (ga, gb)
        ]
        _compare(ha, hb, "EV2 branch input HVP", second=True, representation_axes=(-2,))
    metrics = parameter_gradient_check(
        report,
        source,
        target,
        variable=x,
        parameter_hvp_projections=3,
        reference_objective=lambda m, value: loss(_source_call(m, value)),
        target_objective=lambda m, value: loss(m(value)),
    )()
    _METRICS.extend(
        dict(
            name="EV2 branch " + name,
            dtype=str(dtype),
            worst_l2=value.worst_l2,
            reference_norm=value.reference_norm,
        )
        for name, value in metrics.items()
    )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "source_mode,target_mode", [("gate", "separable"), ("separable", "gate")]
)
@pytest.mark.parametrize("whole_model", [False, True])
def test_shape_identical_ev2_nonlinear_mismatch_is_rejected_atomically(
    source_mode, target_mode, whole_model
):
    original, _ = _models(source_mode, torch.float64, "cpu")
    _, native = _models(target_mode, torch.float64, "cpu")
    source, target = (
        (original, native)
        if whole_model
        else (original.blocks[0].ffn, native.blocks[0].ffn)
    )
    # At L=1 both branches have identical learned gating_linear/linear shapes.
    assert (
        original.blocks[0].ffn.gating_linear.weight.shape
        == native.blocks[0].ffn.gating_linear.weight.shape
    )
    before = {key: value.clone() for key, value in target.state_dict().items()}
    with pytest.raises(ConversionError, match="EV2 nonlinear branch policy") as caught:
        (convert_weights if whole_model else convert_ffn)(source, target)
    assert caught.value.report.unsupported and not caught.value.report.complete
    assert all(
        torch.equal(value, target.state_dict()[key]) for key, value in before.items()
    )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "problem",
    [
        "gate_scalar",
        "gate_value",
        "degree_route",
        "grid_activation",
        "scalar_mode",
        "grid_mlp_activation",
        "grid_dropout",
        "alpha_slope",
        "alpha_norm",
    ],
)
def test_ev2_active_nonparameter_and_dropout_policy_rejection(problem):
    mode = (
        "grid_mlp"
        if problem.startswith("grid_mlp") or problem == "grid_dropout"
        else "separable"
        if problem in ("grid_activation", "scalar_mode")
        else "gate"
    )
    source, native = _models(mode, torch.float64, "cpu", lmax=2)
    a, b = source.blocks[0].ffn, native.blocks[0].ffn
    convert = convert_ffn
    if problem == "gate_scalar":
        b.gate_act.scalar_act = nn.Tanh()
    elif problem == "gate_value":
        b.gate_act.gate_act = nn.SiLU()
    elif problem == "degree_route":
        b.gate_act.tensor_gate.gate_indices.copy_(
            b.gate_act.tensor_gate.gate_indices.flip(0)
        )
    elif problem == "grid_activation":
        b.s2_act.activation = nn.Tanh()
    elif problem == "scalar_mode":
        b.s2_act.scalar_mode = "add"
    elif problem == "grid_mlp_activation":
        b.grid_mlp[1] = nn.Tanh()
    elif problem == "grid_dropout":
        b.grid_mlp.append(nn.Dropout(0.2))
    else:
        a, b = source.blocks[0].ga, native.blocks[0].ga
        convert = convert_attention
        if problem == "alpha_slope":
            b.alpha_act.negative_slope = 0.5
        else:
            b.alpha_norm.eps = 0.03
    before = {key: value.clone() for key, value in b.state_dict().items()}
    with pytest.raises(ConversionError) as caught:
        convert(a, b)
    assert caught.value.report.unsupported and not caught.value.report.complete
    assert all(torch.equal(value, b.state_dict()[key]) for key, value in before.items())


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "mode,flag", [("gate", "use_sep_s2_act"), ("grid_mlp", "use_gate_act")]
)
def test_current_inactive_ev2_flags_do_not_create_a_different_math_policy(mode, flag):
    source, native = _models(mode, torch.float64, "cpu")
    target = native.blocks[0].ffn
    setattr(target, flag, not getattr(target, flag))
    assert convert_ffn(source.blocks[0].ffn, target).complete
    x = torch.randn(4, 4, 3, dtype=torch.float64)
    _compare(
        _source_call(source.blocks[0].ffn, x),
        target(x),
        "EV2 inactive flag",
        representation_axes=(-2,),
    )


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("mode", ["gate", "grid_mlp_separable"])
def test_ev2_current_policy_compiled_and_reload(mode, dtype):
    source, native = _models(mode, dtype, "cuda")
    original, target = source.blocks[0].ffn, native.blocks[0].ffn
    assert convert_ffn(original, target).complete
    restored = copy.deepcopy(target)
    restored.load_state_dict(target.state_dict(), strict=True)
    x = torch.randn(4, 4, 3, dtype=dtype, device="cuda", requires_grad=True)
    expected, actual = target(x), torch.compile(restored, fullgraph=True)(x)
    _compare(
        _source_call(original, x),
        actual,
        "compiled EV2 current policy",
        representation_axes=(-2,),
    )
    variables = [(x, *target.parameters()), (x, *restored.parameters())]
    gradients = [
        torch.autograd.grad(value.square().sum(), var)
        for value, var in zip((expected, actual), variables)
    ]
    for index, (a, b) in enumerate(zip(*gradients)):
        _compare(
            a,
            b,
            "compiled EV2 policy gradient",
            second=True,
            representation_axes=(-2,) if index == 0 else tuple(range(a.ndim)),
        )
