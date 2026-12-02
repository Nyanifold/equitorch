"""Actual transformer training contracts beyond parameter-only conversion.

Features/output/input gradients/Hessian axes carry SO(3) irreps. Degree/path
masks are invariant scalars. Grid dropout is an orientation-dependent sampled
field, so fixed arbitrary grid masks do not imply SO(3) equivariance; these
tests verify exact source training behavior using paired RNG snapshots. Edges/radial values
and all parameter coordinates are invariant. Output channels and graph masks
are independent axes. Tests compare representation L2 and source-coordinate
parameter Frobenius with mean/worst-vector checks, never component abs errors.
"""

import copy
import pytest
import torch

from equitorch.convert import ConversionError
from equitorch.convert.models.equiformer_v3 import (
    convert_attention,
    convert_ffn,
    convert_transformer,
)
from equitorch.tests.utils.metrics import _compare, _record_metrics, _METRICS  # noqa: F401
from equitorch.tests.utils import symmetry

from equitorch.tests.utils.stochastic_contracts_helpers import (
    _pair as _pair,
    verify_actual_nonzero_dropout_residual_transformer,
)

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.contract
@pytest.mark.cuda
@pytest.mark.parametrize(
    "activation,grid",
    [
        ("gate", False),
        ("s2", False),
        ("sep-merge_gates2_swiglu", False),
        ("sep-merge_s2_swiglu", True),
        ("sep-merge_gates2_swiglu", True),
    ],
)
def test_actual_nonzero_dropout_residual_transformer(activation, grid, dtype, device,
                                                    radial_degree=True, add_merge=False):
    return verify_actual_nonzero_dropout_residual_transformer(activation, grid, dtype, device, radial_degree, add_merge)


@pytest.mark.contract
@pytest.mark.parametrize(
    "problem",
    [
        "alpha",
        "mask",
        "mask_runtime",
        "attention",
        "gate_value",
        "ffn_value",
        "epsilon",
        "cap",
        "alpha_activation",
        "alpha_slope",
        "alpha_scale",
    ],
)
def test_nonstate_stochastic_mismatch_rejects_without_weight_mutation(problem):
    source, target, _ = _pair(
        torch.float32, "cpu", alpha_drop=0 if problem in ("alpha_slope", "alpha_scale") else 0.2
    )
    if problem == "alpha":
        target.ga.alpha_dropout.p = 0.3
    elif problem == "mask":
        target.ga.attn_softmax.exp_dropout = 0.3
    elif problem == "mask_runtime":
        target.ga.attn_softmax.dropout.p = 0.3
    elif problem == "attention":
        target.ga.attn_weights_dropout.p = 0.3
    elif problem == "gate_value":
        target.ga.act.gate_act[-1].p = 0.3
    elif problem == "ffn_value":
        target.ffn.act.scalar_act[-1].p = 0.3
    elif problem == "epsilon":
        target.ga.attn_softmax.epsilon = 0.1
    elif problem == "cap":
        target.ga.attn_softmax.softcap = 2.0
    elif problem == "alpha_slope":
        target.ga.alpha_act.negative_slope = 0.4
    elif problem == "alpha_scale":
        target.ga.alpha_act.scale = 0.7
    else:
        target.ga.alpha_act = torch.nn.Identity()
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ConversionError, match="Dropout|dropout|stochastic"):
        convert_transformer(source, target)
    assert all(torch.equal(before[k], v) for k, v in target.state_dict().items())


@pytest.mark.contract
def test_broken_source_separable_ffn_conversion_is_atomic():
    source, target, _ = _pair(torch.float32, "cpu", activation="sep_s2")
    x = torch.randn(4, 9, 4)
    with pytest.raises(RuntimeError, match="shape"):
        source.ffn(x)
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ConversionError, match="Original EV3 sep_s2 FFN"):
        convert_transformer(source, target)
    assert all(torch.equal(before[k], v) for k, v in target.state_dict().items())


@pytest.mark.contract
def test_broken_source_memory_attention_conversion_is_atomic():
    source, target, _ = _pair(
        torch.float32, "cpu", activation="sep_s2_swiglu_mem", grid=True
    )
    before = copy.deepcopy(target.ga.state_dict())
    with pytest.raises(ConversionError, match="Original EV3 memory grid kernel"):
        convert_attention(source.ga, target.ga)
    assert all(torch.equal(before[k], v) for k, v in target.ga.state_dict().items())


@pytest.mark.contract
def test_ev2_standalone_module_conversions():
    from equitorch.tests.utils import equiformer_v2 as utils
    from equitorch.convert.models import equiformer_v2 as convert

    cfg = utils.default_cfg(drop_path_rate=0.2, proj_drop=0.15)
    source = utils.build_reference_model(cfg)
    target = utils.build_eqt_model(cfg)
    original, native = source.blocks[0], target.blocks[0]
    assert convert.convert_attention(original.ga, native.ga).complete
    assert convert.convert_ffn(original.ffn, native.ffn).complete
    assert convert.convert_transformer(original, native).complete


@pytest.mark.contract
@pytest.mark.cuda
def test_actual_single_channel_separable_ffn(dtype, device):
    source, target, _ = _pair(dtype, device, activation="sep_s2", hidden=1)
    assert convert_ffn(source.ffn, target.ffn).complete
    x = torch.randn(4, 9, 4, dtype=dtype, device=device, requires_grad=True)
    rng_devices = [torch.cuda.current_device()] if device == "cuda" else []
    outputs = []
    for module in (source.ffn, target.ffn):
        with torch.random.fork_rng(devices=rng_devices):
            torch.manual_seed(330)
            outputs.append(module(x))
    _compare(*outputs, "actual single-channel sep_s2 FFN", representation_axes=(-2,))
    gradients = [torch.autograd.grad(y.square().sum(), x, create_graph=True)[0]
                 for y in outputs]
    _compare(*gradients, "single-channel FFN gradient", representation_axes=(-2,))
    direction = torch.randn_like(x)
    hessian = [torch.autograd.grad((g * direction).sum(), x)[0] for g in gradients]
    _compare(*hessian, "single-channel FFN HVP", second=True, representation_axes=(-2,))


@pytest.mark.contract
@pytest.mark.cuda
@pytest.mark.parametrize("dim", [0, 1, -1])
def test_actual_transposed_softmax_followed_by_dropout(dim, dtype, device):
    from equitorch.tests.utils.softmax_unification_helpers import _ev3
    from equitorch.core.scatter import ScatterSoftmax

    # Einsum attention logits have edge-major logical shape and edge-minor
    # storage. Both exponential dropout and its downstream dropout must retain
    # the source's assignment of RNG draws to logical scalar coordinates.
    x = torch.randn(3, 2, 8, dtype=dtype, device=device).permute(2, 1, 0)
    x = x.movedim(0, dim).requires_grad_(True)
    weight = torch.rand(8, dtype=dtype, device=device, requires_grad=True)
    index = torch.tensor([0, 0, 1, 1, 1, 3, 3, 3], device=device)
    axis = dim % x.ndim
    shape = [1] * x.ndim
    shape[axis] = 8
    source = _ev3().GraphSoftmax(eps=0.03, exp_dropout=0.2, softcap=1.7)
    target = ScatterSoftmax(
        epsilon=0.03, epsilon_mode="add", exp_dropout=0.2, softcap=1.7
    )
    following = torch.nn.Dropout(0.3)
    rng_devices = [torch.cuda.current_device()] if device == "cuda" else []

    def call(original):
        with torch.random.fork_rng(devices=rng_devices):
            torch.manual_seed(330)
            normalized = (
                source(x, index=index, num_nodes=5, dim=dim,
                       exp_rescale=weight.reshape(shape))
                if original
                else target(x, index, 5, weights=weight, dim=dim)
            )
            result = following(normalized)
            state = torch.cuda.get_rng_state() if device == "cuda" else torch.get_rng_state()
            return result, normalized.stride(), state.clone()

    a, sa, ra = call(True)
    b, sb, rb = call(False)
    assert sa == sb
    assert torch.equal(ra, rb)
    _compare(a, b, "transposed dropout chain", representation_axes=())
    probe = torch.randn_like(a)
    variables = (x, weight)
    ga = torch.autograd.grad((a * probe).sum().sin(), variables, create_graph=True)
    gb = torch.autograd.grad((b * probe).sum().sin(), variables, create_graph=True)
    for left, right in zip(ga, gb):
        _compare(left, right, "transposed dropout gradient", representation_axes=())
    for _ in range(3):
        directions = tuple(torch.randn_like(v) for v in variables)
        ha = torch.autograd.grad(
            sum((g * d).sum() for g, d in zip(ga, directions)),
            variables, retain_graph=True,
        )
        hb = torch.autograd.grad(
            sum((g * d).sum() for g, d in zip(gb, directions)),
            variables, retain_graph=True,
        )
        for left, right in zip(ha, hb):
            _compare(left, right, "transposed dropout HVP", second=True,
                     representation_axes=())


@pytest.mark.contract
@pytest.mark.compile
def test_transposed_softmax_fullgraph_derivatives(dtype, device):
    from equitorch.core.scatter import ScatterSoftmax

    core = ScatterSoftmax(epsilon=0.03, epsilon_mode="add", exp_dropout=0.2,
                          softcap=1.7)
    index = torch.tensor([0, 0, 1, 1, 1, 3, 3, 3], device=device)
    x = torch.randn(3, 8, dtype=dtype, device=device).T
    weight = torch.rand(8, dtype=dtype, device=device)
    mask = (torch.rand_like(x) > 0.2).to(dtype)
    mask[:2] = 0
    following_mask = (torch.rand_like(x) > 0.3).to(dtype) / 0.7
    probe = torch.randn_like(x)
    directions = (torch.randn_like(x), torch.randn_like(weight))

    def output(logit, envelope):
        return core(logit, index, 5, weights=envelope, dropout_mask=mask) * following_mask

    def bundle(logit, envelope, dx, dw):
        def loss(v, w):
            return (output(v, w) * probe).sum().sin()

        gradient = torch.func.grad(loss, argnums=(0, 1))
        return (
            output(logit, envelope),
            *gradient(logit, envelope),
            *torch.func.jvp(gradient, (logit, envelope), (dx, dw))[1],
        )

    expected = bundle(x, weight, *directions)
    compiled = torch.compile(bundle, fullgraph=True, dynamic=False)
    compiled(x, weight, *directions)  # Warm up the actual Inductor executable.
    actual = compiled(x, weight, *directions)
    for i, (left, right) in enumerate(zip(expected, actual)):
        assert left.norm() > 1e-5
        _compare(left, right, "fullgraph transposed scalar output/gradient/HVP",
                 second=i >= 3, representation_axes=())
