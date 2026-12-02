"""Actual EV3 conditional quadratic scalar network and shared NN extraction.

Values, conditions and parameters are invariant scalar coordinates. Sample
permutations transport values, input gradients and both Hessian indices;
conditions broadcast only over the explicit sample axis. Grid samples are not
SO(3) irreps: fixed grid dropout does not prove rotation equivariance. Training
comparisons replay the actual source RNG stream, including its final state.
Parameter comparisons retain source coordinates and their full Frobenius norm.
"""

import copy

import pytest
import torch
from torch import nn

from equitorch.convert import ConversionError, convert_scalar_network
from equitorch.convert.models.equiformer_v3 import convert_ffn, convert_weights
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.nn import ScalarGatedProduct
from equitorch.tests.utils.metrics import (
    _compare,
    _METRICS,
    _record_metrics,  # noqa: F401
)
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils.ev3_model_stochastic_helpers import _cfg, _pair as _model_pair
from equitorch.tests.utils.stochastic_contracts_helpers import _pair as _block_pair
from equitorch.tests.utils import symmetry, equiformer_v3 as utils

dtype, device = symmetry.dtype, symmetry.device


def _pair(dtype, device, *, probability=0.35, training=True):
    with utils.default_dtype(dtype):
        source = utils.REF["transformer_block"].GatedSwiGLUGridMLP(3, 4, probability)
        target = ScalarGatedProduct(3, 4, dropout=probability)
    source, target = [m.to(device).train(training) for m in (source, target)]
    source.gating_linear.bias.requires_grad_(False)
    target.gating_linear.bias.requires_grad_(False)
    report = convert_scalar_network(source, target)
    assert report.complete
    return source, target, report


def _seeded(module, values, conditions):
    devices = [torch.cuda.current_device()] if values.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(7812)
        result = module(values, conditions)
        state = torch.cuda.get_rng_state() if values.is_cuda else torch.get_rng_state()
        return result, state.clone()


def _loss(value):
    return (0.2 * value.square()).sin().sum() + 0.1 * value.square().sum()


@pytest.mark.parity
@pytest.mark.parametrize("probability", [0.0, 0.35])
@pytest.mark.parametrize("training", [False, True])
def test_actual_gated_product_training_rng_joint_derivatives_and_parameters(
    probability, training, dtype, device
):
    source, target, report = _pair(
        dtype, device, probability=probability, training=training
    )
    # One flat variable retains every independent value/condition coordinate.
    value = torch.randn(
        2 * 5 * 4 + 2 * 3, dtype=dtype, device=device, requires_grad=True
    )

    def call(module, x):
        return _seeded(module, x[:40].reshape(2, 5, 4), x[40:].reshape(2, 1, 3))

    (a, ra), (b, rb) = [call(m, value) for m in (source, target)]
    assert torch.equal(ra, rb)
    _compare(a, b, "actual scalar gated product forward", representation_axes=())
    ga, gb = [
        torch.autograd.grad(_loss(y), value, create_graph=True)[0] for y in (a, b)
    ]
    _compare(ga, gb, "gated product joint input gradient", representation_axes=())
    assert ga[:40].norm() > 0 and ga[40:].norm() > 0
    for _ in range(3):
        direction = torch.randn_like(value)
        ha, hb = [
            torch.autograd.grad((g * direction).sum(), value, retain_graph=True)[0]
            for g in (ga, gb)
        ]
        _compare(
            ha, hb, "gated product joint three-HVP", second=True, representation_axes=()
        )
    metrics = parameter_gradient_check(
        report,
        source,
        target,
        variable=value,
        reference_objective=lambda m, x: _loss(call(m, x)[0]),
        target_objective=lambda m, x: _loss(call(m, x)[0]),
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
    target.eval()
    values, conditions = value[:40].reshape(2, 5, 4), value[40:].reshape(2, 1, 3)
    order = torch.tensor([3, 1, 4, 0, 2], device=device)
    _compare(
        target(values[:, order], conditions),
        target(values, conditions)[:, order],
        "gated product sample permutation",
        representation_axes=(),
    )


@pytest.mark.parity
@pytest.mark.parametrize("scope", ["standalone", "ffn", "model"])
@pytest.mark.parametrize("problem", ["gate", "dropout", "extra", "execution"])
def test_gated_product_math_and_stochastic_rejection_is_atomic(scope, problem):
    if scope == "standalone":
        source, target, _ = _pair(torch.float64, "cpu")
        original, branch, convert = source, target, convert_scalar_network
    elif scope == "ffn":
        source, target, _ = _block_pair(
            torch.float64, "cpu", activation="sep-merge_gates2_swiglu", grid=True
        )
        source, target = source.ffn, target.ffn
        original, branch, convert = source.grid_mlp, target.grid_mlp, convert_ffn
    else:
        source, target, _ = _model_pair(_cfg(True), torch.float64, "cpu", True)
        original, branch = source.blocks[0].ffn.grid_mlp, target.blocks[0].ffn.grid_mlp
        convert = convert_weights
    assert type(branch) is ScalarGatedProduct
    if problem == "gate":
        branch.gate_act = nn.SiLU()
    elif problem == "dropout":
        branch.grid_drop = nn.Dropout(0.6)
    elif problem == "extra":
        branch.extra = nn.Identity()
    else:
        replacement = copy.deepcopy(original)
        if scope == "standalone":
            target = replacement
        elif scope == "ffn":
            target.grid_mlp = replacement
        else:
            target.blocks[0].ffn.grid_mlp = replacement
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ConversionError):
        convert(source, target)
    assert all(
        torch.equal(value, target.state_dict()[name]) for name, value in before.items()
    )


@pytest.mark.parity
def test_gated_product_strict_width_probability_and_condition_axes():
    for width in (True, 0, -1, 2.5):
        for args in ((width, 4), (3, width)):
            with pytest.raises(ValueError):
                ScalarGatedProduct(*args)
    for probability in (True, -0.1, 1.1, float("nan")):
        with pytest.raises(ValueError):
            ScalarGatedProduct(3, 4, dropout=probability)
    model = ScalarGatedProduct(3, 4)
    for values, conditions in (
        (torch.randn(4), torch.randn(1, 3)),
        (torch.randn(2, 5, 4), torch.randn(1, 1, 3)),
        (torch.randn(2, 5, 4), torch.randn(2, 3)),
        (torch.randn(2, 5, 4), torch.randn(2, 5, 3)),
        (torch.randn(2, 5, 1), torch.randn(2, 1, 3)),
    ):
        with pytest.raises(ValueError, match="axes"):
            model(values, conditions)


@pytest.mark.parity
def test_source_zero_probability_one_and_empty_scalar_domains(dtype, device):
    source, target, _ = _pair(dtype, device, probability=1)
    for shape in ((2, 5, 4), (0, 5, 4), (2, 0, 4), (2, 3, 5, 4)):
        values = torch.randn(*shape, dtype=dtype, device=device, requires_grad=True)
        conditions = torch.randn(
            *shape[:-2], 1, 3, dtype=dtype, device=device, requires_grad=True
        )
        a, b = [m(values, conditions) for m in (source, target)]
        assert a.shape == b.shape == values.shape
        assert torch.equal(a, b) and torch.equal(b, torch.zeros_like(b))
        for grad in torch.autograd.grad(b.sum(), (values, conditions)):
            assert torch.equal(grad, torch.zeros_like(grad))


@pytest.mark.parity
@pytest.mark.compile
@pytest.mark.cuda
def test_gated_product_cuda_move_reload_compile_and_materialized_hvps(dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    source, target, _ = _pair(dtype, "cpu", probability=0.35, training=False)
    source, target = source.cuda(), target.cuda()
    restored = (
        ScalarGatedProduct(3, 4, dropout=0.35).to(dtype=dtype, device="cuda").eval()
    )
    restored.gating_linear.bias.requires_grad_(False)
    restored.load_state_dict(target.state_dict())
    for model in (copy.deepcopy(target), restored):
        assert not model.training
        values = torch.randn(2, 5, 4, dtype=dtype, device="cuda", requires_grad=True)
        conditions = torch.randn(
            2, 1, 3, dtype=dtype, device="cuda", requires_grad=True
        )
        compiled = torch.compile(model, fullgraph=True)
        expected, actual = source(values, conditions), compiled(values, conditions)
        _compare(
            expected, actual, "gated product compiled output", representation_axes=()
        )
        variables = (values, conditions)
        for i, (a, b) in enumerate(
            zip(
                torch.autograd.grad(
                    _loss(expected),
                    variables
                    + tuple(p for p in source.parameters() if p.requires_grad),
                    allow_unused=True,
                ),
                torch.autograd.grad(
                    _loss(actual),
                    variables + tuple(p for p in model.parameters() if p.requires_grad),
                    allow_unused=True,
                ),
            )
        ):
            assert (a is None) == (b is None)
            if a is not None:
                _compare(
                    a,
                    b,
                    "gated product compiled gradient",
                    representation_axes=() if i < 2 else tuple(range(a.ndim)),
                )
        gradient = torch.func.grad(lambda x, c: _loss(model(x, c)), argnums=(0, 1))

        def bundle(x, c, dx, dc):
            second = torch.func.grad(
                lambda v, s: sum(
                    (g * d).sum() for g, d in zip(gradient(v, s), (dx, dc))
                ),
                argnums=(0, 1),
            )
            return (*gradient(x, c), *second(x, c))

        materialized = torch.compile(bundle, fullgraph=True)
        for _ in range(3):
            args = (
                values.detach(),
                conditions.detach(),
                torch.randn_like(values),
                torch.randn_like(conditions),
            )
            for i, (a, b) in enumerate(zip(bundle(*args), materialized(*args))):
                _compare(
                    a,
                    b,
                    "gated product compiled materialized HVP",
                    second=i >= 2,
                    representation_axes=(),
                )
