"""Actual scalar readout migration, independent of representation axes.

Features and parameter coordinates are trivial SO(3) scalars. Spatial rotations
and translations act identically; sample permutations act on inputs, outputs,
input gradients and HVPs. Stochastic comparisons pair RNG states; deterministic
permutation checks use evaluation mode. Parameter derivatives use full Frobenius
norms and retain source coordinates, including mixed and three HVP directions.
"""

import copy

import pytest
import torch

from equitorch.nn import ScalarFeedForward
from equitorch.convert import ConversionError, convert_scalar_network
from equitorch.convert.models.equiformer_v3 import convert_weights
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.tests.utils.metrics import _compare, _record_metrics, _METRICS  # noqa: F401
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils.ev3_model_stochastic_helpers import _cfg, _pair
from equitorch.tests.utils import symmetry, equiformer_v3 as utils

dtype, device = symmetry.dtype, symmetry.device


def _head_pair(dtype, device, *, dropout=0.0, tanh=False):
    with utils.default_dtype(dtype):
        source = utils.load_output_block().ScalarFeedForwardNetwork(4, 6, 2, dropout)
        target = ScalarFeedForward(4, 6, 2, dropout=dropout)
    if tanh:
        source.act, target.act = torch.nn.Tanh(), torch.nn.Tanh()
    source, target = source.to(device), target.to(device)
    report = convert_scalar_network(source, target)
    assert report.complete
    return source, target, report


def _seeded(module, value):
    devices = [torch.cuda.current_device()] if value.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(2503)
        output = module(value)
        state = torch.cuda.get_rng_state() if value.is_cuda else torch.get_rng_state()
        return output, state.clone()


def _loss(value):
    return (0.2 * value.square()).sin().sum() + 0.1 * value.square().sum()


@pytest.mark.contract
@pytest.mark.parametrize("dropout,tanh", [(0.0, False), (0.35, False), (0.0, True)])
def test_actual_scalar_readout_source_derivatives_and_rng(dropout, tanh, dtype, device):
    source, target, report = _head_pair(dtype, device, dropout=dropout, tanh=tanh)
    x = torch.randn(2, 3, 4, dtype=dtype, device=device, requires_grad=True)
    (a, state_a), (b, state_b) = [_seeded(module, x) for module in (source, target)]
    assert torch.equal(state_a, state_b)
    _compare(a, b, "scalar readout forward", representation_axes=())
    ga, gb = [torch.autograd.grad(_loss(y), x, create_graph=True)[0] for y in (a, b)]
    _compare(ga, gb, "scalar readout gradient", representation_axes=())
    for _ in range(3):
        direction = torch.randn_like(x)
        ha, hb = [
            torch.autograd.grad((g * direction).sum(), x, retain_graph=True)[0]
            for g in (ga, gb)
        ]
        _compare(ha, hb, "scalar readout HVP", second=True, representation_axes=())
    metrics = parameter_gradient_check(
        report,
        source,
        target,
        variable=x,
        reference_objective=lambda m, v: _loss(_seeded(m, v)[0]),
        target_objective=lambda m, v: _loss(_seeded(m, v)[0]),
        parameter_hvp_projections=3,
    )()
    _METRICS.extend(
        dict(name=name, dtype=str(dtype), worst_l2=m.worst_l2, reference_norm=m.reference_norm)
        for name, m in metrics.items()
    )
    target.eval()
    permutation = torch.tensor([2, 0, 1], device=device)
    _compare(
        target(x[:, permutation]), target(x)[:, permutation],
        "scalar readout permutation", representation_axes=(),
    )


@pytest.mark.contract
@pytest.mark.parametrize("whole_model", [False, True])
@pytest.mark.parametrize("problem", ["activation", "dropout", "extra_operation", "execution"])
def test_scalar_readout_formula_mismatch_rejects_atomically(whole_model, problem):
    if whole_model:
        source, target, _ = _pair(_cfg(), torch.float64, "cpu", False)
        head, convert = target.energy_block, convert_weights
    else:
        source, target, _ = _head_pair(torch.float64, "cpu")
        head, convert = target, convert_scalar_network
    if problem == "activation":
        head.act = torch.nn.Tanh()
    elif problem == "dropout":
        head.dropout = torch.nn.Dropout(0.4)
    elif problem == "extra_operation":
        head.extra = torch.nn.Sigmoid()
    else:
        replacement = copy.deepcopy(source.energy_block if whole_model else source)
        replacement.act = torch.nn.Tanh()
        if whole_model:
            target.energy_block = replacement
        else:
            target = replacement
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ConversionError) as caught:
        convert(source, target)
    assert caught.value.report.unsupported and not caught.value.report.complete
    assert all(torch.equal(value, target.state_dict()[name]) for name, value in before.items())


@pytest.mark.contract
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.parametrize("dropout", [0.0, 0.35])
def test_scalar_readout_cuda_fullgraph_reload_and_backward(dropout, dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    source, target, _ = _head_pair(dtype, "cuda", dropout=dropout)
    target.eval()
    source.eval()
    restored = ScalarFeedForward(4, 6, 2, dropout=dropout).to(dtype=dtype, device="cuda").eval()
    restored.load_state_dict(target.state_dict())
    compiled = torch.compile(restored, fullgraph=True)
    x = torch.randn(2, 3, 4, dtype=dtype, device="cuda", requires_grad=True)
    expected = source(x)
    actual = compiled(x)
    _compare(expected, actual, "compiled scalar readout forward", representation_axes=())
    eager = target(x)
    grad_a = torch.autograd.grad(_loss(eager), (x,) + tuple(target.parameters()))
    grad_b = torch.autograd.grad(_loss(actual), (x,) + tuple(restored.parameters()))
    for index, (a, b) in enumerate(zip(grad_a, grad_b)):
        _compare(
            a, b, "compiled scalar readout gradient",
            representation_axes=() if index == 0 else tuple(range(a.ndim)),
        )

    def derivatives(module, parameters, values, parameter_direction, input_direction):
        def objective(weights, inputs):
            return _loss(torch.func.functional_call(module, weights, (inputs,)))

        gradient = torch.func.grad(objective, argnums=(0, 1))
        return torch.func.jvp(
            gradient, (parameters, values), (parameter_direction, input_direction)
        )[1]

    def native_derivatives(parameters, values, parameter_direction, input_direction):
        return derivatives(restored, parameters, values, parameter_direction, input_direction)

    materialized = torch.compile(native_derivatives, fullgraph=True)
    reference_parameters = dict(source.named_parameters())
    native_parameters = dict(restored.named_parameters())
    for parameter_hvp in (False, True):
        for _ in range(3):
            direction = {
                key: torch.randn_like(value) if parameter_hvp else torch.zeros_like(value)
                for key, value in reference_parameters.items()
            }
            input_direction = torch.zeros_like(x) if parameter_hvp else torch.randn_like(x)
            expected_hvp = derivatives(source, reference_parameters, x, direction, input_direction)
            actual_hvp = materialized(native_parameters, x, direction, input_direction)
            _compare(
                expected_hvp[1], actual_hvp[1], "compiled scalar readout input/mixed HVP",
                second=True, representation_axes=(),
            )
            for name, value in expected_hvp[0].items():
                _compare(
                    value, actual_hvp[0][name], "compiled scalar readout parameter/mixed HVP",
                    second=True, representation_axes=tuple(range(value.ndim)),
                )
