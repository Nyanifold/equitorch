"""Verification coverage and real/complex source-coordinate derivative contracts.

Cartesian features/gradients transform on the declared component axes; scalar
objectives and parameter coordinates are invariant. Complex comparisons use
the Hermitian L2 norm, including imaginary components; integer labels are exact.
HVPs use the real inner product on complex coordinates. Partial callbacks must
never prove unperformed source-parameter or mixed derivative checks.
"""

import copy
import json
from dataclasses import replace

import pytest
import torch
from torch import nn

from equitorch.convert import VerificationError, ConversionError
from equitorch.convert.base.session import ConversionSession
from equitorch.convert.base.verification import (
    compare_tensor,
    compare_outputs,
    verify_pair,
    parameter_gradient_check,
)
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


class Energy(nn.Module):
    def __init__(self, dtype=torch.float64, device="cpu"):
        super().__init__()
        self.weight = nn.Parameter(
            torch.tensor([0.3, -0.2, 0.7], dtype=dtype, device=device)
        )
        self.bias = nn.Parameter(torch.tensor(0.2, dtype=dtype, device=device))

    def forward(self, x):
        return {"energy": ((x * self.weight).sum(-1) + self.bias).square()}


def _setup(dtype=torch.float64, device="cpu"):
    source = Energy(dtype, device)
    target = copy.deepcopy(source)
    session = ConversionSession(source, target)
    session.common()
    conversion = session.finish(
        source_constant=lambda _: None, target_constant=lambda _: None
    )
    x = torch.randn(4, 3, dtype=dtype, device=device)
    check = parameter_gradient_check(
        conversion,
        source,
        target,
        reference_objective=lambda m, v: m(v)["energy"].sum(),
        target_objective=lambda m, v: m(v)["energy"].sum(),
        variable=x,
        parameter_hvp_projections=2,
    )
    return source, target, x, check


def _verify(source, target, x, check, **kwargs):
    return verify_pair(
        source,
        target,
        reference_call=source,
        target_call=target,
        variable=x,
        outputs={"energy": ()},
        loss_key="energy",
        parameter_check=check,
        **kwargs,
    )


@pytest.mark.convert
@pytest.mark.parametrize(
    "problem",
    [
        "partial_gradient",
        "partial_mixed",
        "partial_hvp",
        "unknown",
        "shape",
        "nan",
        "failed",
        "type",
        "empty",
        "false_empty_space",
    ],
)
def test_partial_or_invalid_parameter_metrics_cannot_verify(problem):
    source, target, x, check = _setup()
    metrics = check()
    if problem == "partial_gradient":
        metrics.pop("parameter_gradient/bias")
    elif problem == "partial_mixed":
        metrics.pop("input_parameter_mixed/bias")
    elif problem == "partial_hvp":
        metrics.pop("parameter_hvp/0/bias")
    elif problem == "unknown":
        metrics["parameter_gradient/unknown"] = metrics.pop("parameter_gradient/bias")
    elif problem == "shape":
        metrics["parameter_gradient/weight"] = replace(
            metrics["parameter_gradient/weight"], shape=(1, 3)
        )
    elif problem in ("nan", "failed"):
        metrics["parameter_gradient/weight"] = replace(
            metrics["parameter_gradient/weight"],
            worst_l2=float("nan") if problem == "nan" else 1e20,
        )
    elif problem == "type":
        metrics["parameter_gradient/weight"] = True
    elif problem == "empty":
        metrics = {}
    else:
        zero = compare_tensor(torch.zeros(1), torch.zeros(1), atol=0, rtol=0)
        metrics = {"parameter_gradient/no_trainable_parameters": zero}
    with pytest.raises(VerificationError):
        _verify(source, target, x, lambda: metrics)


@pytest.mark.convert
def test_gradient_only_callback_reports_missing_mixed_scope():
    source, target, x, check = _setup()
    metrics = {
        key: value
        for key, value in check().items()
        if key.startswith("parameter_gradient/")
    }
    report = _verify(source, target, x, lambda: metrics)
    assert report.passed and not report.fully_verified
    assert "parameter_gradients" in report.scope
    assert "input_parameter_mixed" not in report.scope
    assert "input_parameter_mixed" in report.not_checked


@pytest.mark.convert
def test_complete_parameter_callback_preserves_all_scope_under_no_grad(dtype, device):
    source, target, x, check = _setup(dtype, device)
    with torch.no_grad():
        assert check()
        report = _verify(source, target, x, check)
        assert not torch.is_grad_enabled()
    assert report.fully_verified and "parameter_hvp" in report.scope
    assert "reference_objective/energy" in report.comparisons
    assert "target_objective/energy" in report.comparisons


@pytest.mark.convert
@pytest.mark.parametrize(
    "problem", ["missing", "shape", "dtype", "nan", "shifted", "nonmapping"]
)
def test_rebuilt_energy_cannot_differ_from_forward(problem):
    source, target, x, check = _setup()

    def core(value):
        energy = target(value)["energy"]
        if problem == "missing":
            return {}
        if problem == "nonmapping":
            return energy
        if problem == "shape":
            energy = energy.unsqueeze(-1)
        if problem == "dtype":
            energy = energy.float()
        if problem == "nan":
            energy = energy * float("nan")
        if problem == "shifted":
            energy = energy + 1
        return {"energy": energy}

    with pytest.raises(VerificationError):
        _verify(source, target, x, check, target_energy=core)


@pytest.mark.convert
@pytest.mark.parametrize("invalid", [-1.0, float("nan"), float("inf"), True])
@pytest.mark.parametrize("argument", ["atol", "rtol"])
def test_invalid_comparison_budget_is_rejected(invalid, argument):
    options = dict(atol=0.0, rtol=0.0)
    options[argument] = invalid
    with pytest.raises(ValueError, match="tolerances"):
        compare_tensor(torch.ones(3), torch.ones(3), **options)


@pytest.mark.convert
@pytest.mark.parametrize("axes", [(True,), (0.5,), (1, -1), (2,)])
def test_invalid_representation_axes_are_rejected(axes):
    with pytest.raises(ValueError, match="representation axes"):
        compare_tensor(
            torch.ones(2, 3), torch.ones(2, 3), representation_axes=axes, atol=0, rtol=0
        )


@pytest.mark.convert
def test_integer_labels_cannot_lose_precision_in_diagnostics(device):
    a = torch.tensor([2**60], dtype=torch.long, device=device)
    with pytest.raises(VerificationError, match="exactly"):
        compare_tensor(a, a + 1, atol=1e20, rtol=1.0)
    assert compare_tensor(a, a.clone(), atol=0, rtol=0).worst_l2 == 0


@pytest.mark.convert
def test_complex_l2_keeps_imaginary_components(dtype, device):
    complex_dtype = torch.complex128 if dtype == torch.float64 else torch.complex64
    a = torch.ones(2, 3, dtype=complex_dtype, device=device)
    b = a + 1j * 0.2
    with pytest.raises(VerificationError, match="L2 mismatch"):
        compare_tensor(a, b, representation_axes=(-1,), atol=1e-4, rtol=0)
    metric = compare_tensor(a, b, representation_axes=(-1,), atol=1.0, rtol=0)
    assert abs(metric.worst_l2 - (0.12**0.5)) < 1e-6


@pytest.mark.convert
@pytest.mark.parametrize("returned", [None, [], torch.ones(2)])
def test_outputs_must_be_mappings(returned):
    with pytest.raises(VerificationError, match="mappings"):
        compare_outputs(
            {"energy": torch.ones(2)}, returned, {"energy": ()}, atol=0, rtol=0
        )


class ComplexScalar(nn.Module):
    def __init__(self, real_coordinates, dtype, device):
        super().__init__()
        self.real_coordinates = real_coordinates
        values = torch.tensor(
            [0.3 + 0.2j, -0.2 + 0.4j],
            dtype=torch.complex128 if dtype == torch.float64 else torch.complex64,
            device=device,
        )
        self.weight = nn.Parameter(
            torch.view_as_real(values).clone() if real_coordinates else values
        )

    def forward(self, x):
        weights = (
            torch.view_as_complex(self.weight) if self.real_coordinates else self.weight
        )
        return {"feature": x.square() * weights}


@pytest.mark.convert
def test_complex_real_parameter_coordinates_and_hvps(dtype, device, record_property):
    source, target = (
        ComplexScalar(False, dtype, device),
        ComplexScalar(True, dtype, device),
    )
    session = ConversionSession(source, target)
    session.add(
        "weight",
        "weight",
        operation="complex coordinates to real/imag pairs",
        transform=torch.view_as_real,
    )
    conversion = session.finish(
        source_constant=lambda _: None, target_constant=lambda _: None
    )
    x = torch.tensor(
        [0.2 + 0.3j, -0.4 + 0.1j], dtype=source.weight.dtype, device=device
    )

    def objective(model, value):
        result = model(value)["feature"]
        return (
            result.real + 0.3 * result.imag
        ).sum() + 0.2 * result.abs().square().sum()

    check = parameter_gradient_check(
        conversion,
        source,
        target,
        reference_objective=objective,
        target_objective=objective,
        variable=x,
        parameter_hvp_projections=3,
    )
    report = verify_pair(
        source,
        target,
        reference_call=source,
        target_call=target,
        variable=x,
        outputs={"feature": (-1,)},
        loss_key="feature",
        energy_is_scalar=False,
        parameter_check=check,
    )
    assert report.fully_verified and "parameter_hvp" in report.scope
    record_property(
        "complex_verification",
        json.dumps(
            {
                "dtype": str(dtype),
                "device": device,
                "scope": sorted(report.scope),
                "metrics": {
                    name: {
                        "worst_l2": metric.worst_l2,
                        "reference_norm": metric.reference_norm,
                    }
                    for name, metric in report.comparisons.items()
                },
            }
        ),
    )
    assert any(
        metric.reference_norm > 1e-5
        for name, metric in report.comparisons.items()
        if name.startswith("parameter_hvp/")
    )


@pytest.mark.convert
def test_complex_parameter_degrees_of_freedom_cannot_be_dropped():
    source, target = nn.Module(), nn.Module()
    source.weight = nn.Parameter(torch.ones(2, dtype=torch.complex128))
    target.weight = nn.Parameter(torch.ones(2, dtype=torch.float64))
    session = ConversionSession(source, target)
    session.add(
        "weight",
        "weight",
        operation="discard imaginary coordinates",
        transform=lambda value: value.real,
    )
    with pytest.raises(ConversionError, match="dimensions differ"):
        session.finish(source_constant=lambda _: None, target_constant=lambda _: None)


@pytest.mark.convert
def test_large_finite_vectors_cannot_pass_through_infinite_diagnostics():
    value = torch.full((2, 3), 1e200, dtype=torch.float64)
    assert (
        compare_tensor(
            value, value.clone(), representation_axes=(-1,), atol=0, rtol=0
        ).worst_l2
        == 0
    )
    with pytest.raises(VerificationError, match="L2 mismatch"):
        compare_tensor(value, -value, representation_axes=(-1,), atol=1e-10, rtol=1e-8)
    extreme = torch.full((2, 3), 1e308, dtype=torch.float64)
    with pytest.raises(VerificationError, match="nonfinite L2 diagnostic"):
        compare_tensor(
            extreme, -extreme, representation_axes=(-1,), atol=1e-10, rtol=1e-8
        )


@pytest.mark.convert
@pytest.mark.parametrize("problem", ["vector", "nan", "detached"])
def test_parameter_objective_requires_finite_scalar_graph(problem):
    source, target, x, _ = _setup()
    session = ConversionSession(source, target)
    session.common()
    conversion = session.finish(
        source_constant=lambda _: None, target_constant=lambda _: None
    )

    def objective(model, value):
        result = model(value)["energy"]
        if problem == "vector":
            return result
        if problem == "nan":
            return result.sum() * float("nan")
        return result.sum().detach()

    check = parameter_gradient_check(
        conversion,
        source,
        target,
        reference_objective=objective,
        target_objective=objective,
        variable=x,
    )
    with pytest.raises(VerificationError, match="objective"):
        check()
