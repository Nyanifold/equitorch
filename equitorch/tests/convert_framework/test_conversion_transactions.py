"""Exact state transactions, failed reports and actual GGNN conversion maps.

Parameters/buffers are invariant coordinate arrays. Conversion permutations,
rescalings and basis maps are fixed, with source-coordinate derivative pullback.
Atomicity checks compare every registered tensor exactly, including nonpersistent
buffers; finite-map checks retain source parameter dimensions and trainability.
"""

import copy

import pytest
import torch
from torch import nn

from equitorch.convert import ConversionError
from equitorch.convert.base.session import ConversionSession
from equitorch.convert.models.ggnn import convert_weights
from equitorch.nn.models.ggnn import EquFlash
from equitorch.tests.utils.ggnn_model_helpers import _cfg
from equitorch.tests.utils.ggnn import build_reference_equflash
from equitorch.tests.utils.allegro import default_dtype
from equitorch.tests.utils import symmetry

from equitorch.tests.utils.conversion_transactions_helpers import (
    _snapshot as _snapshot,
    _unchanged as _unchanged,
)

dtype, device = symmetry.dtype, symmetry.device


def _pair(dtype, device, *, projected=False):
    cfg = _cfg(num_layers=2, lmax=2, channel=2)
    cfg.update(weight_nn_hidden_neurons=[3], use_bias_in_linear=True, feed_forward=True)
    if projected:
        cfg["symmetric_contraction"] = True
    with default_dtype(dtype):
        reference = build_reference_equflash(copy.deepcopy(cfg)).to(device)
        target = EquFlash(cfg).to(device)
    return reference, target


@pytest.mark.convert
@pytest.mark.parametrize("kind", ["frozen_scale", "linear", "tp_head", "projected"])
@pytest.mark.parametrize("invalid", [float("nan"), float("inf")])
def test_actual_v1_nonfinite_state_rejects_before_all_writes(
    kind, invalid, dtype, device
):
    source, target = _pair(dtype, device, projected=kind == "projected")
    parameters = dict(source.named_parameters())
    if kind == "frozen_scale":
        key = "atomic_reduce.rescale_atomic_energy.scale"
        assert not parameters[key].requires_grad
    elif kind == "linear":
        key = "atomic_reduce.linear_out2.weight"
    elif kind == "projected":
        key = "interaction_blocks.0.act.sym_contraction.weight"
    else:
        keys = [
            name
            for name in parameters
            if name.startswith("interaction_blocks.0.conv.weight_nn.layer")
        ]
        key = max(keys, key=lambda name: int(name.split(".layer")[-1].split(".")[0]))
    with torch.no_grad():
        parameters[key].flatten()[0] = invalid
    before = _snapshot(target)
    with pytest.raises(ConversionError, match="Nonfinite converted state") as error:
        convert_weights(source, target)
    report = error.value.report
    assert report.failures and not report.complete
    assert report.to_dict()["failures"] == report.failures
    assert not report.missing_source and not report.missing_target
    _unchanged(target, before)


@pytest.mark.convert
def test_actual_v1_finite_double_overflow_is_atomic(device):
    source, target = _pair(torch.float64, device)
    target.float()
    assert source.atomic_reduce.linear_out2.weight.dtype == torch.float64
    with torch.no_grad():
        source.atomic_reduce.linear_out2.weight.fill_(1e100)
    before = _snapshot(target)
    with pytest.raises(ConversionError, match="after dtype cast") as error:
        convert_weights(source, target)
    assert error.value.report.failures and not error.value.report.complete
    _unchanged(target, before)


@pytest.mark.convert
@pytest.mark.parametrize("projected", [False, True])
def test_actual_v1_success_maps_all_live_source_parameters(projected, dtype, device):
    source, target = _pair(dtype, device, projected=projected)
    report = convert_weights(source, target)
    assert report.complete and not report.failures
    live = dict(source.named_parameters(remove_duplicate=False))
    live.update(dict(source.named_buffers(remove_duplicate=False)))
    mapped = report.mapped_parameters(live, target=target)
    actual = dict(target.named_parameters(remove_duplicate=False))
    assert mapped.keys() == actual.keys()
    for name, value in mapped.items():
        assert torch.equal(value, actual[name]), name
    assert any("path scales" in item.operation for item in report.transforms)
    if projected:
        assert any(
            len(item.sources) == 2 and "projection" in item.sources[1]
            for item in report.transforms
        )


@pytest.mark.convert
@pytest.mark.parametrize(
    "problem", ["non_tensor", "shape", "raises", "nonfinite", "overflow"]
)
@pytest.mark.parametrize("constant", [False, True])
def test_failed_shared_maps_keep_complete_coverage_but_fail_report(problem, constant):
    source, target = nn.Linear(2, 2).double(), nn.Linear(2, 2).float()
    source.register_buffer(
        "fixed", torch.ones(2, dtype=torch.float64), persistent=False
    )
    target.register_buffer("fixed", torch.zeros(2), persistent=False)
    session = ConversionSession(source, target)
    session.common()

    def apply(value):
        if problem == "non_tensor":
            return None
        if problem == "shape":
            return value[:1]
        if problem == "raises":
            raise RuntimeError("explicit invalid tensor map")
        return torch.full_like(value, float("nan") if problem == "nonfinite" else 1e100)

    if constant:
        session.constant_buffer(source, "fixed", target, "fixed", transform=apply)
    else:
        session.replace_identity(
            "bias", "bias", operation="declared test transform", transform=apply
        )
    before = _snapshot(target)
    with pytest.raises(ConversionError) as error:
        session.finish(source_constant=lambda _: None, target_constant=lambda _: None)
    report = error.value.report
    assert report.failures and not report.complete
    assert not report.missing_source and not report.missing_target
    first_failure = tuple(report.failures)
    # A failed transaction remains failed even when coverage alone is complete.
    with pytest.raises(ConversionError):
        report.require_complete()
    assert tuple(report.failures) == first_failure
    _unchanged(target, before)


@pytest.mark.convert
def test_actual_v1_configuration_failure_reports_without_writes():
    source, target = _pair(torch.float32, "cpu")
    target.interaction_blocks = target.interaction_blocks[:1]
    before = _snapshot(target)
    with pytest.raises(ConversionError, match="interaction counts differ") as error:
        convert_weights(source, target)
    assert error.value.report.unsupported and error.value.report.failures
    assert not error.value.report.complete
    _unchanged(target, before)


@pytest.mark.convert
@pytest.mark.parametrize("frozen", [False, True])
def test_conflicting_shared_target_maps_reject_before_write(frozen, dtype, device):
    source, target = nn.Module(), nn.Module()
    for module, value in ((source, 1.0), (target, 7.0)):
        module.a = nn.Parameter(
            torch.full((2, 2), value, dtype=dtype, device=device),
            requires_grad=not frozen,
        )
        module.b = module.a
    session = ConversionSession(source, target)
    session.add("a", "a")
    session.add(
        "a", "b", operation="opposite coordinate", transform=lambda value: -value
    )
    assert not session.report.parameter_issues()
    before = _snapshot(target)
    with pytest.raises(
        ConversionError, match="Conflicting target parameter alias values"
    ) as error:
        session.finish(source_constant=lambda _: None, target_constant=lambda _: None)
    assert error.value.report.failures and not error.value.report.complete
    _unchanged(target, before)


@pytest.mark.convert
def test_alias_resolution_checks_live_source_values():
    source, target = nn.Module(), nn.Module()
    for module in (source, target):
        module.a = nn.Parameter(torch.zeros(2))
        module.b = module.a
    session = ConversionSession(source, target)
    session.add("a", "a")
    session.add(
        "a", "b", operation="opposite coordinate", transform=lambda value: -value
    )
    report = session.finish(
        source_constant=lambda _: None, target_constant=lambda _: None
    )
    live = dict(source.named_parameters(remove_duplicate=False))
    mapped = report.mapped_parameters(live)
    assert mapped["a"] is mapped["b"]
    with torch.no_grad():
        source.a.fill_(1)
    with pytest.raises(
        ConversionError, match="Conflicting target parameter alias values"
    ):
        report.mapped_parameters(live)
    assert report.failures and not report.complete


@pytest.mark.convert
@pytest.mark.parametrize("split", [False, True])
def test_split_and_merge_maps_preserve_source_coordinates(split, dtype, device):
    source, target = nn.Module(), nn.Module()
    if split:
        source.weight = nn.Parameter(
            torch.arange(1, 7, dtype=dtype, device=device) / 10
        )
        target.a = nn.Parameter(torch.empty(2, 2, dtype=dtype, device=device))
        target.b = nn.Parameter(torch.empty(2, dtype=dtype, device=device))
    else:
        source.a = nn.Parameter(
            torch.arange(1, 5, dtype=dtype, device=device).reshape(2, 2) / 10
        )
        source.b = nn.Parameter(torch.arange(5, 7, dtype=dtype, device=device) / 10)
        target.weight = nn.Parameter(torch.empty(6, dtype=dtype, device=device))
    session = ConversionSession(source, target)
    if split:
        session.add(
            "weight",
            "a",
            operation="independent coordinate partition",
            transform=lambda value: value[:4].reshape(2, 2),
        )
        session.add(
            "weight",
            "b",
            operation="independent coordinate partition",
            transform=lambda value: value[4:],
        )
    else:
        session.add(
            ("a", "b"),
            "weight",
            operation="independent coordinate concatenation",
            transform=lambda a, b: torch.cat((a.flatten(), b)),
        )
    report = session.finish(
        source_constant=lambda _: None, target_constant=lambda _: None
    )
    assert report.complete and not report.parameter_issues()
    live = dict(source.named_parameters())
    mapped = report.mapped_parameters(live)
    for name, value in target.named_parameters():
        assert torch.equal(value, mapped[name])
    variables = tuple(live.values())
    gradient = torch.autograd.grad(
        sum(value.square().sum() for value in mapped.values()),
        variables,
        create_graph=True,
    )
    for value, actual in zip(variables, gradient):
        assert torch.linalg.vector_norm(actual - 2 * value) == 0
    for _ in range(3):
        tangents = tuple(torch.randn_like(value) for value in variables)
        second = torch.autograd.grad(
            sum((g * t).sum() for g, t in zip(gradient, tangents)),
            variables,
            retain_graph=True,
        )
        for tangent, actual in zip(tangents, second):
            assert torch.linalg.vector_norm(actual - 2 * tangent) == 0
