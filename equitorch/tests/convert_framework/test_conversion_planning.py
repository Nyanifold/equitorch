"""Planning failure reports across actual framework modules.

Parameters/buffers are invariant coordinate arrays; no tensor forward is
substituted for any source model. Failure tests compare every registered state
exactly, including nonpersistent buffers. Architecture mismatch and numerical
execution failure remain distinct; planning never commits state.
"""

from contextlib import nullcontext
import copy
import importlib

import pytest
import torch
from torch import nn

from equitorch.convert import ConversionError
from equitorch.convert.base.session import ConversionSession
from equitorch.tests.utils.conversion_transactions_helpers import _snapshot, _unchanged
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.convert
def test_composed_maps_preserve_source_coordinates_and_three_hvps(
    dtype, device, record_property
):
    from equitorch.convert.base.verification import parameter_gradient_check

    source = nn.Linear(3, 2, bias=False, dtype=dtype, device=device)
    target = nn.Linear(3, 2, bias=False, dtype=dtype, device=device)
    session = ConversionSession(source, target)
    with session.planning():
        session.common()
        session.compose(
            "weight",
            operation="reverse scalar input columns",
            transform=lambda value: value.flip(-1),
        )
        session.compose(
            "weight", operation="output factor two", transform=lambda value: 2 * value
        )
    report = session.finish(
        source_constant=lambda _: None, target_constant=lambda _: None
    )
    assert report.complete and len(report.transforms) == 1
    assert report.transforms[0].sources == ("weight",)
    assert torch.equal(target.weight, 2 * source.weight.flip(-1))
    inputs = torch.randn(4, 3, dtype=dtype, device=device)
    checked = parameter_gradient_check(
        report,
        source,
        target,
        variable=inputs,
        parameter_hvp_projections=3,
        reference_objective=lambda module, value: (
            (2 * module(value.flip(-1))).square().sum()
        ),
        target_objective=lambda module, value: module(value).square().sum(),
    )()
    assert checked
    record_property(
        "composed_parameter_max_l2", max(value.worst_l2 for value in checked.values())
    )


@pytest.mark.convert
@pytest.mark.parametrize("invalid", ["missing", "noncallable"])
def test_invalid_composition_preserves_planned_maps_and_state(invalid):
    source, target = nn.Linear(3, 2), nn.Linear(3, 2)
    session = ConversionSession(source, target)
    session.common()
    before = _snapshot(target)
    maps = tuple(session.report.transforms)
    with pytest.raises(ConversionError, match="Composition requires"):
        with session.planning():
            session.compose(
                "missing" if invalid == "missing" else "weight",
                operation="invalid composition",
                transform=(lambda value: value) if invalid == "missing" else None,
            )
    assert tuple(session.report.transforms) == maps
    _unchanged(target, before)


@pytest.mark.convert
def test_composed_shape_failure_is_atomic():
    source, target = nn.Linear(3, 2), nn.Linear(3, 2)
    session = ConversionSession(source, target)
    session.common()
    before = _snapshot(target)
    session.compose(
        "weight",
        operation="invalid extra axis",
        transform=lambda value: value.unsqueeze(0),
    )
    with pytest.raises(ConversionError):
        session.finish(source_constant=lambda _: None, target_constant=lambda _: None)
    assert session.report.failures
    _unchanged(target, before)


def _pair(framework):
    if framework in ("ggnn", "ggnn_v2"):
        from equitorch.nn.models.ggnn import EquFlash, EquFlashV2
        from equitorch.tests.utils.ggnn import (
            build_reference_equflash,
            import_reference_equflash_v2,
        )

        if framework == "ggnn":
            from equitorch.tests.utils.ggnn_model_helpers import _cfg

            source_cfg = _cfg(channel=2)
            target_cfg = dict(source_cfg, channel=3)
            return (
                build_reference_equflash(source_cfg),
                EquFlash(target_cfg),
                importlib.import_module("equitorch.convert.models.ggnn").convert_weights,
            )
        from equitorch.tests.utils.ggnn_v2_helpers import configuration

        source_cfg, target_cfg = configuration(), configuration()
        target_cfg["irreps_manual"] = ["4x0e", "4x0e+4x1o+4x2e", "4x0e"]
        source = import_reference_equflash_v2().EquFlashV2(copy.deepcopy(source_cfg))
        return (
            source,
            EquFlashV2(target_cfg),
            importlib.import_module("equitorch.convert.models.ggnn").convert_weights,
        )
    if framework == "dpa4":
        from equitorch.tests.utils.metrics import _source
        from equitorch.convert.models.dpa4 import from_reference, convert_weights

        ctor = _source("so3").SO3Linear
        source = ctor(
            lmax=1,
            in_channels=3,
            out_channels=4,
            n_focus=2,
            dtype=torch.float32,
            trainable=True,
        )
        other = ctor(
            lmax=1,
            in_channels=5,
            out_channels=4,
            n_focus=2,
            dtype=torch.float32,
            trainable=True,
        )
        target, _ = from_reference(other)
        return source, target, convert_weights
    utils = importlib.import_module("equitorch.tests.utils." + framework)
    conversion = importlib.import_module("equitorch.convert.models." + framework).convert_weights
    if framework == "fairchem":
        from equitorch.tests.utils.fairchem_parity_helpers import _small_cfg

        return (
            utils.build_reference_backbone(_small_cfg(sphere_channels=4)),
            utils.build_eqt_backbone(_small_cfg(sphere_channels=6)),
            conversion,
        )
    if framework == "equiformer_v2":
        source_cfg = utils.default_cfg(sphere_channels=4)
        target_cfg = utils.default_cfg(sphere_channels=6)
    elif framework == "equiformer_v3":
        source_cfg = utils.default_cfg(num_channels=4)
        target_cfg = utils.default_cfg(num_channels=6)
    elif framework == "nequip":
        source_cfg = utils.default_cfg(num_features=3, num_layers=2, radial_mlp_width=4)
        target_cfg = utils.default_cfg(num_features=4, num_layers=2, radial_mlp_width=4)
    elif framework == "mace":
        source_cfg = utils.default_cfg(
            num_features=3, l_max=1, num_layers=2, correlation=2, radial_MLP=[4]
        )
        target_cfg = utils.default_cfg(
            num_features=4, l_max=1, num_layers=2, correlation=2, radial_MLP=[4]
        )
    else:
        source_cfg = utils.default_cfg(
            num_tensor_features=2, num_scalar_features=4, num_layers=2, l_max=1
        )
        target_cfg = utils.default_cfg(
            num_tensor_features=3, num_scalar_features=4, num_layers=2, l_max=1
        )
    return (
        utils.build_reference_model(source_cfg),
        utils.build_eqt_model(target_cfg),
        conversion,
    )


@pytest.mark.convert
@pytest.mark.parametrize(
    "framework",
    [
        "nequip",
        "mace",
        "allegro",
        "equiformer_v2",
        "equiformer_v3",
        "fairchem",
        "ggnn",
        "ggnn_v2",
        "dpa4",
    ],
)
@pytest.mark.parametrize("problem", ["configuration", "metadata"])
def test_actual_framework_planning_failure_is_reported_and_atomic(framework, problem):
    source, target, convert = _pair(framework)
    if problem == "metadata":
        source = nn.Linear(2, 2)
    before = _snapshot(target)
    with pytest.raises(ConversionError) as caught:
        convert(source, target)
    report = caught.value.report
    assert report.unsupported and report.failures and not report.complete
    assert report.unsupported.count(str(caught.value)) == 1
    assert report.to_dict()["failures"] == report.failures
    _unchanged(target, before)


@pytest.mark.convert
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize(
    "error_type",
    [
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        ZeroDivisionError,
        RuntimeError,
    ],
)
def test_nested_planning_preserves_failure_classification(error_type, nested):
    source, target = nn.Linear(2, 2), nn.Linear(2, 2)
    session = ConversionSession(source, target)
    before = _snapshot(target)
    with pytest.raises(ConversionError) as caught:
        with session.planning():
            session.common()
            with session.planning() if nested else nullcontext():
                raise error_type("declared planning failure")
    assert caught.value.report is session.report
    assert bool(session.report.unsupported) == (error_type is not RuntimeError)
    assert len(session.report.failures) == 1
    assert not session.report.complete
    _unchanged(target, before)


@pytest.mark.convert
@pytest.mark.parametrize("execution", [False, True])
def test_nested_distinct_sessions_report_at_outer_boundary(execution):
    parent = ConversionSession(nn.Linear(2, 2), nn.Linear(2, 2))
    child = ConversionSession(nn.Linear(2, 2), nn.Linear(2, 2))
    with pytest.raises(ConversionError) as caught:
        with parent.planning():
            with child.planning():
                raise (RuntimeError if execution else ValueError)(
                    "inner planner failure"
                )
    assert caught.value.report is parent.report
    assert parent.report.failures and child.report.failures
    assert bool(parent.report.unsupported) == (not execution)
    assert bool(child.report.unsupported) == (not execution)


@pytest.mark.convert
def test_numeric_failure_stays_outside_configuration_classification():
    source, target = nn.Linear(2, 2), nn.Linear(2, 2)
    with torch.no_grad():
        source.bias.fill_(float("nan"))
    session = ConversionSession(source, target)
    with session.planning():
        session.common()
    before = _snapshot(target)
    with pytest.raises(ConversionError, match="Nonfinite converted state"):
        session.finish(source_constant=lambda _: None, target_constant=lambda _: None)
    assert session.report.failures and not session.report.unsupported
    _unchanged(target, before)


@pytest.mark.convert
@pytest.mark.parametrize("selection", ["generation", "kind", "model_generation"])
def test_invalid_equiformer_selection_has_failed_empty_state_report(selection):
    from equitorch.convert.models.equiformer import convert_equiformer_module, convert_equiformer

    source, target = nn.Identity(), nn.Identity()
    with pytest.raises(ConversionError, match="Declare supported Equiformer") as caught:
        if selection == "model_generation":
            convert_equiformer(source, target, generation=7)
        else:
            convert_equiformer_module(
                source,
                target,
                generation=7 if selection == "generation" else 2,
                kind="unknown" if selection == "kind" else "attention",
            )
    report = caught.value.report
    assert not report.missing_source and not report.missing_target
    assert report.unsupported and report.failures and not report.complete
