"""Explicit raw-category arithmetic and canonical SeZM condition consumption.

Categories are discrete invariant labels. Float truncation has no continuous
derivative contract. Scalar multipliers expose live input and source-parameter
mixed/HVP paths. Positions and forces are Cartesian vectors, energies invariant.
Native tensor execution consumes integer ids, with raw casts outside forward.
"""

import copy
import importlib
from dataclasses import replace

import pytest
import torch

from equitorch.data import ConditionSpec, prepare_conditions
from equitorch.convert import ConversionError
from equitorch.convert.models.dpa4 import (
    from_reference,
    convert_inputs,
    convert_model_inputs,
    convert_weights,
)
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.tests.utils.metrics import _source, _check, _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils.dpa4_descriptor_helpers import _reference, _graph
from equitorch.tests.utils.dpa4_energy_model_helpers import _inputs, _compare_outputs
from equitorch.tests.utils.dpa4_fitting_helpers import _fitting
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.fixture
def _compile_scope():
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


@pytest.mark.contract
@pytest.mark.parametrize("order", ["offset_first", "truncate_first"])
def test_declared_category_cast_order(order, dtype, device):
    spec = ConditionSpec(
        "charge",
        "categorical",
        "graph",
        3,
        num_classes=200,
        offset=100,
        category_cast=order,
    )
    raw = torch.tensor([-2.75, -1.5, -0.25, 0.25, 1.5], dtype=dtype, device=device)
    actual = prepare_conditions(
        {"charge": raw}, (spec,), num_nodes=0, num_graphs=5, device=device, dtype=dtype
    )["charge"]
    expected = raw.long() + 100 if order == "truncate_first" else (raw + 100).long()
    assert torch.equal(actual, expected)
    assert actual.dtype == torch.long and not actual.requires_grad


def _canonical(module, raw):
    return prepare_conditions(
        {"charge": raw[:, 0], "spin": raw[:, 1]},
        module.condition_specs,
        num_nodes=0,
        num_graphs=raw.shape[0],
        device=raw.device,
        dtype=raw.dtype if raw.is_floating_point() else torch.get_default_dtype(),
    )


@pytest.mark.contract
def test_actual_fractional_charge_spin_source_coordinates(dtype, device):
    source = (
        _source("embedding")
        .ChargeSpinEmbedding(
            embed_dim=3, activation_function="gelu", dtype=dtype, trainable=True
        )
        .to(device)
    )
    native, report = from_reference(source)
    raw = torch.tensor(
        [[-2.75, 0.9], [-0.25, 1.9], [3.5, 2.1]], dtype=dtype, device=device
    )
    ids = _canonical(native, raw)
    assert torch.equal(ids["charge"], raw[:, 0].long() + 100)
    x = torch.randn(3, 1, 1, 3, dtype=dtype, device=device)
    _check(
        source,
        native,
        report,
        x,
        reference_call=lambda m, v: m(raw)[:, None, None] * v,
        target_call=lambda m, v: m(ids)[:, None, None] * v,
        input_hvp_projections=3,
    )
    with pytest.raises(TypeError, match="canonical mapping"):
        native(raw)
    with pytest.raises(ValueError, match="integer tensor"):
        native({"charge": raw[:, 0], "spin": raw[:, 1]})


@pytest.mark.contract
@pytest.mark.compile
@pytest.mark.parametrize("use_default", [False, True])
def test_conditioned_descriptor_prepared_ids_and_default_buffer(
    use_default, dtype, device, _compile_scope
):
    raw = torch.tensor([[-1.75, 0.9], [2.25, 1.9]], dtype=dtype, device=device)
    source = _reference(
        dtype,
        device,
        add_chg_spin_ebd=True,
        **({"default_chg_spin": [-1.75, 0.9]} if use_default else {}),
    )
    native, report = from_reference(source)
    x, types, edges, mask = _graph(dtype, device)
    pos = x[:, 0, 0]
    values = dict(
        extended_coord=pos.reshape(2, 3, 3),
        extended_atype=types,
        edge_index=edges,
        edge_vec=pos[edges[0]] - pos[edges[1]],
        edge_mask=mask,
    )
    charge = source._canonicalize_charge_spin(
        None if use_default else raw, nf=2, dtype=dtype, device=pos.device
    )
    expected, latent = source.forward_with_edges(**values, charge_spin=charge)
    data = convert_inputs(source, **values, charge_spin=None if use_default else raw)
    assert "charge_spin" not in data
    if use_default:
        assert "conditions" not in data
        assert native.default_condition == (99, 0)
        assert native.default_condition_indices.dtype == torch.long
        assert native.default_condition_indices.device == pos.device
        assert "default_condition_indices" not in native.state_dict()
    else:
        assert torch.equal(
            data["conditions"]["charge"], torch.tensor([99, 102], device=device)
        )
    actual = native(data)
    _compare(
        expected.reshape(6, 3),
        actual["descriptor"],
        "canonical conditioned descriptor",
        representation_axes=(),
        comparison_dtype=dtype,
    )
    _compare(
        latent,
        actual["node_features"],
        "canonical conditioned latent",
        representation_axes=(-3,),
        comparison_dtype=dtype,
    )
    for model in (copy.deepcopy(native), torch.compile(native, fullgraph=True)):
        _compare(
            actual["descriptor"],
            model(data)["descriptor"],
            "condition descriptor copy/compile",
            representation_axes=(),
            comparison_dtype=dtype,
        )
    assert report.complete


def _conditioned_model(device):
    descriptor = _reference(
        torch.float64,
        device,
        add_chg_spin_ebd=True,
        default_chg_spin=[-1.99999999, 0.99999999],
    )
    cls = importlib.import_module("deepmd.pt.model.model.sezm_model").SeZMModel
    return cls(
        descriptor=descriptor,
        fitting=_fitting(torch.float64, device),
        type_map=["H", "O"],
        use_compile=False,
        enable_tf32=False,
    ).to(device)


@pytest.mark.contract
@pytest.mark.parametrize("use_default", [False, True])
def test_actual_public_model_category_precision_follows_source_preprocessing(
    use_default, dtype, device
):
    source = _conditioned_model(device)
    native, report = from_reference(source)
    values = _inputs(dtype, device)
    values.pop("fparam")
    values.pop("aparam")
    raw = (
        None
        if use_default
        else torch.tensor(
            [[-1.99999999, 0.99999999]], dtype=torch.float64, device=device
        )
    )
    data = convert_model_inputs(source, **values, charge_spin=raw)
    canonical = source.convert_charge_spin(
        raw, nf=2, dtype=source.global_pt_float_precision, device=values["coord"].device
    )
    assert torch.equal(data["conditions"]["charge"], canonical[:, 0].long() + 100)
    assert torch.equal(data["conditions"]["spin"], canonical[:, 1].long())
    expected = source.forward_lower(**values, charge_spin=raw, do_atomic_virial=True)
    observed = native(data)
    _compare_outputs(expected, observed, torch.float64)
    if dtype == torch.float64 and not use_default:
        checks = parameter_gradient_check(
            report,
            source,
            native,
            variable=torch.ones(2, 1, dtype=torch.float64, device=device),
            reference_objective=lambda m, v: (
                (m.forward_lower(**values, charge_spin=raw)["energy"] * v)
                .square()
                .sum()
            ),
            target_objective=lambda m, v: (
                (m(data)["total_energy"].reshape(2, 1) * v).square().sum()
            ),
            parameter_hvp_projections=3,
        )()
        assert checks


@pytest.mark.contract
def test_category_policy_mismatch_is_atomic():
    source = _source("embedding").ChargeSpinEmbedding(
        embed_dim=3, dtype=torch.float64, activation_function="gelu", trainable=True
    )
    native, _ = from_reference(source)
    native.condition_specs = (
        replace(native.condition_specs[0], category_cast="offset_first"),
        native.condition_specs[1],
    )
    previous = {name: value.clone() for name, value in native.state_dict().items()}
    with pytest.raises(ConversionError, match="condition declarations"):
        convert_weights(source, native)
    assert all(
        torch.equal(previous[name], value)
        for name, value in native.state_dict().items()
    )


@pytest.mark.contract
def test_category_policy_rejects_undefined_and_continuous_modes():
    with pytest.raises(ValueError, match="cast order"):
        ConditionSpec(
            "a", "categorical", "graph", 3, num_classes=2, category_cast="round"
        )
    with pytest.raises(ValueError, match="Continuous conditions"):
        ConditionSpec("a", "continuous", "graph", 3, category_cast="truncate_first")
