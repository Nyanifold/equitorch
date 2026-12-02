"""Public SeZM verification on actual modules, descriptors and full models.

Module/latent components carry m; positions and physical forces are Cartesian;
fparam is invariant. Source descriptor geometry remains live while complete
models detach their public geometry. Full-model input AD therefore declares
fparam, and geometry detach is separately rejected as a false AD endpoint.
Energies are invariant and virials carry two Cartesian axes. Parameter gradients
and three HVPs use the executable source-coordinate conversion map.
"""

import json

import pytest
import torch

from equitorch.convert.models.dpa4 import (
    from_reference,
    verify_conversion,
    convert_inputs,
    convert_model_inputs,
    convert_denoising_inputs,
)
from equitorch.convert import VerificationReport, VerificationError
from equitorch.tests.utils.metrics import _source
from equitorch.tests.utils.dpa4_descriptor_helpers import _reference, _graph
from equitorch.tests.utils.dpa4_energy_model_helpers import _model, _inputs, _source_call
from equitorch.tests.utils.dpa4_denoising_model_helpers import (
    _model as _dens_model,
    _inputs as _dens_inputs,
    _source_dens,
    _OUTPUTS,
)
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


def _record(report, dtype, record_property):
    record_property(
        "dpa4_verification",
        json.dumps(
            {
                "dtype": str(dtype),
                "scope": sorted(report.scope),
                "not_checked": report.not_checked,
                "parameter_objective": report.parameter_objective,
                "metrics": {
                    name: {
                        "worst_l2": value.worst_l2,
                        "reference_norm": value.reference_norm,
                    }
                    for name, value in report.comparisons.items()
                },
            }
        ),
    )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("nonlinear", [False, True])
def test_original_module_public_verification(nonlinear, dtype, device, record_property):
    if nonlinear:
        source = (
            _source("ffn")
            .EquivariantFFN(
                lmax=2,
                channels=3,
                hidden_channels=4,
                s2_activation=False,
                glu_activation=True,
                mlp_bias=True,
                dtype=dtype,
                trainable=True,
            )
            .to(device)
        )
        with torch.no_grad():
            source.so3_linear_2.weight.normal_(std=0.15)
        source.so3_linear_1.weight.requires_grad_(False)
        width, focus = 3, 1
    else:
        source = (
            _source("so3")
            .SO3Linear(
                lmax=2,
                in_channels=3,
                out_channels=4,
                n_focus=2,
                mlp_bias=True,
                dtype=dtype,
                trainable=True,
            )
            .to(device)
        )
        source.bias.requires_grad_(False)
        width, focus = 3, 2
    native, conversion = from_reference(source)
    variable = torch.randn(3, 9, focus, width, dtype=dtype, device=device) * 0.2
    source.train()
    native.eval()
    original_modes = {
        m: m.training for root in (source, native) for m in root.modules()
    }
    with torch.no_grad():
        report = verify_conversion(
            source,
            native,
            variable,
            reference_forward=lambda m, x: {"features": m(x)},
            target_forward=lambda m, x: {"features": m(x)},
            outputs={"features": (-3,)},
            loss_key="features",
            energy_is_scalar=False,
            input_axes=(-3,),
            conversion=conversion,
            reference_energy=lambda m, x: {"features": m(x)},
            target_energy=lambda m, x: {"features": m(x)},
        )
    assert isinstance(report, VerificationReport) and report.fully_verified
    assert "parameter_hvp" in report.scope
    assert all(m.training == flag for m, flag in original_modes.items())
    if nonlinear:
        assert report.comparisons["input_hvp"].reference_norm > 1e-7
    _record(report, dtype, record_property)


@pytest.mark.model
@pytest.mark.parity
def test_original_descriptor_public_verification(dtype, device, record_property):
    source = _reference(
        dtype,
        device,
        n_focus=2,
        focus_dim=4,
        n_atten_head=2,
        atten_f_mix=True,
        atten_v_proj=True,
        atten_o_proj=True,
    )
    native, conversion = from_reference(source)
    positions, types, edges, mask = _graph(dtype, device)
    variable = positions[:, 0, 0]

    def source_call(module, x):
        descriptor, latent = module.forward_with_edges(
            extended_coord=x.reshape(2, 3, 3),
            extended_atype=types,
            edge_index=edges,
            edge_vec=x[edges[0]] - x[edges[1]],
            edge_mask=mask,
        )
        return {"descriptor": descriptor.reshape(6, 3), "latent": latent}

    def native_call(module, x):
        inputs = convert_inputs(
            source,
            extended_coord=x.reshape(2, 3, 3),
            extended_atype=types,
            edge_index=edges,
            edge_vec=x[edges[0]] - x[edges[1]],
            edge_mask=mask,
        )
        value = module(inputs)
        return {"descriptor": value["descriptor"], "latent": value["node_features"]}

    report = verify_conversion(
        source,
        native,
        variable,
        reference_forward=source_call,
        target_forward=native_call,
        outputs={"descriptor": (), "latent": (-3,)},
        loss_key="descriptor",
        energy_is_scalar=False,
        conversion=conversion,
    )
    assert report.fully_verified
    assert report.comparisons["input_hvp"].reference_norm > 1e-7
    _record(report, dtype, record_property)


def _energy_calls(source, inputs):
    def src(module, value):
        result = _source_call(module, dict(inputs, fparam=value))
        return {
            "total_energy": result["energy"].reshape(-1),
            "atomic_energy": result["atom_energy"].reshape(-1, 1),
            "forces": result["extended_force"].reshape(-1, 3),
            "virial": result["virial"].reshape(-1, 3, 3),
            "atomic_virial": result["extended_virial"].reshape(-1, 3, 3),
        }

    def dst(module, value):
        result = module(convert_model_inputs(source, **dict(inputs, fparam=value)))
        return {
            key: result[key]
            for key in (
                "total_energy",
                "atomic_energy",
                "forces",
                "virial",
                "atomic_virial",
            )
        }

    return src, dst


@pytest.mark.model
@pytest.mark.parity
def test_actual_conservative_public_verification(dtype, device, record_property):
    source = _model(dtype, device, condition=True)
    native, conversion = from_reference(source)
    inputs = _inputs(dtype, device, images=True)
    rc, tc = _energy_calls(source, inputs)
    schema = {
        "total_energy": (),
        "atomic_energy": (),
        "forces": (-1,),
        "virial": (-2, -1),
        "atomic_virial": (-2, -1),
    }
    report = verify_conversion(
        source,
        native,
        inputs["fparam"],
        reference_forward=rc,
        target_forward=tc,
        outputs=schema,
        loss_key="total_energy",
        input_axes=(),
        conversion=conversion,
        reference_parameter_objective=lambda m, x: rc(m, x)["total_energy"].sum(),
        target_parameter_objective=lambda m, x: tc(m, x)["total_energy"].sum(),
        parameter_objective_description="sum(total_energy); source eval conservative force graph is not retained",
    )
    assert report.fully_verified
    assert report.parameter_objective.startswith("sum(total_energy)")
    assert report.comparisons["input_hvp"].reference_norm > 1e-8
    _record(report, dtype, record_property)


@pytest.mark.model
@pytest.mark.parity
def test_actual_denoising_public_verification(dtype, device, record_property):
    source = _dens_model(dtype, device, condition=True)
    native, conversion = from_reference(source)
    inputs = _dens_inputs(dtype, device, images=True)

    def rc(module, value):
        result = _source_dens(module, dict(inputs, fparam=value))
        output = {
            tk: result[sk].reshape(-1, 3) if vector else result[sk].reshape(-1, 1)
            for sk, tk, vector in _OUTPUTS
        }
        output["atom_mask"] = result["mask"].reshape(-1)
        return output

    def tc(module, value):
        result = module(convert_denoising_inputs(source, **dict(inputs, fparam=value)))
        output = {
            tk: result[tk].reshape(-1, 3) if vector else result[tk].reshape(-1, 1)
            for _, tk, vector in _OUTPUTS
        }
        output["atom_mask"] = result["atom_mask"].reshape(-1)
        return output

    schema = {tk: (-1,) if vector else () for _, tk, vector in _OUTPUTS}
    schema["atom_mask"] = ()
    report = verify_conversion(
        source,
        native,
        inputs["fparam"],
        reference_forward=rc,
        target_forward=tc,
        outputs=schema,
        loss_key="total_energy",
        input_axes=(),
        conversion=conversion,
    )
    assert report.fully_verified
    assert report.parameter_objective.startswith("covector(")
    _record(report, dtype, record_property)


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "problem",
    [
        "missing",
        "shape",
        "dtype",
        "partial_objective",
        "conflicting_parameter_check",
        "callback",
        "empty_schema",
        "undeclared_loss",
    ],
)
def test_public_verification_rejects_incomplete_contract(problem):
    source = (
        _source("so3")
        .SO3Linear(
            lmax=1,
            in_channels=2,
            out_channels=2,
            n_focus=1,
            mlp_bias=True,
            dtype=torch.float64,
            trainable=True,
        )
        .cpu()
    )
    native, conversion = from_reference(source)
    x = torch.randn(2, 4, 1, 2, dtype=torch.float64)

    def output(module, value):
        result = module(value)
        if problem == "missing":
            return {}
        if problem == "shape":
            result = result[..., :1]
        if problem == "dtype":
            result = result.float()
        return {"features": result}

    options = {}
    if problem == "partial_objective":
        options["reference_parameter_objective"] = lambda m, x: m(x).sum()
    if problem == "conflicting_parameter_check":
        options["parameter_check"] = lambda: {}
    if problem == "callback":
        options["reference_energy"] = False
    with pytest.raises((VerificationError, ValueError)):
        verify_conversion(
            source,
            native,
            x,
            reference_forward=lambda m, v: {"features": m(v)},
            target_forward=output,
            outputs={} if problem == "empty_schema" else {"features": (-3,)},
            loss_key="undeclared" if problem == "undeclared_loss" else "features",
            energy_is_scalar=False,
            conversion=conversion,
            input_axes=(-3,),
            **options,
        )


@pytest.mark.model
@pytest.mark.parity
def test_public_verification_without_parameter_map_reports_scope():
    source = (
        _source("so3")
        .SO3Linear(
            lmax=1,
            in_channels=2,
            out_channels=2,
            n_focus=1,
            mlp_bias=True,
            dtype=torch.float64,
            trainable=True,
        )
        .cpu()
    )
    native, _ = from_reference(source)
    report = verify_conversion(
        source,
        native,
        torch.randn(2, 4, 1, 2, dtype=torch.float64),
        reference_forward=lambda m, x: {"features": m(x)},
        target_forward=lambda m, x: {"features": m(x)},
        outputs={"features": (-3,)},
        loss_key="features",
        energy_is_scalar=False,
        input_axes=(-3,),
    )
    assert report.passed and not report.fully_verified
    assert "parameter_gradients" in report.not_checked


@pytest.mark.model
@pytest.mark.parity
def test_complete_source_detached_geometry_cannot_prove_position_ad():
    source = _model(torch.float64, "cpu", condition=True)
    native, conversion = from_reference(source)
    inputs = _inputs(torch.float64, "cpu", images=True)

    def rc(module, value):
        return {
            "total_energy": _source_call(module, dict(inputs, coord=value))[
                "energy"
            ].reshape(-1)
        }

    def tc(module, value):
        return {
            "total_energy": module(
                convert_model_inputs(source, **dict(inputs, coord=value))
            )["total_energy"]
        }

    with pytest.raises(VerificationError, match="disconnected"):
        verify_conversion(
            source,
            native,
            inputs["coord"],
            reference_forward=rc,
            target_forward=tc,
            outputs={"total_energy": ()},
            loss_key="total_energy",
            conversion=conversion,
        )
