"""Executable framework weight maps and their complete derivative contract.

Positions, forces, position gradients and HVPs transform as Cartesian vectors;
energy and parameter coordinates are invariant. UMA embedding's m axis carries
SO(3). Vector/feature covectors carry the dual action, so their paired scalar
objective is invariant when both are transformed. These conversion comparisons
hold that covector fixed in the same basis on both sides. Conversion maps
conjugate parameter gradients by the exact Jacobian,
including concatenations, transposes, path scalings and basis permutations.
Comparisons preserve representation axes, average batch/channel and use L2.
"""

import copy
import importlib
import json

import pytest
import torch
from torch import nn

from equitorch.convert import ConversionError
from equitorch.convert.base.report import ConversionReport
from equitorch.convert.base.session import ConversionSession
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.tests.utils import symmetry


dtype = symmetry.dtype
device = symmetry.device


def _record_metrics(record_property, report, dtype, device):
    """Keep actual error evidence in pytest's JUnit artifact."""
    groups = {}
    for name, metric in report.comparisons.items():
        group = name.split("/")[0] if "/" in name else name
        groups[group] = max(groups.get(group, 0.0), metric.worst_l2)
    record_property(
        "verification",
        json.dumps(
            {
                "dtype": str(dtype),
                "device": device,
                "max_l2": groups,
                "scope": sorted(report.scope),
            },
            sort_keys=True,
        ),
    )


def _frame(dtype, device):
    return {
        "pos": torch.tensor(
            [[0.1, -0.2, 0.3], [0.8, 0.2, -0.1], [-0.3, 0.9, 0.4]],
            dtype=dtype,
            device=device,
        ),
        "atomic_numbers": torch.tensor([1, 6, 8], device=device),
    }


@pytest.mark.convert
@pytest.mark.parametrize(
    "framework",
    ["equiformer_v2", "equiformer_v3", "fairchem", "nequip", "mace", "allegro"],
)
def test_executable_whole_model_conversion(framework, dtype, device, record_property):
    torch.manual_seed(19)
    conversion = importlib.import_module("equitorch.convert.models." + framework)
    utils = importlib.import_module("equitorch.tests.utils." + framework)
    frame = _frame(dtype, device)
    if framework == "fairchem":
        from equitorch.tests.utils.fairchem_parity_helpers import _small_cfg, _data

        cfg = _small_cfg()
        # Buffers/parameters must be constructed at the tested precision.
        old = torch.get_default_dtype()
        try:
            torch.set_default_dtype(dtype)
            reference = utils.build_reference_backbone(cfg).to(device)
            target = utils.build_eqt_backbone(cfg).to(device)
            data = utils.RefData(_data())
        finally:
            torch.set_default_dtype(old)
        data = utils.RefData({key: value.to(device) for key, value in data.items()})
        data["unit_shifts"] = -data["cell_offsets"]
    else:
        if framework.startswith("equiformer"):
            cfg = utils.default_cfg()
        elif framework == "nequip":
            cfg = utils.default_cfg(
                type_names=["H", "C", "O"],
                num_features=3,
                num_layers=2,
                num_bessels=4,
                radial_mlp_width=5,
            )
        elif framework == "mace":
            cfg = utils.default_cfg(
                num_elements=3,
                num_features=3,
                num_layers=2,
                l_max=1,
                num_bessel=4,
                correlation=2,
                radial_MLP=[5],
            )
            cfg["atomic_numbers"] = [1, 6, 8]
        else:
            cfg = utils.default_cfg(
                type_names=["H", "C", "O"],
                num_layers=3,
                l_max=2,
                num_tensor_features=3,
                num_scalar_features=5,
                radial_chemical_embed_dim=4,
                scalar_embed_mlp_width=5,
                allegro_mlp_width=5,
                readout_mlp_width=4,
                per_type_energy_scales={"H": 0.8, "C": 1.2, "O": 1.4},
                per_type_energy_shifts={"H": 0.1, "C": -0.2, "O": 0.3},
                per_type_energy_scales_trainable=True,
                per_type_energy_shifts_trainable=True,
            )
        with utils.default_dtype(dtype):
            reference = utils.build_reference_model(cfg).to(device)
            target = utils.build_eqt_model(cfg).to(device)
        if framework.startswith("equiformer"):
            data = utils.fixture_data(frame, cfg, dtype)
        else:
            data = utils.fixture_data(frame, cfg, dtype)
    # Nonzero learned state also exercises all currently unused source parameters
    # (which must be represented, even when a particular graph has no gradient).
    report = conversion.convert_weights(reference, target)
    assert isinstance(report, ConversionReport) and report.complete
    assert not report.parameter_issues()
    if framework == "fairchem":
        verified = conversion.verify_conversion(
            reference, target, data, conversion=report
        )
    else:
        # Original EV2 builds a Wigner output with torch.zeros without dtype.
        # Execute it under the declared precision as well as constructing it there.
        with utils.default_dtype(dtype):
            verified = conversion.verify_conversion(
                reference, target, data, conversion=report
            )
    _record_metrics(record_property, verified, dtype, device)
    assert verified.fully_verified and not verified.not_checked
    assert any(name.startswith("parameter_gradient/") for name in verified.comparisons)
    assert any(
        name.startswith("input_parameter_mixed/") for name in verified.comparisons
    )


@pytest.mark.convert
@pytest.mark.parametrize(
    "framework",
    ["equiformer_v2", "equiformer_v3", "fairchem", "nequip", "mace", "allegro"],
)
def test_extra_frozen_state_rejects_without_partial_mutation(framework):
    conversion = importlib.import_module("equitorch.convert.models." + framework)
    utils = importlib.import_module("equitorch.tests.utils." + framework)
    if framework == "fairchem":
        from equitorch.tests.utils.fairchem_parity_helpers import _small_cfg

        cfg = _small_cfg()
        reference, target = (
            utils.build_reference_backbone(cfg),
            utils.build_eqt_backbone(cfg),
        )
    else:
        cfg = utils.default_cfg()
        reference, target = utils.build_reference_model(cfg), utils.build_eqt_model(cfg)
    reference.register_parameter(
        "unconverted_frozen_state",
        nn.Parameter(torch.tensor([0.7]), requires_grad=False),
    )
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ConversionError, match="unconverted_frozen_state"):
        conversion.convert_weights(reference, target)
    for name, value in target.state_dict().items():
        torch.testing.assert_close(value, before[name])


def _identity_session(reference, target):
    session = ConversionSession(reference, target)
    session.common()
    return session.finish(
        source_constant=lambda _: None, target_constant=lambda _: None
    )


@pytest.mark.convert
def test_parameter_check_accepts_moves_and_rejects_changed_structure():
    reference, target = nn.Linear(3, 2), nn.Linear(3, 2)
    conversion = _identity_session(reference, target)
    reference.double()
    target.double()
    x = torch.randn(4, 3, dtype=torch.float64)
    check = parameter_gradient_check(
        conversion,
        reference,
        target,
        reference_objective=lambda model, value: model(value).square().sum(),
        target_objective=lambda model, value: model(value).square().sum(),
        variable=x,
    )
    assert check()
    target.weight.requires_grad_(False)
    with pytest.raises(ConversionError, match="structure/trainability changed"):
        check()


@pytest.mark.convert
@pytest.mark.parametrize("normalization", ["component", None])
@pytest.mark.parametrize("coupling", [True, False])
def test_allegro_explicit_sparse_path_conversion(
    normalization, coupling, dtype, device
):
    from e3nn import o3
    from equitorch.tests.utils.allegro import RefContracter, EqtContracter, default_dtype
    from equitorch.convert.models.allegro import convert_contracter

    # Source uses a deliberately noncanonical block order and sparse instruction
    # list. Both path order and channel-sharing choices must be respected.
    source_spec = "1x1o + 1x0e + 1x2e"
    paths = [(0, 0, 2), (2, 2, 1), (1, 1, 1), (1, 0, 0)]
    with default_dtype(dtype):
        reference = RefContracter(
            o3.Irreps(source_spec),
            o3.Irreps(source_spec),
            o3.Irreps(source_spec),
            3,
            instructions=paths,
            path_channel_coupling=coupling,
            irrep_normalization=normalization,
        ).to(device)
        target = EqtContracter(
            source_spec,
            source_spec,
            source_spec,
            3,
            instructions=paths,
            path_channel_coupling=coupling,
            irrep_normalization=normalization,
        ).to(device)
    conversion = convert_contracter(reference, target)
    # Stored layout differs: reference (E,C,D), target (E,D,C), with
    # canonical blocks 0e,1o,2e rather than 1o,0e,2e.
    source_to_target = torch.tensor([3, 0, 1, 2, 4, 5, 6, 7, 8], device=device)
    target_to_source = torch.argsort(source_to_target)
    indexes = torch.tensor([0, 2, 1, 0], device=device)
    x = torch.randn(2, 4, 9, 3, dtype=dtype, device=device)

    def source_objective(model, value):
        left, right = [
            part.index_select(1, target_to_source).transpose(1, 2).contiguous()
            for part in value
        ]
        result = (
            model(left, right, indexes)
            .transpose(1, 2)
            .index_select(1, source_to_target)
        )
        return result.square().sum()

    def target_objective(model, value):
        return model(value[0], value[1], indexes).square().sum()

    source_value, target_value = (
        source_objective(reference, x),
        target_objective(target, x),
    )
    torch.testing.assert_close(
        source_value,
        target_value,
        atol=1e-10 if dtype == torch.float64 else 2e-4,
        rtol=1e-8 if dtype == torch.float64 else 1e-4,
    )
    check = parameter_gradient_check(
        conversion,
        reference,
        target,
        reference_objective=source_objective,
        target_objective=target_objective,
        variable=x,
    )
    assert check()


@pytest.mark.convert
def test_scalar_bilinear_subset_uses_actual_input_offsets(dtype, device):
    from e3nn import o3
    from equitorch.core import PerIrrepsBilinear
    from equitorch.irreps import Irreps
    from equitorch.irreps.layout import TransposeIrrepsLayout
    from equitorch.convert.modules.linear import ScalarBilinearConversionPlan

    source = o3.FullyConnectedTensorProduct("3x0e+2x1o+2x2e", "3x0e", "4x1o+3x2e").to(
        device=device, dtype=dtype
    )
    target = PerIrrepsBilinear(
        "3x0e+2x1o+2x2e", "3x0e", "4x1o+3x2e", channel_normalize=True
    ).to(device=device, dtype=dtype)
    plan = ScalarBilinearConversionPlan(source, target)
    session = ConversionSession(source, target)
    session.add(
        "weight", "weights", operation="scalar FCTP instruction plan", transform=plan
    )
    report = session.finish(
        source_constant=lambda _: "fixed CG", target_constant=lambda _: "fixed CG"
    )
    input_layout = TransposeIrrepsLayout(Irreps(str(source.irreps_in1)), device=device)
    output_layout = TransposeIrrepsLayout(Irreps(str(source.irreps_out)), device=device)
    attrs = torch.randn(5, 3, dtype=dtype, device=device)
    x = torch.randn(5, source.irreps_in1.dim, dtype=dtype, device=device)
    reference = source(input_layout.ir_mul_to_mul_ir(x), attrs)
    result = target(x, attrs)
    from equitorch.convert.base.verification import compare_tensor

    compare_tensor(
        output_layout.mul_ir_to_ir_mul(reference),
        result,
        representation_axes=(-1,),
        atol=2e-5 if dtype == torch.float32 else 1e-10,
        rtol=1e-4 if dtype == torch.float32 else 1e-8,
    )
    check = parameter_gradient_check(
        report,
        source,
        target,
        reference_objective=lambda module, value: (
            module(input_layout.ir_mul_to_mul_ir(value), attrs).square().sum()
        ),
        target_objective=lambda module, value: module(value, attrs).square().sum(),
        variable=x,
    )
    assert check()


@pytest.mark.convert
def test_bilinear_no_paths_and_empty_output_have_no_phantom_parameters():
    from equitorch.core import PerIrrepsBilinear

    empty = PerIrrepsBilinear("2x1o", "2x0e", [])
    assert not list(empty.parameters())
    assert empty(torch.randn(4, 6), torch.randn(4, 2)).shape == (4, 0)
    zero = PerIrrepsBilinear("2x1o", "2x0e", "3x2e")
    assert not list(zero.parameters())
    torch.testing.assert_close(
        zero(torch.randn(4, 6), torch.randn(4, 2)), torch.zeros(4, 15)
    )


@pytest.mark.convert
def test_conversion_rejects_nonfinite_map_before_any_write():
    reference, target = nn.Linear(2, 2), nn.Linear(2, 2)
    with torch.no_grad():
        reference.bias.fill_(float("nan"))
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ConversionError, match="Nonfinite converted state"):
        _identity_session(reference, target)
    for key, value in target.state_dict().items():
        torch.testing.assert_close(value, before[key])


@pytest.mark.convert
@pytest.mark.parametrize("head", ["force", "stress", "energy"])
def test_uma_head_report_and_mixed_derivatives(head, dtype, device, record_property):
    torch.manual_seed(17)
    from types import SimpleNamespace
    from equitorch.tests.utils.fairchem import Linear_Force_Head, Linear_Energy_Head
    from fairchem.core.models.uma.escn_md import MLP_Stress_Head as RefStress
    from equitorch.nn.models.fairchem import MLP_Stress_Head
    from equitorch.nn.models.fairchem.so3 import SO3_Linear
    from equitorch.nn.models.fairchem.common import global_basis_matrix
    from equitorch.tests.utils.allegro import default_dtype
    from equitorch.convert.models.fairchem import (
        convert_energy_block,
        convert_linear_force_head,
        convert_stress_head,
    )
    from equitorch.convert.base.verification import verify_pair, required_output_objective

    backbone = SimpleNamespace(sphere_channels=3, hidden_channels=4)
    with default_dtype(dtype):
        if head == "force":
            reference, target = Linear_Force_Head(backbone), SO3_Linear(3, 1, lmax=1)
        elif head == "stress":
            reference, target = RefStress(backbone), MLP_Stress_Head(backbone)
        else:
            reference, target = (
                Linear_Energy_Head(backbone).energy_block,
                nn.Linear(3, 1),
            )
    reference.to(device)
    target.to(device)
    converter = {
        "force": convert_linear_force_head,
        "stress": convert_stress_head,
        "energy": convert_energy_block,
    }[head]
    conversion = converter(reference, target)
    assert conversion.complete
    x = torch.randn(5, 9, 3, dtype=dtype, device=device)
    basis = global_basis_matrix(2).to(x)
    data = {
        "natoms": torch.tensor([2, 3], device=device),
        "batch": torch.tensor([0, 0, 1, 1, 1], device=device),
    }
    key = {"force": "forces", "stress": "stress", "energy": "energy"}[head]
    schema = {key: () if head == "energy" else (-1,)}

    def source_call(model, value):
        common = torch.einsum("ij,njc->nic", basis, value)
        if head == "energy":
            return {key: model(common[:, 0, :])}
        # Reference compose_tensor creates tensors in the global default dtype.
        with default_dtype(dtype):
            return model(data, {"node_embedding": common})

    def target_call(model, value):
        if head == "force":
            return {key: model(value[:, :4, :])[:, 1:4, 0][:, [2, 0, 1]]}
        if head == "energy":
            return {key: model(value[:, 0, :])}
        return model(data, {"node_embedding": value})

    check = parameter_gradient_check(
        conversion,
        reference,
        target,
        reference_objective=lambda model, value: required_output_objective(
            source_call(model, value), schema
        ),
        target_objective=lambda model, value: required_output_objective(
            target_call(model, value), schema
        ),
        variable=x,
    )
    report = verify_pair(
        reference,
        target,
        reference_call=lambda value: source_call(reference, value),
        target_call=lambda value: target_call(target, value),
        variable=x,
        outputs=schema,
        loss_key=key,
        energy_is_scalar=False,
        input_axes=(-2,),
        parameter_check=check,
    )
    _record_metrics(record_property, report, dtype, device)
    assert report.fully_verified


@pytest.mark.convert
def test_conversion_rejects_finite_source_overflow_on_cast_atomically():
    reference, target = nn.Linear(2, 2).double(), nn.Linear(2, 2).float()
    with torch.no_grad():
        reference.bias.fill_(1e100)
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ConversionError, match="after dtype cast"):
        _identity_session(reference, target)
    for key, value in target.state_dict().items():
        torch.testing.assert_close(value, before[key])
