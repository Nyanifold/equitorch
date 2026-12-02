"""Conversion contracts: global species, state coverage and strict verification.

Atomic numbers/type ids are invariant labels. Positions/forces/input gradients
and HVPs are Cartesian vectors; energy and parameter gradients are invariant.
L2 comparisons pool only batch/channel axes and keep representation axes.
Batch permutations never change a species' model-wide type id.
"""

import copy
import pytest
import torch
from torch import nn

from equitorch.data import SpeciesTable
from equitorch.convert import ConversionReport, ConversionError, VerificationError
from equitorch.convert.base.verification import (
    compare_outputs,
    compare_tensor,
    verify_pair,
    parameter_gradient_check,
)
from equitorch.tests.utils import symmetry


dtype = symmetry.dtype
device = symmetry.device


@pytest.mark.convert
@pytest.mark.parametrize("converter", ["mace", "nequip", "allegro"])
def test_global_species_disjoint_graphs_and_device(converter, dtype, device):
    import importlib

    convert = importlib.import_module("equitorch.convert.models." + converter).convert_atomic_data
    species = SpeciesTable((8, 1, 6))
    first = {
        "pos": torch.tensor(
            [[0.0, 0.0, 0.0], [0.7, 0.1, 0.2]], dtype=dtype, device=device
        ),
        "atomic_numbers": torch.tensor([1, 6], device=device),
    }
    second = {
        "pos": torch.tensor(
            [[0.1, 0.2, 0.3], [0.8, 0.4, 0.6]], dtype=dtype, device=device
        ),
        "atomic_numbers": torch.tensor([8, 1], device=device),
    }
    original = copy.deepcopy([first, second])
    batch = convert([first, second], r_max=2.0, species=species, dtype=dtype)
    torch.testing.assert_close(
        batch["atom_types"], torch.tensor([1, 2, 0, 1], device=device)
    )
    torch.testing.assert_close(batch["node_attrs"].argmax(-1), batch["atom_types"])
    torch.testing.assert_close(batch["ptr"], torch.tensor([0, 2, 4], device=device))
    assert all(value.device == first["pos"].device for value in batch.values())
    solo = convert(second, r_max=2.0, species=species, dtype=dtype)
    torch.testing.assert_close(solo["atom_types"], batch["atom_types"][2:])
    for before, after in zip(original, [first, second]):
        for key in before:
            torch.testing.assert_close(before[key], after[key])
    bad = dict(second, atomic_numbers=torch.tensor([7, 1], device=device))
    with pytest.raises(ValueError, match="Unknown"):
        convert(bad, r_max=2.0, species=species, dtype=dtype)


@pytest.mark.convert
def test_species_table_rejects_ambiguous_or_invalid_ordering():
    for numbers in ((), (1, 1), (0, 1), (-1, 8), (1.0, 6), (True, 6), (10**8,)):
        with pytest.raises(ValueError):
            SpeciesTable(numbers)
    for mapping in ({1: 0, 6: 0}, {1: 1}, {1: -1}, {1: False}):
        with pytest.raises(ValueError):
            SpeciesTable.from_type_map(mapping)
    table = SpeciesTable.from_type_map({8: 0, 1: 1, 6: 2})
    assert table.atomic_numbers == (8, 1, 6)
    assert SpeciesTable.from_names(["O", "H", "C"]) == table


@pytest.mark.convert
@pytest.mark.parametrize("problem", ["missing", "shape", "nan", "empty", "dtype"])
def test_required_outputs_never_silently_skip(problem):
    a = torch.ones(4, 3)
    target = {"forces": a.clone()}
    if problem == "missing":
        target = {}
    elif problem == "shape":
        target["forces"] = a[:, :1]
    elif problem == "nan":
        target["forces"][0, 0] = float("nan")
    elif problem == "empty":
        a = a[:0]
        target["forces"] = a.clone()
    else:
        target["forces"] = a.double()
    with pytest.raises(VerificationError):
        compare_outputs({"forces": a}, target, {"forces": (-1,)}, atol=1e-5, rtol=1e-4)
    with pytest.raises(VerificationError):
        compare_outputs({}, {}, {}, atol=0, rtol=0)


@pytest.mark.convert
def test_worst_sample_l2_prevents_mean_cancellation():
    reference = torch.ones(2, 3)
    target = reference + torch.tensor([[1.0, 2.0, 3.0], [-1.0, -2.0, -3.0]])
    with pytest.raises(VerificationError, match="worst="):
        compare_tensor(reference, target, representation_axes=(-1,), atol=0.1, rtol=0)


class ToyEnergy(nn.Module):
    def __init__(self, dtype, device):
        super().__init__()
        self.weight = nn.Parameter(
            torch.tensor([0.7, -0.4, 0.3], dtype=dtype, device=device)
        )
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        return {
            "energy": ((x @ self.weight) ** 2).unsqueeze(-1),
            "forces": -2 * (x @ self.weight).unsqueeze(-1) * self.weight,
        }


@pytest.mark.convert
@pytest.mark.cuda
def test_verifier_preserves_rng_modes_and_input_data(dtype, device):
    ref = ToyEnergy(dtype, device)
    target = copy.deepcopy(ref)
    ref.train()
    ref.dropout.eval()
    target.eval()
    target.dropout.train()
    before = {
        module: module.training for model in (ref, target) for module in model.modules()
    }
    x = torch.randn(5, 3, dtype=dtype, device=device)
    snapshot = x.clone()
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    report = verify_pair(
        ref,
        target,
        reference_call=ref,
        target_call=target,
        variable=x,
        outputs={"energy": (), "forces": (-1,)},
        loss_key="energy",
    )
    assert report.passed and {"forward", "input_gradients", "input_hvp"} <= report.scope
    assert "parameter_gradients" in report.not_checked
    assert not report.fully_verified
    torch.testing.assert_close(x, snapshot)
    assert torch.equal(cpu_state, torch.get_rng_state())
    for a, b in zip(cuda_state, torch.cuda.get_rng_state_all() if cuda_state else []):
        assert torch.equal(a, b)
    assert before == {
        module: module.training for model in (ref, target) for module in model.modules()
    }

    def broken(value):
        return {"energy": value.sum(-1)}

    with pytest.raises(VerificationError):
        verify_pair(
            ref,
            target,
            reference_call=ref,
            target_call=broken,
            variable=x,
            outputs={"energy": (), "forces": (-1,)},
            loss_key="energy",
        )
    assert before == {
        module: module.training for model in (ref, target) for module in model.modules()
    }


@pytest.mark.convert
def test_state_report_rejects_missing_frozen_and_changed_trainability():
    source = nn.Linear(3, 2)
    target = copy.deepcopy(source)
    source.bias.requires_grad_(False)
    target.bias.requires_grad_(False)
    report = ConversionReport.for_modules(source, target)
    report.record("weight", "weight", "identity")
    assert report.missing_source == ("bias",) and report.missing_target == ("bias",)
    with pytest.raises(ConversionError):
        report.ignore("bias", "frozen does not mean ignorable")
    with pytest.raises(ConversionError):
        report.generate("bias", "cannot synthesize missing parameter")
    with pytest.raises(ConversionError):
        report.require_complete()
    report.record("bias", "bias", "identity")
    assert report.failures and not report.complete
    # Retry with a new report; filling coverage must not erase an earlier error.
    report = ConversionReport.for_modules(source, target)
    report.record("weight", "weight", "identity")
    report.record("bias", "bias", "identity")
    assert report.require_complete().complete
    target.bias.requires_grad_(True)
    mismatch = ConversionReport.for_modules(source, target)
    mismatch.record("weight", "weight", "identity")
    mismatch.record("bias", "bias", "identity")
    with pytest.raises(ConversionError, match="Trainability"):
        mismatch.require_complete()


@pytest.mark.convert
def test_state_report_rejects_split_ties():
    class Shared(nn.Module):
        def __init__(self, tied):
            super().__init__()
            self.a = nn.Parameter(torch.ones(3))
            self.b = self.a if tied else nn.Parameter(torch.ones(3))

    report = ConversionReport.for_modules(Shared(True), Shared(False))
    report.record("a", "a", "identity")
    report.record("b", "b", "identity")
    with pytest.raises(ConversionError, match="sharing"):
        report.require_complete()


@pytest.mark.convert
def test_registered_parameter_alias_is_one_covered_coordinate(dtype, device):
    from equitorch.convert.base.session import ConversionSession

    source = nn.Module()
    source.networks = nn.ModuleList([nn.Linear(3, 2, dtype=dtype, device=device)])
    source.aliases = source.networks
    source.networks[0].bias.requires_grad_(False)
    target = nn.Linear(3, 2, dtype=dtype, device=device)
    target.bias.requires_grad_(False)
    session = ConversionSession(source, target)
    session.add("networks.0.weight", "weight")
    session.add("networks.0.bias", "bias")
    report = session.finish(
        source_constant=lambda _: None, target_constant=lambda _: None
    )
    assert report.complete and not report.ignored_source
    assert report.source["networks.0.weight"].aliases == (
        "networks.0.weight",
        "aliases.0.weight",
    )
    x = torch.randn(4, 3, dtype=dtype, device=device)
    metrics = parameter_gradient_check(
        report,
        source,
        target,
        reference_objective=lambda module, value: (
            module.networks[0](value).square().sum()
        ),
        target_objective=lambda module, value: module(value).square().sum(),
        variable=x,
        parameter_hvp_projections=3,
    )()
    assert metrics


@pytest.mark.convert
def test_reshaped_target_aliases_keep_one_source_derivative_coordinate(dtype, device):
    from equitorch.convert.base.session import ConversionSession

    class FlatLinear(nn.Module):
        def __init__(self, weight):
            super().__init__()
            self.weight = weight

        def forward(self, x):
            return torch.nn.functional.linear(x, self.weight.reshape(2, 3))

    class TwoUses(nn.Module):
        def __init__(self, layers):
            super().__init__()
            self.layers = nn.ModuleList(layers)

        def forward(self, x):
            return self.layers[0](x) + self.layers[1](2 * x).square()

    linear = nn.Linear(3, 2, bias=False, dtype=dtype, device=device)
    source = TwoUses([linear, linear])
    flat = nn.Parameter(torch.empty(6, dtype=dtype, device=device))
    target = TwoUses([FlatLinear(flat), FlatLinear(flat)])
    session = ConversionSession(source, target)
    for name in ("layers.0.weight", "layers.1.weight"):
        session.add(
            "layers.0.weight",
            name,
            operation="shared source matrix flatten",
            transform=lambda value: value.reshape(-1),
        )
    report = session.finish(
        source_constant=lambda _: None, target_constant=lambda _: None
    )
    live = dict(source.named_parameters(remove_duplicate=False))
    mapped = report.mapped_parameters(live, target=target)
    assert mapped["layers.0.weight"] is mapped["layers.1.weight"]
    assert target.layers[0].weight is target.layers[1].weight
    x = torch.randn(4, 3, dtype=dtype, device=device)
    metrics = parameter_gradient_check(
        report,
        source,
        target,
        variable=x,
        reference_objective=lambda m, v: m(v).square().sum(),
        target_objective=lambda m, v: m(v).square().sum(),
        parameter_hvp_projections=3,
    )()
    assert metrics
    assert target.layers[0].weight is target.layers[1].weight


@pytest.mark.convert
def test_parameter_chain_rule_executes_transforms(dtype, device):
    reference = ToyEnergy(dtype, device)
    target = copy.deepcopy(reference)
    report = ConversionReport.for_modules(reference, target)
    # A nontrivial map that is exactly compensated by the target objective.
    report.record("weight", "weight", "scale 2", transform=lambda value: 2 * value)
    report.require_complete()
    x = torch.randn(5, 3, dtype=dtype, device=device)

    def source_objective(model, value):
        return model(value)["energy"].sum()

    def target_objective(model, value):
        return model(value)["energy"].sum() / 4

    check = parameter_gradient_check(
        report,
        reference,
        target,
        reference_objective=source_objective,
        target_objective=target_objective,
        variable=x,
    )
    metrics = check()
    assert (
        "parameter_gradient/weight" in metrics
        and "input_parameter_mixed/weight" in metrics
    )


@pytest.mark.convert
@pytest.mark.parametrize(
    "feed_forward,bias", [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize("layers", [2, 4])
def test_ggnn_report_complete_verification_and_no_grad(feed_forward, bias, layers):
    from equitorch.tests.utils.ggnn_model_helpers import _cfg, _data
    from equitorch.tests.utils.ggnn import build_reference_equflash
    from equitorch.nn.models.ggnn import EquFlash
    from equitorch.convert.models.ggnn import convert_weights, verify_conversion

    cfg = _cfg(num_layers=layers, lmax=2, channel=4)
    cfg.update(
        feed_forward=feed_forward,
        use_bias_in_linear=bias,
        scale=1.3,
        shift=0.0,
        conv_denominator=1.2,
    )
    ref, target = build_reference_equflash(cfg), EquFlash(cfg)
    with torch.no_grad():
        for name, parameter in ref.named_parameters():
            if parameter.requires_grad and not name.endswith(".coeffs"):
                parameter.uniform_(0.15, 0.4)
    conversion = convert_weights(ref, target)
    assert conversion.complete
    if feed_forward:
        assert any("feed_forward" in item.target for item in conversion.transforms)
    verification_data = _data()
    verification_data["edge_vec"] = verification_data["edge_vec"] * 0.15
    report = verify_conversion(
        ref, target, verification_data, conversion=conversion, atol=2e-5, rtol=2e-4
    )
    assert {"parameter_gradients", "input_parameter_mixed"} <= report.scope
    assert not report.not_checked
    assert report.fully_verified
    assert (
        max(
            metric.reference_norm
            for name, metric in report.comparisons.items()
            if name.startswith("parameter_gradient/")
        )
        > 1e-7
    )
    from equitorch.convert.base.verification import clone_data, compare_outputs

    no_grad_input = _data()
    with torch.no_grad():
        result = target(clone_data(no_grad_input))
        expected = ref(clone_data(no_grad_input))
    compare_outputs(
        expected,
        result,
        {"energy": (), "atomic_energy": (), "forces": (-1,), "stress": (-1,)},
        atol=2e-5,
        rtol=2e-4,
    )
    assert torch.isfinite(result["forces"]).all()
    assert torch.isfinite(result["stress"]).all()
    snapshot = {key: value.clone() for key, value in target.state_dict().items()}
    ref.register_parameter("unconverted_parameter", nn.Parameter(torch.ones(3)))
    with pytest.raises(ConversionError, match="unconverted_parameter"):
        convert_weights(ref, target)
    for name, value in target.state_dict().items():
        torch.testing.assert_close(value, snapshot[name])


@pytest.mark.convert
def test_ev3_converter_supports_energy_only_configuration():
    from equitorch.tests.utils import equiformer_v3 as te
    from equitorch.convert.models.equiformer_v3 import convert_weights

    cfg = te.default_cfg()
    reference = te.build_reference_model(cfg)
    target = te.build_eqt_model(cfg)
    reference.force_block = None
    target.force_block = None
    report = convert_weights(reference, target)
    missing = list(report.missing_target)
    assert not any("force_block" in name for name in missing)


@pytest.mark.convert
def test_uma_verifier_backbone_scope():
    from equitorch.tests.utils.fairchem_parity_helpers import _data, _small_cfg
    from equitorch.tests.utils.fairchem import (
        RefData,
        build_reference_backbone,
        build_eqt_backbone,
        transfer_backbone_weights,
    )
    from equitorch.convert.models.fairchem import verify_conversion

    cfg = _small_cfg()
    ref, target = build_reference_backbone(cfg), build_eqt_backbone(cfg)
    transfer_backbone_weights(ref, target)
    data = RefData(_data())
    data["unit_shifts"] = -data["cell_offsets"]
    report = verify_conversion(ref, target, data)
    assert report.passed and "node_embedding" in report.comparisons


@pytest.mark.convert
def test_output_comparison_error_is_rotation_invariant(dtype, device):
    reference = torch.randn(5, 3, 4, dtype=dtype, device=device)
    target = reference + torch.randn_like(reference) * 1e-4
    rotation = symmetry.rotation_matrix(dtype=dtype, device=device)

    def apply(x):
        return torch.einsum("ij,njc->nic", rotation, x)

    a = compare_tensor(reference, target, representation_axes=(1,), atol=1e-3, rtol=0)
    b = compare_tensor(
        apply(reference), apply(target), representation_axes=(1,), atol=1e-3, rtol=0
    )
    for name in ("mean_l2", "worst_l2"):
        torch.testing.assert_close(
            torch.tensor(getattr(a, name)),
            torch.tensor(getattr(b, name)),
            atol=1e-7 if dtype == torch.float32 else 1e-12,
            rtol=2e-3 if dtype == torch.float32 else 1e-8,
        )


@pytest.mark.convert
def test_fixed_basis_plan_with_multiple_batches(dtype, device):
    from equitorch import Irreps, ChanneledIrreps
    from equitorch.irreps import IrrepsLayout
    from equitorch.convert.base.layout import FixedBasisRotation

    layout = IrrepsLayout(ChanneledIrreps(Irreps("1x0+2x1+3x2+1x3"), 4))
    rotation = torch.tensor(
        [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float64
    )
    forward = FixedBasisRotation(layout, rotation).to(dtype=dtype, device=device)
    backward = FixedBasisRotation(layout, rotation.T).to(dtype=dtype, device=device)
    x = torch.randn(2, 3, layout.dim, 4, dtype=dtype, device=device, requires_grad=True)
    torch.testing.assert_close(
        backward(forward(x)),
        x,
        atol=2e-5 if dtype == torch.float32 else 1e-12,
        rtol=1e-5 if dtype == torch.float32 else 1e-12,
    )
    l1 = x[:, :, 1:7, :].reshape(2, 3, 3, 2, 4)
    expected = l1[:, :, [2, 0, 1], :, :].reshape(2, 3, 6, 4)
    torch.testing.assert_close(
        forward(x)[:, :, 1:7, :],
        expected,
        atol=1e-5 if dtype == torch.float32 else 1e-12,
        rtol=1e-5 if dtype == torch.float32 else 1e-12,
    )


@pytest.mark.convert
def test_strict_mace_verifier_includes_hvp(dtype, device):
    from equitorch.tests.utils import mace as tm
    from equitorch.convert.models.mace import convert_atomic_data, model_input, verify_conversion

    cfg = tm.default_cfg(
        num_elements=3,
        num_layers=1,
        l_max=1,
        num_features=3,
        num_bessel=4,
        correlation=2,
        radial_MLP=[5],
    )
    cfg["atomic_numbers"] = [1, 6, 8]
    with tm.default_dtype(dtype):
        ref = tm.build_reference_model(cfg).to(device)
        target = tm.build_eqt_model(cfg).to(device)
    tm.convert_and_load(ref, target)
    frame = {
        "pos": torch.tensor(
            [[0.0, 0.0, 0.0], [0.7, 0.1, 0.2], [0.1, 0.8, 0.3]],
            dtype=dtype,
            device=device,
        ),
        "atomic_numbers": torch.tensor([1, 6, 8], device=device),
    }
    data = model_input(
        convert_atomic_data(
            frame, r_max=5.0, species=SpeciesTable((1, 6, 8)), dtype=dtype
        )
    )
    report = verify_conversion(
        ref,
        target,
        data,
        atol=2e-5 if dtype == torch.float32 else 2e-10,
        rtol=2e-4 if dtype == torch.float32 else 2e-8,
    )
    assert {"input_gradients", "input_hvp"} <= report.scope


@pytest.mark.convert
def test_relative_comparison_does_not_erase_scale_at_zero_net_force():
    reference = torch.tensor([[1e6, 0.0, 0.0], [-1e6, 0.0, 0.0]])
    target = reference + torch.tensor([0.125, 0.0, 0.0])
    result = compare_tensor(
        reference, target, representation_axes=(-1,), atol=1e-5, rtol=1e-4
    )
    assert result.mean_l2 == 0.125 and result.reference_norm == 1e6


@pytest.mark.convert
def test_frozen_only_parameter_map_has_empty_derivative_space():
    source = ToyEnergy(torch.float64, "cpu")
    source.requires_grad_(False)
    target = copy.deepcopy(source)
    conversion = ConversionReport.for_modules(source, target)
    conversion.record("weight", "weight", "identity")
    conversion.require_complete()
    x = torch.randn(5, 3, dtype=torch.float64)

    def objective(model, value):
        return model(value)["energy"].sum()

    check = parameter_gradient_check(
        conversion,
        source,
        target,
        reference_objective=objective,
        target_objective=objective,
        variable=x,
    )
    report = verify_pair(
        source,
        target,
        reference_call=source,
        target_call=target,
        variable=x,
        outputs={"energy": ()},
        loss_key="energy",
        parameter_check=check,
    )
    assert report.fully_verified


@pytest.mark.convert
@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Reference cueq convolution requires CUDA"
)
@pytest.mark.parametrize("layers", [2, 3])
def test_ggnn_cueq_backend_layout_and_derivative_map(layers):
    from equitorch.tests.utils.ggnn_model_helpers import _cfg, _data
    from equitorch.tests.utils.ggnn import build_reference_equflash
    from equitorch.nn.models.ggnn import EquFlash
    from equitorch.convert.models.ggnn import convert_weights, verify_conversion

    cfg = _cfg(num_layers=layers, lmax=2, channel=4)
    cfg["conv_kwargs"] = {"conv_type": "cueq"}
    torch.manual_seed(902)
    ref, target = build_reference_equflash(cfg).cuda(), EquFlash(cfg).cuda()
    conversion = convert_weights(ref, target)
    data = {
        key: value.cuda() if isinstance(value, torch.Tensor) else value
        for key, value in _data().items()
    }
    report = verify_conversion(ref, target, data, conversion=conversion)
    assert report.fully_verified


@pytest.mark.convert
def test_reference_cueq_mixed_parity_layout_is_rejected_before_mutation():
    from equitorch.tests.utils.ggnn_model_helpers import _cfg
    from equitorch.tests.utils.ggnn import build_reference_equflash
    from equitorch.nn.models.ggnn import EquFlash
    from equitorch.convert.models.ggnn import convert_weights

    cfg = _cfg(num_layers=4, lmax=2, channel=4)
    cfg["conv_kwargs"] = {"conv_type": "cueq"}
    ref, target = build_reference_equflash(cfg), EquFlash(cfg)
    before = {name: value.clone() for name, value in target.state_dict().items()}
    with pytest.raises(
        ConversionError, match="Reference cueq tensor-product storage differs from its consumers"
    ) as result:
        convert_weights(ref, target)
    assert result.value.report.unsupported and not result.value.report.complete
    for name, value in target.state_dict().items():
        torch.testing.assert_close(value, before[name])


@pytest.mark.convert
def test_reference_mace_reduced_basis_precision_switch_is_isolated():
    from equitorch.tests.utils.mace import default_dtype
    from equitorch.tests.utils.mace_sc_helpers import _compare

    # Reproduce the actual ordering that exposed reference CG cache pollution.
    for precision in (torch.float32, torch.float64, torch.float32, torch.float64):
        with default_dtype(precision):
            _compare(1, 3, 2, 3, 4, torch.tensor([0, 1, 0, 1]), precision)
