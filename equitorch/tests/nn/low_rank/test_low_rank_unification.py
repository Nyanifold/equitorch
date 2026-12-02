"""Actual SeZM LoRA with shared input bases and source-coordinate Hessians.

SO3 coefficients transform on m, local SO2 pairs on their component axis;
factor/base parameters and gates are invariant. Focus is independent output
grouping sharing A. Scalar-loss input gradients/HVPs transform covariantly;
weight derivatives use the same exact conversion map for base/A/B coordinates.
Merge validates values and input derivatives, not unchanged parameter spaces.
"""

import copy
from functools import partial
import pytest
import torch

from equitorch.convert.models.dpa4 import from_reference, convert_weights, convert_model_inputs
from equitorch.convert.base.report import ConversionError
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.nn.low_rank import (
    LowRankWeight,
    low_rank_adapter,
    merge_low_rank,
    parametrize_low_rank,
)
from equitorch.irreps import Irreps
from equitorch.tests.utils.metrics import (
    _source,
    _check as _module_check,
    _compare,
    _record_metrics,  # noqa: F401 - autouse metrics fixture
    _METRICS,
)
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils.dpa4_energy_model_helpers import (
    _model,
    _inputs,
    _source_call,
    _compare_outputs,
)
from equitorch.tests.utils.dpa4_descriptor_helpers import _reference
from equitorch.tests.utils import symmetry

from equitorch.tests.utils.low_rank_unification_helpers import (
    _linear as _linear,
)

dtype, device = symmetry.dtype, symmetry.device
_check = partial(_module_check, input_hvp_projections=3)


@pytest.mark.parity
@pytest.mark.parametrize("kind", ["SO3", "SO2"])
@pytest.mark.parametrize(
    "degree,order,focus,rank,bias",
    [(0, 0, 2, 1, False), (2, 1, 3, 2, True), (3, 3, 2, 4, True)],
)
def test_actual_low_rank_linear(kind, degree, order, focus, rank, bias, dtype, device):
    source = _linear(kind, degree, order, focus, rank, bias, dtype, device)
    target, report = from_reference(source)
    D = (
        (degree + 1) ** 2
        if kind == "SO3"
        else sum(2 * min(deg, order) + 1 for deg in range(degree + 1))
    )
    x = torch.randn(4, D, focus, 3, dtype=dtype, device=device)

    def rc(module, value):
        return (
            module(value)
            if kind == "SO3"
            else module(value.transpose(1, 2)).transpose(1, 2)
        )

    _check(source, target, report, x, reference_call=rc)

    def action(value):
        flat = value.flatten(-2)
        if kind == "SO3":
            rotated = symmetry.rotate_features(
                flat, Irreps([(1, (deg, None)) for deg in range(degree + 1)])
            )
        else:
            rotated = symmetry.rotate_so2(flat, target.linear.irreps_in)
        return rotated.reshape_as(value)

    _compare(target(action(x)), action(target(x)), "low_rank_group_action")
    if kind == "SO3":
        adapter = low_rank_adapter(target, "weight")
        assert adapter.A.shape == (degree + 1, rank, 3)
        assert adapter.B.shape == (degree + 1, focus * 4, rank)
    else:
        assert low_rank_adapter(target.parts, "0").A.shape == (rank, (degree + 1) * 3)
    merged = merge_low_rank(target)
    reference_merged = source.merge_into_base().to(device)
    _compare(rc(reference_merged, x), merged(x), "merged_values")
    assert not any(isinstance(m, LowRankWeight) for m in merged.modules())
    assert any(isinstance(m, LowRankWeight) for m in target.modules())
    fresh = copy.deepcopy(target)
    with torch.no_grad():
        for value in fresh.state_dict().values():
            value.zero_()
    fresh.load_state_dict(target.state_dict())
    _compare(target(x), fresh(x), "adapter_checkpoint")
    variable = x.detach().requires_grad_(True)
    a, b = target(variable), merged(variable)
    ga = torch.autograd.grad(a.square().sum(), variable, create_graph=True)[0]
    gb = torch.autograd.grad(b.square().sum(), variable, create_graph=True)[0]
    _compare(ga, gb, "merge_input_gradient")
    direction = torch.randn_like(variable)
    ha = torch.autograd.grad((ga * direction).sum(), variable)[0]
    hb = torch.autograd.grad((gb * direction).sum(), variable)[0]
    _compare(ha, hb, "merge_input_HVP", second=True)


@pytest.mark.parity
@pytest.mark.parametrize("kind", ["SO3", "SO2"])
def test_zero_delta_unlock_and_python_scale(kind, dtype, device):
    source = _linear(kind, 2, 1, 2, 2, True, dtype, device, zero=True)
    target, report = from_reference(source)
    D = 9 if kind == "SO3" else 7
    x = torch.randn(4, D, 2, 3, dtype=dtype, device=device)
    output = target(x)
    factors = [m for m in target.modules() if isinstance(m, LowRankWeight)]
    gradients = torch.autograd.grad(
        output.square().sum(), tuple(p for m in factors for p in (m.A, m.B))
    )
    assert all(torch.count_nonzero(g) == 0 for g in gradients[::2])
    assert any(torch.count_nonzero(g) > 0 for g in gradients[1::2])
    # This source buffer is checkpoint metadata. Current forward uses Python
    # scaling; changing metadata alone must not replace the actual multiplier.
    source.lora_scaling.fill_(9.0)
    converted, report = from_reference(source)
    _compare(output, converted(x), "python_scale_not_rounded_buffer")
    assert "lora_scaling" in report.ignored_source


@pytest.mark.parity
def test_wrong_adapter_configuration_is_atomic():
    source = _linear("SO3", 2, 1, 2, 2, True, torch.float64, "cpu")
    target, _ = from_reference(source)
    saved = copy.deepcopy(target.state_dict())
    low_rank_adapter(target, "weight").scale += 0.1
    with pytest.raises(ConversionError, match="Low-rank"):
        convert_weights(source, target)
    for name, value in target.state_dict().items():
        torch.testing.assert_close(value, saved[name])


@pytest.mark.parity
def test_invalid_native_injection_does_not_freeze_base():
    linear = torch.nn.Linear(3, 4)
    with pytest.raises(ValueError, match="axes"):
        parametrize_low_rank(linear, "weight", input_size=2, output_shape=(4,), rank=2)
    assert linear.weight.requires_grad
    assert set(linear.state_dict()) == {"weight", "bias"}


@pytest.mark.parity
@pytest.mark.parametrize("grid", [False, True])
def test_source_policy_full_conservative_model(grid, dtype, device):
    source = _model(dtype, device, condition=True)
    if grid:
        # Use the actual current SO3 FFN builder and include optional attention
        # projections whose native modules are built by composition factories.
        source.atomic_model.descriptor = _reference(
            dtype,
            device,
            ffn_so3_grid=True,
            n_focus=2,
            focus_dim=4,
            n_atten_head=2,
            atten_f_mix=True,
            atten_v_proj=True,
            atten_o_proj=True,
        )
    lora = _source("lora")
    lora.apply_lora_to_sezm(source, rank=2, alpha=1.3)
    source.to(device)
    with torch.no_grad():
        for module in source.modules():
            if isinstance(module, (lora.LoRASO3, lora.LoRASO2)):
                for name, p in module.named_parameters(recurse=False):
                    if name.startswith("B"):
                        p.normal_(std=0.07)
                if isinstance(module, lora.LoRASO2):
                    for p in module.B_m:
                        p.normal_(std=0.07)
    target, report = from_reference(source)
    inputs = _inputs(dtype, device, images=True)
    _compare_outputs(
        _source_call(source, inputs),
        target(convert_model_inputs(source, **inputs)),
        dtype,
    )
    merged = merge_low_rank(target)
    expected = copy.deepcopy(source)
    lora.merge_lora_into_base(expected)
    expected.to(device)
    _compare_outputs(
        _source_call(expected, inputs),
        merged(convert_model_inputs(source, **inputs)),
        dtype,
    )
    assert report.complete


def _adapt_model(dtype, device):
    source = _model(dtype, device, condition=True)
    module = _source("lora")
    module.apply_lora_to_sezm(source, rank=2, alpha=1.3)
    source.to(device)
    with torch.no_grad():
        for name, p in source.named_parameters():
            if any(part in name for part in (".B_by_l", ".B_m0", ".B_m.")):
                p.normal_(std=0.05)
    return source


@pytest.mark.parity
def test_source_model_lora_parameter_hvp_and_mixed(dtype, device):
    source = _adapt_model(dtype, device)
    target, report = from_reference(source)
    inputs = _inputs(dtype, device, images=True)

    def sr(module, value):
        out = _source_call(module, dict(inputs, fparam=value))
        return (
            out["energy"].square().sum() + 0.2 * out["extended_force"].square().sum()
        ) / 6

    def tr(module, value):
        out = module(convert_model_inputs(source, **dict(inputs, fparam=value)))
        return (
            out["total_energy"].square().sum() + 0.2 * out["forces"].square().sum()
        ) / 6

    metrics = parameter_gradient_check(
        report,
        source,
        target,
        reference_objective=sr,
        target_objective=tr,
        variable=inputs["fparam"],
        parameter_hvp_projections=3,
    )()
    for name, value in metrics.items():
        _METRICS.append(
            dict(
                name="lora_model/" + name,
                dtype=str(dtype),
                worst_l2=value.worst_l2,
                reference_norm=value.reference_norm,
            )
        )
    assert not target.descriptor.type_embedding.weight.requires_grad
    assert not target.descriptor.radial_basis.basis.frequencies.requires_grad


@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_lora_compiled_force_loss_and_merge_cache(dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    source = _adapt_model(dtype, "cuda")
    target, _ = from_reference(source)
    inputs = _inputs(dtype, "cuda")
    graph = convert_model_inputs(source, **inputs)
    eager = target(graph)
    before = torch._dynamo.utils.counters["stats"]["unique_graphs"]
    target.compile_force_readout()
    target(graph)
    actual = target(graph)
    assert torch._dynamo.utils.counters["stats"]["unique_graphs"] > before
    _compare(
        eager["forces"][:, :, None, None],
        actual["forces"][:, :, None, None],
        "compiled_lora_force",
    )
    parameters = tuple(p for p in target.parameters() if p.requires_grad)

    def loss(out):
        return (
            out["total_energy"].square().sum() + 0.2 * out["forces"].square().sum()
        ) / 6

    ga = torch.autograd.grad(loss(eager), parameters, allow_unused=True)
    gb = torch.autograd.grad(loss(actual), parameters, allow_unused=True)
    for p, a, b in zip(parameters, ga, gb):
        a = torch.zeros_like(p) if a is None else a
        b = torch.zeros_like(p) if b is None else b
        _compare(
            a,
            b,
            "compiled_lora_mixed",
            second=True,
            representation_axes=tuple(range(p.ndim)),
        )
    merged = merge_low_rank(target)
    assert merged._compiled_force_readout is None
    assert target._compiled_force_readout is not None
    _compare(
        target(graph)["forces"][:, :, None, None],
        merged(graph)["forces"][:, :, None, None],
        "merge_clears_only_copy_cache",
    )
