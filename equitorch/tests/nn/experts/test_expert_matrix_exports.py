"""Expert export retains scalar matrix/bias arithmetic and effective aliases.

Inputs, coefficients and all parameter coordinates are invariant scalar axes;
sample permutations transport outputs and input gradients/HVPs. Export changes
expert/router coordinates, so derivatives compare inputs, never old parameter
coordinates. Actual MOLE forward is used for the linear source profile; native
matmul controls do not pretend to run unavailable fairchem_cpp/DGL kernels.
"""

import copy

import pytest
import torch
from torch import nn

from equitorch.nn import ExpertLinear, SegmentPartition, ScalarAffine, merge_expert_layers
from equitorch.tests.utils.expert_unification_helpers import _source
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


def _pair(execution, dtype, device, bias=True):
    layer = ExpertLinear(
        3, 4, 5, bias=bias, execution=execution, dtype=dtype, device=device
    ).eval()
    layer.weights.requires_grad_(False)
    if layer.bias is not None:
        layer.bias.requires_grad_(False)
    coefficients = torch.randn(2, 3, dtype=dtype, device=device)
    cpu = torch.get_rng_state().clone()
    gpu = torch.cuda.get_rng_state().clone() if device == "cuda" else None
    merged = layer.merged_linear_layer(coefficients, system=1)
    assert torch.equal(cpu, torch.get_rng_state())
    if gpu is not None:
        assert torch.equal(gpu, torch.cuda.get_rng_state())
    owner = merged if execution == "linear" else merged.linear
    assert not owner.weight.requires_grad and not merged.training
    return layer, merged, coefficients, SegmentPartition.from_sizes([0, 3])


@pytest.mark.contract
@pytest.mark.parametrize("execution", ["linear", "matmul"])
def test_export_matrix_policy_and_input_three_hvps(execution, dtype, device):
    layer, merged, coefficients, partition = _pair(execution, dtype, device)
    assert isinstance(merged, nn.Linear if execution == "linear" else ScalarAffine)
    if execution == "linear":
        source = _source()
        context = source.MOLEGlobals(coefficients, torch.tensor([0, 3]))
        original = (
            source.MOLE(3, 4, 5, context, True).to(dtype=dtype, device=device).eval()
        )
        with torch.no_grad():
            original.weights.copy_(layer.weights)
            original.bias.copy_(layer.bias)
        before = original
    else:

        def before(x):
            return layer(x, coefficients, partition)

    x = torch.randn(3, 2, 4, dtype=dtype, device=device, requires_grad=True)
    a, b = before(x), merged(x)
    _compare(a, b, "matrix export value", representation_axes=())

    def loss(value):
        return (value.square().sum() * value.new_tensor(0.1)).sin()

    ga, gb = [torch.autograd.grad(loss(y), x, create_graph=True)[0] for y in (a, b)]
    _compare(ga, gb, "matrix export input gradient", representation_axes=())
    for _ in range(3):
        direction = torch.randn_like(x)
        ha, hb = [
            torch.autograd.grad((g * direction).sum(), x, retain_graph=True)[0]
            for g in (ga, gb)
        ]
        _compare(
            ha, hb, "matrix export input three-HVP", second=True, representation_axes=()
        )


@pytest.mark.contract
@pytest.mark.cuda
@pytest.mark.parametrize("execution", ["linear", "matmul"])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("where", ["cpu", "cuda"])
def test_bfloat16_autocast_export_dtype_and_values(execution, bias, where):
    if where == "cuda" and (
        not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()
    ):
        pytest.skip("CUDA BF16 unavailable")
    layer, merged, coefficients, partition = _pair(
        execution, torch.float32, where, bias
    )
    x = torch.randn(3, 2, 4, device=where, requires_grad=True)
    with torch.autocast(where, dtype=torch.bfloat16):
        a, b = layer(x, coefficients, partition), merged(x)
    expected = torch.float32 if execution == "matmul" and bias else torch.bfloat16
    assert a.dtype == b.dtype == expected
    assert torch.equal(a, b)
    ga = torch.autograd.grad(a.float().square().sum(), x)[0]
    gb = torch.autograd.grad(b.float().square().sum(), x)[0]
    _compare(ga, gb, "autocast matrix export input gradient", representation_axes=())


@pytest.mark.contract
def test_mixed_execution_exports_keep_shared_output_first_coordinates(dtype, device):
    fused = ExpertLinear(3, 4, 5, execution="linear", dtype=dtype, device=device)
    after = ExpertLinear(3, 4, 5, execution="matmul", dtype=dtype, device=device)
    after.weights = fused.weights
    after.bias = fused.bias
    root = nn.ModuleDict(dict(fused=fused, after=after, again=after))
    coefficients = torch.randn(2, 3, dtype=dtype, device=device)
    exported = merge_expert_layers(root, coefficients, system=1)
    assert exported["after"] is exported["again"]
    assert exported["fused"].weight is exported["after"].linear.weight
    assert exported["fused"].bias is exported["after"].linear.bias
    x = torch.randn(3, 2, 4, dtype=dtype, device=device)
    partition = SegmentPartition.from_sizes([0, 3])
    for key in ("fused", "after"):
        _compare(
            root[key](x, coefficients, partition),
            exported[key](x),
            "mixed export alias value",
            representation_axes=(),
        )
    restored = merge_expert_layers(root, coefficients, system=1)
    restored.load_state_dict(exported.state_dict())
    for model in (copy.deepcopy(exported), restored):
        assert model["fused"].weight is model["after"].linear.weight
        _compare(
            model["after"](x),
            exported["after"](x),
            "mixed export copy/reload",
            representation_axes=(),
        )


@pytest.mark.contract
def test_scalar_affine_rejects_unknown_matrix_execution():
    with pytest.raises(ValueError, match="matrix execution"):
        ScalarAffine(4, 5, matrix_execution="unknown")


@pytest.mark.contract
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.parametrize("execution", ["linear", "matmul"])
def test_export_cuda_compile_reload_and_materialized_hvps(execution, dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    layer, merged, coefficients, partition = _pair(execution, dtype, "cuda")
    restored = (
        nn.Linear(4, 5, dtype=dtype, device="cuda")
        if execution == "linear"
        else ScalarAffine(4, 5, matrix_execution="matmul", dtype=dtype, device="cuda")
    ).eval()
    restored.load_state_dict(merged.state_dict())
    restored.requires_grad_(False)
    x = torch.randn(3, 2, 4, dtype=dtype, device="cuda", requires_grad=True)
    expected = layer(x, coefficients, partition)
    compiled = torch.compile(restored, fullgraph=True, dynamic=False)
    compiled(x)
    actual = compiled(x)
    _compare(expected, actual, "compiled matrix export value", representation_axes=())

    def loss(value):
        return (value.square().sum() * value.new_tensor(0.1)).sin()

    ga = torch.autograd.grad(loss(expected), x)[0]
    gb = torch.autograd.grad(loss(actual), x)[0]
    _compare(ga, gb, "compiled matrix export gradient", representation_axes=())
    gradient = torch.func.grad(lambda value: loss(restored(value)))

    def bundle(value, direction):
        second = torch.func.grad(lambda v: (gradient(v) * direction).sum())
        return gradient(value), second(value)

    materialized = torch.compile(bundle, fullgraph=True, dynamic=False)
    for _ in range(3):
        args = (x.detach(), torch.randn_like(x))
        for i, (a, b) in enumerate(zip(bundle(*args), materialized(*args))):
            _compare(
                a,
                b,
                "compiled matrix export three-HVP",
                second=i == 1,
                representation_axes=(),
            )


@pytest.mark.contract
def test_actual_sezm_scalar_conversion_rejects_changed_execution_atomically():
    from equitorch.tests.utils.metrics import _source as sez_source
    from equitorch.convert.models.dpa4 import from_reference, convert_weights
    from equitorch.convert import ConversionError

    source = sez_source("radial").MLPLayer(4, 5, bias=True, precision="float64")
    target, _ = from_reference(source)
    target.matrix_execution = "matmul"
    state = copy.deepcopy(target.state_dict())
    with pytest.raises(ConversionError, match="matrix execution"):
        convert_weights(source, target)
    assert all(
        torch.equal(value, target.state_dict()[name]) for name, value in state.items()
    )


@pytest.mark.contract
def test_native_scalar_session_cannot_ignore_matrix_execution():
    from equitorch.convert.base.session import ConversionSession
    from equitorch.convert import ConversionError

    source = ScalarAffine(4, 5, matrix_execution="linear")
    target = ScalarAffine(4, 5, matrix_execution="matmul")
    before = copy.deepcopy(target.state_dict())
    session = ConversionSession(source, target)
    with pytest.raises(ConversionError, match="matrix execution"):
        with session.planning():
            session.common()
    assert all(
        torch.equal(value, target.state_dict()[name]) for name, value in before.items()
    )
