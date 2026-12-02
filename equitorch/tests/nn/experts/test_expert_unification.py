"""Actual expert mixtures: invariant router/parameter axes, shared feature maps.

Dense input coordinates are independent scalars, SO(2) cos/sin coordinates
rotate on their coefficient axis. Expert/system/copy/channel axes do not rotate.
Scalar objectives use squared norms; parameters use their full Frobenius norm.
Forward, input/parameter gradients, mixed derivatives and three HVP directions
are compared against unchanged actual UMA modules, with explicit chunk routing.
"""

import copy
from functools import partial
import pytest
import torch

from equitorch.nn.experts import (
    ExpertLinear,
    ExpertSO2Linear,
    ExpertCoefficientNorm,
    SegmentPartition,
)
from equitorch.convert.modules.experts import from_reference, convert_expert_weights
from equitorch.convert.base.report import ConversionError
from equitorch.irreps import ChanneledIrreps, SO2RealIrreps
from equitorch.tests.utils.metrics import (
    _check as _module_check,
    _compare,
    _record_metrics,  # noqa: F401 - autouse evidence fixture
)  # noqa: F401
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils import symmetry

from equitorch.tests.utils.expert_unification_helpers import (
    _source as _source,
)

dtype, device = symmetry.dtype, symmetry.device
_check = partial(_module_check, input_hvp_projections=3)


@pytest.mark.parity
@pytest.mark.parametrize(
    "sizes,start,rows,middle,bias",
    [
        ([3, 4], 0, 7, (), True),
        ([2, 0, 4], 1, 4, (2,), False),
        ([3, 4, 2], 3, 4, (2, 3), True),
        ([0, 0], 0, 0, (), True),
    ],
)
def test_actual_dense_experts_and_input_ad(
    sizes, start, rows, middle, bias, dtype, device
):
    source = _source()
    coefficients = torch.randn(len(sizes), 3, dtype=dtype, device=device)
    context = source.MOLEGlobals(coefficients, torch.tensor(sizes), start)
    reference = source.MOLE(3, 4, 5, context, bias).to(device=device, dtype=dtype)
    if reference.bias is not None:
        reference.bias.requires_grad_(False)
    target, report = from_reference(reference)
    plan = SegmentPartition.from_sizes(context.mole_sizes, start=start, rows=rows)
    x = torch.randn(rows, *middle, 4, dtype=dtype, device=device)
    if rows == 0:
        assert (
            reference(x).shape
            == target(x, coefficients, plan).shape
            == (*x.shape[:-1], 5)
        )
        return
    _check(
        reference,
        target,
        report,
        x,
        reference_call=lambda m, x: m(x).reshape(rows, 1, 1, -1),
        target_call=lambda m, x: m(x, coefficients, plan).reshape(rows, 1, 1, -1),
        input_representation_axes=tuple(range(1, x.ndim)),
    )
    assert report.complete


@pytest.mark.parity
@pytest.mark.parametrize("mode", ["softmax", "pnorm"])
def test_actual_router_norm_and_coefficient_ad(mode, dtype, device):
    source = _source()
    normalize = source.norm_str_to_fn(mode)
    native = ExpertCoefficientNorm(
        "softmax_floor" if mode == "softmax" else "absolute_l1"
    )
    x = torch.randn(2, 3, dtype=dtype, device=device).requires_grad_(True)
    a, b = normalize(x), native(x)
    _compare(a, b, "router coefficients", representation_axes=())
    ga = torch.autograd.grad(a.square().sum(), x, create_graph=True)[0]
    gb = torch.autograd.grad(b.square().sum(), x, create_graph=True)[0]
    _compare(ga, gb, "router gradient", representation_axes=())
    for _ in range(3):
        direction = torch.randn_like(x)
        ha = torch.autograd.grad((ga * direction).sum(), x, retain_graph=True)[0]
        hb = torch.autograd.grad((gb * direction).sum(), x, retain_graph=True)[0]
        _compare(ha, hb, "router HVP", second=True, representation_axes=())
    context = source.MOLEGlobals(a.detach(), torch.tensor([2, 3]), 0)
    reference = source.MOLE(3, 4, 5, context, True).to(device=device, dtype=dtype)
    target, report = from_reference(reference)
    plan = SegmentPartition.from_sizes(context.mole_sizes)
    features = torch.randn(5, 2, 4, dtype=dtype, device=device)

    def rc(m, logits):
        m.global_mole_tensors.expert_mixing_coefficients = normalize(logits)
        return m(features).reshape(5, 1, 1, -1)

    def tc(m, logits):
        return m(features, native(logits), plan).reshape(5, 1, 1, -1)

    _check(
        reference,
        target,
        report,
        x,
        reference_call=rc,
        target_call=tc,
        input_representation_axes=(),
    )


@pytest.mark.parity
@pytest.mark.parametrize("order,degree,chunk", [(1, 2, False), (2, 3, True)])
def test_actual_so2_experts_and_group_action(order, degree, chunk, dtype, device):
    source = _source()
    cls = _source("so2_layers").SO2_m_Conv
    reference = cls(order, 3, 4, degree, degree).to(device=device, dtype=dtype)
    context = source.MOLEGlobals(
        torch.randn(2, 3, dtype=dtype, device=device),
        torch.tensor([3, 4]),
        1 if chunk else 0,
    )
    reference.fc = source.MOLE(
        3, reference.fc.in_features, reference.fc.out_features, context, False
    ).to(device=device, dtype=dtype)
    count = degree - order + 1
    target, report = from_reference(reference)
    assert isinstance(target, ExpertSO2Linear)
    rows = 5 if chunk else 7
    plan = SegmentPartition.from_sizes(
        context.mole_sizes, start=context.ac_start_idx, rows=rows
    )
    x = torch.randn(rows, 2 * count, 1, 3, dtype=dtype, device=device)

    def rc(m, value):
        result = m(value[:, :, 0].reshape(rows, 2, count * 3))
        return torch.cat(result, dim=1)[:, :, None]

    def tc(m, value):
        return m(value[:, :, 0], context.expert_mixing_coefficients, plan)[:, :, None]

    _check(reference, target, report, x, reference_call=rc, target_call=tc)
    rotated = symmetry.rotate_so2(x[:, :, 0], target.linear.irreps_in)
    _compare(
        target(rotated, context.expert_mixing_coefficients, plan),
        symmetry.rotate_so2(
            target(x[:, :, 0], context.expert_mixing_coefficients, plan),
            target.linear.irreps_out,
        ),
        "expert SO2 action",
        representation_axes=(-2,),
    )


@pytest.mark.parity
@pytest.mark.parametrize(
    "mismatch", ["extra_input_frequency", "flat_input", "flat_output"]
)
@pytest.mark.parametrize("frozen", [False, True])
def test_so2_expert_conversion_rejects_storage_mismatch_atomically(
    mismatch, frozen, dtype, device
):
    source = _source()
    reference = _source("so2_layers").SO2_m_Conv(1, 1, 1, 2, 2)
    context = source.MOLEGlobals(
        torch.randn(2, 3, dtype=dtype, device=device), torch.tensor([2, 3])
    )
    reference.fc = source.MOLE(3, 2, 4, context, False)
    reference = reference.to(dtype=dtype, device=device).requires_grad_(not frozen)
    irreps = SO2RealIrreps([(2, 1)])
    input_spec = output_spec = ChanneledIrreps(irreps, 1)
    if mismatch == "extra_input_frequency":
        input_spec = ChanneledIrreps(SO2RealIrreps([(1, 0), (2, 1)]), 1)
    elif mismatch == "flat_input":
        input_spec = irreps
    else:
        output_spec = irreps
    target = (
        ExpertSO2Linear(input_spec, output_spec, 3)
        .to(dtype=dtype, device=device)
        .requires_grad_(not frozen)
    )
    assert target.expert_weights.numel() == reference.fc.weights.numel()
    source_before = copy.deepcopy(reference.state_dict())
    target_before = copy.deepcopy(target.state_dict())
    with pytest.raises(ConversionError, match="parameterization differs") as caught:
        convert_expert_weights(reference, target)
    assert caught.value.report.unsupported
    for module, before in ((reference, source_before), (target, target_before)):
        assert all(
            torch.equal(value, before[name])
            for name, value in module.state_dict().items()
        )


@pytest.mark.parity
def test_explicit_merge_preserves_system_dtype_and_state(dtype, device):
    source = _source()
    context = source.MOLEGlobals(
        torch.randn(2, 3, dtype=dtype, device=device), torch.tensor([2, 3])
    )
    reference = source.MOLE(3, 4, 5, context, True).to(device=device, dtype=dtype)
    reference.weights.requires_grad_(False)
    target, report = from_reference(reference)
    snapshot = copy.deepcopy(target.state_dict())
    layer = target.merged_linear_layer(context.expert_mixing_coefficients, system=1)
    assert layer.weight.dtype == dtype and layer.weight.device == target.weights.device
    assert not layer.weight.requires_grad
    x = torch.randn(3, 4, dtype=dtype, device=device, requires_grad=True)
    context.ac_start_idx = 2
    a, b = reference(x), layer(x)
    _compare(a, b, "selected-system merge", representation_axes=())
    ga = torch.autograd.grad(a.square().sum(), x, create_graph=True)[0]
    gb = torch.autograd.grad(b.square().sum(), x, create_graph=True)[0]
    _compare(ga, gb, "merge input gradient", representation_axes=())
    for _ in range(3):
        direction = torch.randn_like(x)
        _compare(
            torch.autograd.grad((ga * direction).sum(), x, retain_graph=True)[0],
            torch.autograd.grad((gb * direction).sum(), x, retain_graph=True)[0],
            "merge input HVP",
            second=True,
            representation_axes=(),
        )
    assert all(torch.equal(snapshot[k], v) for k, v in target.state_dict().items())
    with pytest.raises(ValueError):
        target.merged_linear_layer(context.expert_mixing_coefficients, system=2)
    target.execution = "matmul"
    with pytest.raises(ConversionError, match="execution"):
        convert_expert_weights(reference, target)


@pytest.mark.parity
@pytest.mark.compile
@pytest.mark.cuda
def test_expert_inductor(dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    target = ExpertLinear(3, 4, 5, dtype=dtype, device="cuda")
    plan = SegmentPartition.from_sizes([2, 0, 3], start=1, rows=3)
    x = torch.randn(3, 2, 4, dtype=dtype, device="cuda", requires_grad=True)
    coefficients = torch.randn(3, 3, dtype=dtype, device="cuda", requires_grad=True)

    def compute(value, c):
        return target(value, c, plan)

    torch._dynamo.reset()
    from torch._dynamo.utils import counters

    before = counters["stats"]["unique_graphs"]
    a = compute(x, coefficients)
    b = torch.compile(compute, fullgraph=True)(x, coefficients)
    assert counters["stats"]["unique_graphs"] > before
    _compare(a, b, "compiled expert linear", representation_axes=())
    variables = (x, coefficients, *target.parameters())
    ga = torch.autograd.grad(a.square().sum(), variables)
    gb = torch.autograd.grad(b.square().sum(), variables)
    for left, right in zip(ga, gb):
        _compare(
            left,
            right,
            "compiled expert derivative",
            representation_axes=tuple(range(left.ndim)),
        )


@pytest.mark.parity
def test_dgl_storage_and_input_first_contract(dtype, device):
    source = _source()
    context = source.MOLEGlobals(
        torch.randn(2, 3, dtype=dtype, device=device), torch.tensor([2, 3])
    )
    reference = source.MOLEDGL(3, 4, 5, context, True).to(device=device, dtype=dtype)
    target, report = from_reference(reference)
    assert target.execution == "matmul" and report.complete
    x = torch.randn(5, 2, 4, dtype=dtype, device=device)
    mixed = torch.einsum(
        "eoi,be->bio", reference.weights, context.expert_mixing_coefficients
    )
    expected = torch.cat((x[:2] @ mixed[0], x[2:] @ mixed[1]), 0) + reference.bias
    actual = target(
        x,
        context.expert_mixing_coefficients,
        SegmentPartition.from_sizes(context.mole_sizes),
    )
    _compare(
        expected, actual, "DGL declared storage/matmul contract", representation_axes=()
    )


@pytest.mark.parity
def test_actual_dgl_backend_when_available(dtype, device):
    source = _source()
    if not source.fairchem_cpp_found:
        pytest.skip(
            "Original Source MOLEDGL needs unavailable fairchem_cpp; no fake backend"
        )
    context = source.MOLEGlobals(
        torch.randn(2, 3, dtype=dtype, device=device), torch.tensor([2, 3])
    )
    reference = source.MOLEDGL(3, 4, 5, context, True).to(device=device, dtype=dtype)
    target, report = from_reference(reference)
    x = torch.randn(5, 2, 4, dtype=dtype, device=device)
    plan = SegmentPartition.from_sizes(context.mole_sizes)
    _check(
        reference,
        target,
        report,
        x,
        reference_call=lambda m, v: m(v).reshape(5, 1, 1, -1),
        target_call=lambda m, v: m(v, context.expert_mixing_coefficients, plan).reshape(
            5, 1, 1, -1
        ),
        input_representation_axes=(1, 2),
    )
