"""Explicit flat/channel storage and actual unsorted reference block maps.

Group actions affect representation components; copies, channels, focus and
independent segment axes do not transform. Mul_ir source blocks carry the
correspondingly permuted representation action. For transported covectors the
scalar objective is invariant; input gradients/HVPs are dual vectors. Parameter
coordinates are invariant and conversion derivatives use actual source weights.
Every numeric comparison preserves representation axes and uses mean/L2 plus
worst-vector L2. Index maps and view restoration are also checked exactly.
"""

import copy
from unittest.mock import patch

import pytest
import torch

from equitorch.irreps import Irrep, Irreps, ChanneledIrreps, IrrepsOrderPlan
from equitorch.irreps.layout import IrrepsReshape, TransposeIrrepsLayout
from equitorch.tests.utils.metrics import _compare, _record_metrics, _METRICS  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.contract
@pytest.mark.parametrize("storage", ["ir_mul", "mul_ir"])
def test_raw_repeated_blocks_preserve_copy_provenance(storage):
    # Unsorted blocks, a non-adjacent repeated vector, both scalar parities and
    # a zero-multiplicity block. The raw input must never be canonicalized first.
    raw = [
        (2, Irrep(2, 1)),
        (1, Irrep(0, -1)),
        (2, Irrep(1, -1)),
        (3, Irrep(0, 1)),
        (1, Irrep(1, -1)),
        (0, Irrep(3, 1)),
    ]
    plan = IrrepsOrderPlan(raw, storage=storage)
    assert plan.blocks == tuple(raw)
    assert plan.copy_ranges == ((0, 2), (0, 1), (0, 2), (0, 3), (2, 3), (0, 0))
    assert plan.source_block_slices == ((0, 10), (10, 11), (11, 17), (17, 20), (20, 23), (23, 23))
    assert plan.source_copy_slices == ((0, 2), (2, 3), (3, 5), (5, 8), (8, 9), (9, 9))
    counts, expected = {}, []
    for mul, ir in raw:
        offset = counts.get((ir.l, ir.p), 0)
        pairs = (
            [(m, c) for m in range(ir.dim) for c in range(mul)]
            if storage == "ir_mul"
            else [(m, c) for c in range(mul) for m in range(ir.dim)]
        )
        expected.extend((ir.l, ir.p, m, offset + c) for m, c in pairs)
        counts[(ir.l, ir.p)] = offset + mul
    assert plan.source_coordinates == tuple(expected)
    assert tuple(expected[i] for i in plan.to_canonical) == plan.canonical_coordinates
    assert tuple(plan.to_canonical[i] for i in plan.from_canonical) == tuple(
        range(len(expected))
    )
    assert plan.canonical_irreps == Irreps("3x0e+1x0o+3x1o+2x2e")


@pytest.mark.contract
@pytest.mark.parametrize("channels", [1, 3])
def test_cached_transpose_and_declared_reshape(channels, dtype, device):
    torch.manual_seed(187)
    base = Irreps("2x0e+1x0o+3x1o+1x2e")
    true = Irreps([(mul * channels, ir) for mul, ir in base])
    reshape = IrrepsReshape(ChanneledIrreps(base, channels))
    transpose = TransposeIrrepsLayout(true, device=device)
    x = torch.randn(
        2, 4, base.dim, channels, dtype=dtype, device=device, requires_grad=True
    )
    flat = reshape.to_flat(x)
    assert flat.shape == (2, 4, true.dim)
    assert flat.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()
    assert torch.equal(reshape.to_channels(flat), x)
    expected, offset = [], 0
    for mul, ir in base:
        block = x[..., offset : offset + mul * ir.dim, :].reshape(
            2, 4, ir.dim, mul * channels
        )
        expected.append(block.transpose(-1, -2).flatten(-2))
        offset += mul * ir.dim
    expected = torch.cat(expected, -1)
    pointers = (
        transpose.to_source_index.data_ptr(),
        transpose.to_canonical_index.data_ptr(),
    )
    # No constructor in either direction: these cached indices must survive
    # repeated calls, module moves and stateless checkpoint reconstruction.
    with (
        patch("torch.tensor", side_effect=AssertionError("runtime index construction")),
        patch(
            "torch.arange", side_effect=AssertionError("runtime inverse construction")
        ),
    ):
        actual = transpose(flat)
        assert torch.equal(actual, expected)
        assert torch.equal(transpose.mul_ir_to_ir_mul(actual), flat)
        transpose(flat)
    assert pointers == (
        transpose.to_source_index.data_ptr(),
        transpose.to_canonical_index.data_ptr(),
    )
    ga = torch.autograd.grad(actual.sin().sum(), x, create_graph=True)[0]
    gb = torch.autograd.grad(expected.sin().sum(), x, create_graph=True)[0]
    _compare(ga, gb, "layout gradient", representation_axes=(-2,))
    for _ in range(3):
        v = torch.randn_like(x)
        ha = torch.autograd.grad((ga * v).sum(), x, retain_graph=True)[0]
        hb = torch.autograd.grad((gb * v).sum(), x, retain_graph=True)[0]
        assert ha.norm() > 1
        _compare(ha, hb, "layout HVP", second=True, representation_axes=(-2,))
    assert not transpose.state_dict()
    reloaded = TransposeIrrepsLayout(true).to(device=device, dtype=dtype)
    reloaded.load_state_dict(transpose.state_dict())
    assert torch.equal(copy.deepcopy(reloaded)(flat), actual)
    assert reloaded.to_source_index.dtype == torch.int64
    # Non-contiguous input axes and empty leading batches are declared storage,
    # not historical layout fallbacks. Shape remains checked in both directions.
    noncontiguous = x.transpose(0, 1)
    assert torch.equal(
        reshape.to_channels(reshape.to_flat(noncontiguous)), noncontiguous
    )
    assert transpose(torch.empty(0, true.dim, device=device)).shape == (0, true.dim)
    assert reshape.to_channels(torch.empty(0, true.dim, device=device)).shape == (
        0,
        base.dim,
        channels,
    )


@pytest.mark.contract
def test_actual_unsorted_e3nn_linear_conversion(dtype, device):
    from e3nn import o3
    from equitorch import PerIrrepLinear
    from equitorch.convert.modules.linear import LinearConversionPlan
    from equitorch.convert.base.session import ConversionSession
    from equitorch.convert.base.verification import parameter_gradient_check
    from equitorch.tests.utils.equiformer_v3 import default_dtype

    torch.manual_seed(409)
    with default_dtype(dtype):
        source = o3.Linear(
            "2x2e+1x0e+2x1o+1x2e", "1x1o+2x2e+1x0e+1x1o", biases=False
        ).to(device)
        input_plan = IrrepsOrderPlan(source.irreps_in, storage="mul_ir")
        output_plan = IrrepsOrderPlan(source.irreps_out, storage="mul_ir")
        native = PerIrrepLinear(
            input_plan.canonical_irreps,
            output_plan.canonical_irreps,
            bias=False,
            channel_normalize=True,
        ).to(device)
    weights = LinearConversionPlan(source, native)
    assert weights.input_order.blocks == input_plan.blocks
    session = ConversionSession(source, native)
    session.add(
        "weight",
        "weights",
        operation="actual unsorted/repeated linear paths",
        transform=weights,
    )
    conversion = session.finish(
        source_constant=lambda _: "declared empty/fixed state",
        target_constant=lambda _: "fixed state",
    )
    into_source = torch.tensor(input_plan.from_canonical, device=device)
    into_native = torch.tensor(output_plan.to_canonical, device=device)

    def source_call(module, x):
        return module(x.index_select(-1, into_source)).index_select(-1, into_native)

    x = torch.randn(
        5, input_plan.layout.dim, dtype=dtype, device=device, requires_grad=True
    )
    a, b = source_call(source, x), native(x)
    _compare(a, b, "actual unsorted source linear", representation_axes=(-1,))
    covector = torch.randn_like(a)

    def objective(y):
        return (y * covector).sum().sin() + 0.3 * y.square().sum()

    ga = torch.autograd.grad(objective(a), x, create_graph=True)[0]
    gb = torch.autograd.grad(objective(b), x, create_graph=True)[0]
    _compare(ga, gb, "unsorted source input gradient", representation_axes=(-1,))
    for _ in range(3):
        v = torch.randn_like(x)
        ha = torch.autograd.grad((ga * v).sum(), x, retain_graph=True)[0]
        hb = torch.autograd.grad((gb * v).sum(), x, retain_graph=True)[0]
        assert ha.norm() > 1
        _compare(
            ha, hb, "unsorted source input HVP", second=True, representation_axes=(-1,)
        )
    metrics = parameter_gradient_check(
        conversion,
        source,
        native,
        variable=x,
        parameter_hvp_projections=3,
        reference_objective=lambda m, v: objective(source_call(m, v)),
        target_objective=lambda m, v: objective(m(v)),
    )()
    assert any(name.startswith("input_parameter_mixed/") for name in metrics)
    _METRICS.extend(
        dict(
            name=name,
            dtype=str(dtype),
            worst_l2=v.worst_l2,
            reference_norm=v.reference_norm,
        )
        for name, v in metrics.items()
    )


@pytest.mark.contract
def test_segmented_transpose_does_not_merge_independent_layers(dtype, device):
    segments = [Irreps("2x0e+3x1o"), Irreps("1x0e+2x1o+1x2e")]
    plan = TransposeIrrepsLayout.from_segments(segments, device=device)
    x = torch.randn(3, sum(ir.dim for ir in segments), dtype=dtype, device=device)
    pieces, offset = [], 0
    for ir in segments:
        pieces.append(
            TransposeIrrepsLayout(ir, device=device)(x[:, offset : offset + ir.dim])
        )
        offset += ir.dim
    assert torch.equal(plan(x), torch.cat(pieces, -1))
    assert torch.equal(plan.mul_ir_to_ir_mul(plan(x)), x)


@pytest.mark.contract
@pytest.mark.parametrize("parity", [False, True])
def test_reshape_transpose_group_action_and_covariant_derivatives(
    parity, dtype, device
):
    torch.manual_seed(871)
    base = Irreps("2x0e+1x0o+2x1o+1x2e" if parity else "2x0+2x1+1x2")
    channels = 3
    true = Irreps([(mul * channels, ir) for mul, ir in base])
    reshape = IrrepsReshape((base, channels))
    transpose = TransposeIrrepsLayout(true, device=device)
    x = torch.randn(4, base.dim, channels, dtype=dtype, device=device)
    covector, tangent = torch.randn_like(x), torch.randn_like(x)
    def rotate(v):
        return symmetry.rotate_features(v, base, improper=parity)

    def evaluate(value, probe, direction):
        value = value.detach().requires_grad_(True)
        source = transpose(reshape.to_flat(value))
        source_probe = transpose(reshape.to_flat(probe))
        # Transport the probe with the feature representation. Both pairings
        # and the squared norm are invariant under the orthogonal group action.
        loss = (source * source_probe).sum().sin() + 0.3 * source.square().sum()
        g = torch.autograd.grad(loss, value, create_graph=True)[0]
        h = torch.autograd.grad((g * direction).sum(), value)[0]
        return reshape.to_channels(transpose.mul_ir_to_ir_mul(source)), g, h

    ordinary = evaluate(x, covector, tangent)
    moved = evaluate(rotate(x), rotate(covector), rotate(tangent))
    for name, a, b in zip(("feature", "gradient", "HVP"), ordinary, moved):
        _compare(
            rotate(a),
            b,
            "layout group " + name,
            second=name == "HVP",
            representation_axes=(-2,),
        )


@pytest.mark.contract
@pytest.mark.compile
def test_compiled_layout_materialized_gradient_hessian_and_export(dtype, device):
    torch.manual_seed(411)
    plan = TransposeIrrepsLayout.from_segments(
        ["2x1o+3x2e", "1x0e+2x1o"], device=device
    )
    x = torch.randn(3, plan.dim, dtype=dtype, device=device)
    direction = torch.randn_like(x)

    def bundle(value, tangent):
        def objective(v):
            return plan(v).sin().sum()

        gradient = torch.func.grad(objective)
        return (
            plan(value),
            gradient(value),
            torch.func.jvp(gradient, (value,), (tangent,))[1],
        )

    expected = bundle(x, direction)
    actual = torch.compile(bundle, fullgraph=True)(x, direction)
    for name, a, b in zip(("forward", "gradient", "HVP"), expected, actual):
        assert a.norm() > 1
        _compare(
            a,
            b,
            "compiled layout " + name,
            second=name == "HVP",
            representation_axes=(-1,),
        )
    exported = torch.export.export(plan, (x,)).module()
    assert torch.equal(exported(x), plan(x))


@pytest.mark.contract
def test_explicit_layout_contracts_and_zero_dimensions():
    with pytest.raises(TypeError, match="explicitly declared"):
        IrrepsReshape("4x0e+4x1o")
    reshape = IrrepsReshape((Irreps("2x0e+3x1o"), 2))
    with pytest.raises(ValueError, match="flat representation"):
        reshape(torch.zeros(3, 2))
    with pytest.raises(ValueError, match="trailing shape"):
        reshape.to_flat(torch.zeros(3, 2, 11))
    with pytest.raises(TypeError, match="ordered block pairs"):
        IrrepsOrderPlan("1x1o+1x0e")
    with pytest.raises(ValueError, match="storage"):
        IrrepsOrderPlan([], storage="inferred")
    empty = IrrepsReshape((Irreps([]), 3))
    assert empty.to_channels(torch.empty(2, 0)).shape == (2, 0, 3)
    assert empty.to_flat(torch.empty(0, 0, 3)).shape == (0, 0)
    assert TransposeIrrepsLayout(Irreps([]))(torch.empty(2, 0)).shape == (2, 0)
