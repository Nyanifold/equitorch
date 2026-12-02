"""Source comparisons for shared copy routes, arbitrary-irrep RMS and sparse TP.

Representation components transform under their declared O(3)/SO(3) actions;
copy/channel/focus axes, scalar path weights and parameter coordinates are
invariant. For squared invariant losses, input gradients and HVPs transform as
features. Source comparisons use exact coordinate gathers and representation L2.
"""

import importlib
import pytest
import torch

from equitorch import Irreps, ChanneledIrreps, TensorProduct
from equitorch.irreps import CopyRoute
from equitorch.nn import IrrepsRoute, IrrepsRMSNorm
from equitorch.convert.models.ggnn_v2 import _norm, _feature_order
from equitorch.convert.base.session import ConversionSession
from equitorch.convert.base.verification import compare_tensor, parameter_gradient_check
from equitorch.tests.utils.ggnn import import_reference_equflash_v2
from equitorch.tests.utils import symmetry
from equitorch.tests.utils.allegro import default_dtype

dtype = symmetry.dtype
device = symmetry.device


def _compare(a, b, name="shared component", second=False):
    return compare_tensor(
        a,
        b,
        representation_axes=(-2,) if a.ndim >= 3 else (-1,),
        atol=(1e-8 if second else 1e-10)
        if a.dtype == torch.float64
        else (1e-4 if second else 1e-5),
        rtol=(1e-6 if second else 1e-8)
        if a.dtype == torch.float64
        else (1e-3 if second else 1e-4),
        name=name,
    )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("center,affine", [(True, True), (False, True), (False, False)])
def test_original_arbitrary_irreps_norm_with_actual_statistic_conversion(
    center, affine, dtype, device
):
    import_reference_equflash_v2()
    from e3nn.o3 import Irreps as SourceIrreps

    original = importlib.import_module(
        "GGNN.model.EquFlashV2.nn.normalization"
    ).EquivariantRMSNormArraySphericalHarmonicsV2
    specification = SourceIrreps("4x0o+3x0e+2x1o+5x2e")
    with default_dtype(dtype):
        source = original(specification, centering=center, affine=affine).to(device)
        target = IrrepsRMSNorm(
            Irreps(str(specification)), center_scalar=center, affine=affine
        ).to(device)
    if affine:
        with torch.no_grad():
            source.affine_weight.uniform_(0.4, 1.2)
            if center:
                source.affine_bias.uniform_(0.1, 0.3)
    session = ConversionSession(source, target)
    _norm(session, source, target)
    report = session.finish(
        source_constant=lambda name: (
            "Actual scalar positions" if name == "affine_bias_idx" else None
        ),
        target_constant=lambda _: None,
    )
    assert report.complete
    order = _feature_order(specification, target.layout.irreps)
    x = torch.randn(4, specification.dim, dtype=dtype, device=device)

    def source_call(model, value):
        return model(value).index_select(-1, torch.tensor(order, device=device))

    def target_call(model, value):
        return model(value.index_select(-1, torch.tensor(order, device=device)))

    _compare(source_call(source, x), target_call(target, x), "mixed parity norm")
    checker = parameter_gradient_check(
        report,
        source,
        target,
        reference_objective=lambda model, v: source_call(model, v).square().sum(),
        target_objective=lambda model, v: target_call(model, v).square().sum(),
        variable=x,
    )
    assert checker()
    actual = x.detach().requires_grad_(True)
    expected = x.detach().requires_grad_(True)
    tangent = torch.randn_like(x)
    gs = torch.autograd.grad(
        source_call(source, expected).square().sum(), expected, create_graph=True
    )[0]
    gt = torch.autograd.grad(
        target_call(target, actual).square().sum(), actual, create_graph=True
    )[0]
    _compare(gs, gt, "norm input gradient")
    _compare(
        torch.autograd.grad((gs * tangent).sum(), expected)[0],
        torch.autograd.grad((gt * tangent).sum(), actual)[0],
        "norm input HVP",
        second=True,
    )
    # 0o means are not centered, and scalar-only centering commutes with O(3).
    canonical = x.index_select(-1, torch.tensor(order, device=device)).unsqueeze(-1)
    rotated = symmetry.rotate_features(canonical, target.layout.irreps, improper=True)
    _compare(
        target(rotated.squeeze(-1)).unsqueeze(-1),
        symmetry.rotate_features(
            target(canonical.squeeze(-1)).unsqueeze(-1),
            target.layout.irreps,
            improper=True,
        ),
        "arbitrary norm O(3)",
    )


@pytest.mark.model
@pytest.mark.parity
def test_copy_routes_focus_axes_and_group_hessians(dtype, device):
    first = Irreps("2x0e+3x1o+2x2e")
    last = Irreps("1x0e+2x1o+4x2e+1x3o")

    def label(degree, parity):
        return next(ir for _, ir in first if ir.l == degree and ir.p == parity)

    routes = [
        CopyRoute(label(0, 1), 0, 0, 0.5),
        CopyRoute(label(0, 1), 1, 0, -1.3),
        CopyRoute(label(1, -1), 2, 0, 2),
        CopyRoute(label(1, -1), 0, 1),
        CopyRoute(label(2, 1), 0, 1, -0.2),
    ]
    core = IrrepsRoute(ChanneledIrreps(first, 3), ChanneledIrreps(last, 3), routes).to(
        device=device, dtype=dtype
    )
    assert not tuple(core.parameters())
    x = torch.randn(2, 4, first.dim, 3, dtype=dtype, device=device)
    tangent = torch.randn_like(x)

    def rotate(value, irreps):
        return symmetry.rotate_features(
            value.flatten(0, 1), irreps, improper=True
        ).unflatten(0, (2, 4))

    def evaluate(value, direction):
        value = value.detach().requires_grad_(True)
        out = core(value)
        gradient = torch.autograd.grad(out.square().sum(), value, create_graph=True)[0]
        hessian = torch.autograd.grad((gradient * direction).sum(), value)[0]
        return out, gradient, hessian

    base = evaluate(x, tangent)
    moved = evaluate(rotate(x, first), rotate(tangent, first))
    for a, b, ir in zip(moved, base, [last, first, first]):
        _compare(a, rotate(b, ir), "fixed copy route O(3)", second=True)
    assert torch.equal(base[0][..., -7:, :], torch.zeros_like(base[0][..., -7:, :]))
    torch.testing.assert_close(core(x), torch.stack([core(row) for row in x]))


@pytest.mark.model
@pytest.mark.parity
def test_explicit_copy_paths_preserve_diagonal_parameter_freedom(dtype, device):
    from e3nn import o3
    from equitorch.irreps.layout import TransposeIrrepsLayout

    node = ChanneledIrreps(Irreps("2x2e"), 3)
    output = ChanneledIrreps(Irreps("2x1o"), 3)
    with default_dtype(dtype):
        core = TensorProduct(
            node,
            Irreps("1x1o"),
            output,
            mode="u1u",
            internal_weights=False,
            copy_paths=[(0, 0, 0), (1, 0, 1)],
        ).to(device)
        original = o3.TensorProduct(
            "6x2e",
            "1x1o",
            "6x1o",
            [(0, 0, 0, "uvu", True)],
            internal_weights=False,
            shared_weights=False,
        ).to(device)
    assert core.weight_numel == original.weight_numel == 6
    assert core.weight_paths == ((0, 0, 0), (1, 0, 1))
    layout = TransposeIrrepsLayout(Irreps("6x2e"), device=device)
    out_layout = TransposeIrrepsLayout(Irreps("6x1o"), device=device)
    x = torch.randn(4, 10, 3, dtype=dtype, device=device, requires_grad=True)
    scalar = torch.randn(4, 3, dtype=dtype, device=device, requires_grad=True)
    w = torch.randn(4, 2, 3, dtype=dtype, device=device, requires_grad=True)
    a = out_layout.mul_ir_to_ir_mul(
        original(layout.ir_mul_to_mul_ir(x.flatten(-2)), scalar, w.flatten(-2))
    ).unflatten(-1, (6, 3))
    b = core(x, scalar, w.transpose(-1, -2))
    _compare(a, b, "constrained sparse u1u")
    variables = (x, scalar, w)
    gs = torch.autograd.grad(a.square().sum(), variables, create_graph=True)
    gt = torch.autograd.grad(b.square().sum(), variables, create_graph=True)
    direction = [torch.randn_like(value) for value in variables]
    hs = torch.autograd.grad(
        sum((g * v).sum() for g, v in zip(gs, direction)), variables
    )
    ht = torch.autograd.grad(
        sum((g * v).sum() for g, v in zip(gt, direction)), variables
    )
    for a, b in zip(gs, gt):
        _compare(a, b, "constrained sparse gradient")
    for a, b in zip(hs, ht):
        _compare(a, b, "constrained sparse joint HVP", second=True)


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "paths",
    [[(0, 0, 0), (0, 0, 0)], [(4, 0, 0)], [(True, 0, 0)], [(0, 0)], [(0, 1, 0)]],
)
def test_invalid_explicit_copy_paths_reject_before_execution(paths):
    with pytest.raises(ValueError):
        TensorProduct(
            ChanneledIrreps(Irreps("2x1o"), 3),
            Irreps("1x0e"),
            ChanneledIrreps(Irreps("2x1o"), 3),
            mode="u1u",
            copy_paths=paths,
        )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "specification", ["3x0o+3x0e+3x1o+3x1e+3x2o+3x2e", "3x0o+3x1o+3x2e"]
)
def test_original_gate_odd_features_use_only_even_independent_gates(
    specification, dtype, device
):
    from equitorch.convert.models.ggnn_v2 import _nonlinear
    from equitorch.nn.models.ggnn.v2 import nonlinearity

    import_reference_equflash_v2()
    original = importlib.import_module("GGNN.model.EquFlashV2.nn.nonlinears").Gate
    with default_dtype(dtype):
        source = original(specification).to(device)
        target = nonlinearity("gate", specification, {}).to(device)
    orders, _ = _nonlinear(source, target)
    perm = list(_feature_order(source.irreps_in, target.irreps_in))
    even = next(
        block for block in target.input_layout.blocks if str(block.irrep) == "0e"
    )
    if "0e" in orders:
        initial = perm[even.start : even.stop]
        perm[even.start : even.stop] = [initial[i] for i in orders["0e"]]
    inverse = torch.argsort(torch.tensor(perm, device=device))
    out = _feature_order(source.irreps_out, target.irreps_out)
    x = torch.randn(4, target.irreps_in.dim, dtype=dtype, device=device)

    def source_call(value):
        return source(value.index_select(-1, inverse)).index_select(
            -1, torch.tensor(out, device=device)
        )

    a = x.detach().requires_grad_(True)
    b = x.detach().requires_grad_(True)
    expected = source_call(a)
    actual = target(b)
    _compare(expected, actual, "actual odd feature Gate")
    ga = torch.autograd.grad(expected.square().sum(), a, create_graph=True)[0]
    gb = torch.autograd.grad(actual.square().sum(), b, create_graph=True)[0]
    _compare(ga, gb, "Gate input gradient")
    tangent = torch.randn_like(x)
    _compare(
        torch.autograd.grad((ga * tangent).sum(), a)[0],
        torch.autograd.grad((gb * tangent).sum(), b)[0],
        "Gate input HVP",
        second=True,
    )
    rotated = symmetry.rotate_features(x, target.irreps_in, improper=True)
    _compare(
        target(rotated),
        symmetry.rotate_features(target(x), target.irreps_out, improper=True),
        "odd feature Gate O(3)",
    )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("mode", ["uuu", "u1u", "uu1"])
def test_weighted_tp_empty_batch_retains_gradient_and_hessian(mode, dtype, device):
    from equitorch.tests.utils.allegro import default_dtype

    node = ChanneledIrreps(Irreps("1x0e+1x1o+1x2e"), 3)
    with default_dtype(dtype):
        core = TensorProduct(
            node,
            Irreps("1x0e+1x1o+1x2e") if mode == "u1u" else node,
            Irreps("1x0e+1x1o+1x2e") if mode == "uu1" else node,
            mode=mode,
            internal_weights=False,
        ).to(device)
    x = torch.empty(0, 9, 3, dtype=dtype, device=device, requires_grad=True)
    y = (
        torch.empty(0, 9, dtype=dtype, device=device, requires_grad=True)
        if mode == "u1u"
        else torch.empty_like(x, requires_grad=True)
    )
    weights = torch.randn(
        3, len(core.plan.copy_paths), dtype=dtype, device=device, requires_grad=True
    )
    output = core(x, y, weights)
    assert output.shape == ((0, 9) if mode == "uu1" else (0, 9, 3))
    gradients = torch.autograd.grad(
        output.square().sum(), (x, y, weights), create_graph=True
    )
    second = torch.autograd.grad(
        sum(value.sum() for value in gradients), (x, y, weights)
    )
    assert all(
        not value.numel() or value.norm() == 0 for value in (*gradients, *second)
    )


@pytest.mark.model
@pytest.mark.parity
def test_original_nonuniform_full_conv_layout_has_an_explicit_witness(record_property):
    import_reference_equflash_v2()
    from e3nn.o3 import Irreps as SourceIrreps
    from equitorch.nn.models.ggnn.v2 import FullConv
    from equitorch.convert.modules.tensor_product import PolynomialTPConversionPlan

    original = importlib.import_module("GGNN.model.EquFlashV2.nn.convolution").FullConv
    torch.manual_seed(471)
    with default_dtype(torch.float64):
        source = original(
            SourceIrreps("3x0e+6x1o"),
            SourceIrreps("1x0e+1x1o"),
            SourceIrreps("3x0e+3x1o"),
            [5],
            4,
        )
        target = FullConv("3x0e+6x1o", "1x0e+1x1o", "3x0e+3x1o", [5], 4)
    with pytest.raises(ValueError, match="inconsistent|CG labels"):
        PolynomialTPConversionPlan(
            source.convolution._polynomial_orig,
            source.irreps_in,
            source.irreps_filter,
            source.irreps_out,
            target.messages,
        )
    x = torch.randn(4, 21, dtype=torch.float64)
    attr = torch.randn(7, 4, dtype=torch.float64)
    radial = torch.randn(7, 4, dtype=torch.float64)
    edges = torch.tensor([[0, 1, 2, 3, 0, 1, 2], [1, 2, 3, 0, 2, 3, 0]])
    first = source(x, edges, radial, attr)
    moved = source(
        symmetry.rotate_features(x, Irreps(str(source.irreps_in))),
        edges,
        radial,
        symmetry.rotate_features(attr, Irreps(str(source.irreps_filter))),
    )
    expected = symmetry.rotate_features(first, Irreps(str(source.irreps_out)))
    error = torch.linalg.vector_norm(moved - expected, dim=-1).max().item()
    assert error > 1e-6
    record_property("source_layout_witness_l2", error)


@pytest.mark.model
@pytest.mark.parity
def test_multiple_attribute_copies_original_descriptor_and_conversion(dtype, device):
    import cuequivariance as cue
    import cuequivariance_torch as cuet
    from equitorch.nn.models.ggnn.v2 import FullConv
    from equitorch.convert.modules.tensor_product import PolynomialTPConversionPlan

    first = cue.Irreps("O3", "3x0e+3x1o+3x2e")
    second = cue.Irreps("O3", "2x0e+2x1o")
    kept = cue.Irreps("O3", "3x0e+3x1o+3x2e")
    with default_dtype(dtype):
        original = cue.descriptors.channelwise_tensor_product(
            first, second, kept, simplify_irreps3=True
        )
        source = cuet.SegmentedPolynomial(
            original.polynomial, method="naive", math_dtype=dtype
        ).to(device)
        target = FullConv(str(first), str(second), str(kept), [5], 4).to(device)
    plan = PolynomialTPConversionPlan(
        original.polynomial, first, second, original.outputs[0].irreps, target.messages
    )
    N, E = 4, 7
    x = torch.randn(N, first.dim, dtype=dtype, device=device, requires_grad=True)
    attr = torch.randn(E, second.dim, dtype=dtype, device=device, requires_grad=True)
    weight = (
        torch.randn(
            E, original.inputs[0].dim, dtype=dtype, device=device, requires_grad=True
        )
        * 0.2
    )
    send = torch.tensor([1, 2, 3, 0, 2, 3, 0], device=device)
    expected = source([weight, x[send], attr])[0]
    actual = target.messages.edge_messages(x, attr, plan(weight), edge_src=send)
    pieces = []
    offset = 0
    for mul, ir in original.outputs[0].irreps:
        block = actual[:, offset : offset + mul * ir.dim].unflatten(-1, (ir.dim, mul))
        inverse = torch.argsort(
            torch.tensor(plan.output_copy_order[str(ir)], device=device)
        )
        pieces.append(block.index_select(-1, inverse).flatten(-2))
        offset += mul * ir.dim
    actual = torch.cat(pieces, dim=-1)
    _compare(expected, actual, "multiple attribute copies actual descriptor")
    variables = (x, attr, weight)
    gs = torch.autograd.grad(expected.square().sum(), variables, create_graph=True)
    gt = torch.autograd.grad(actual.square().sum(), variables, create_graph=True)
    direction = [torch.randn_like(value) for value in variables]
    hs = torch.autograd.grad(
        sum((a * b).sum() for a, b in zip(gs, direction)), variables
    )
    ht = torch.autograd.grad(
        sum((a * b).sum() for a, b in zip(gt, direction)), variables
    )
    for a, b in zip(gs, gt):
        _compare(a, b, "attribute-copy gradient")
    for a, b in zip(hs, ht):
        _compare(a, b, "attribute-copy HVP", second=True)


@pytest.mark.model
@pytest.mark.parity
def test_nonuniform_full_conv_valid_storage_parameter_maps(dtype, device):
    import_reference_equflash_v2()
    from e3nn.o3 import Irreps as SourceIrreps
    from equitorch.nn.models.ggnn.v2 import FullConv
    from equitorch.convert.modules.tensor_product import PolynomialTPConversionPlan

    original = importlib.import_module("GGNN.model.EquFlashV2.nn.convolution").FullConv
    specification = "3x0e+6x1o+9x2e"
    with default_dtype(dtype):
        source = original(
            SourceIrreps(specification),
            SourceIrreps("1x0e"),
            SourceIrreps(specification),
            [5],
            4,
            train_denominator=True,
        ).to(device)
        target = FullConv(
            specification, "1x0e", specification, [5], 4, train_denominator=True
        ).to(device)
    plan = PolynomialTPConversionPlan(
        source.convolution._polynomial_orig,
        source.irreps_in,
        source.irreps_filter,
        source.irreps_out,
        target.messages,
    )
    session = ConversionSession(source, target)
    session.common(source.weight_nn, target.weight_nn)
    session.replace_identity(
        "weight_nn.layer1.weight",
        "weight_nn.layer1.weight",
        operation="actual nonuniform source CG columns",
        transform=plan,
    )
    session.add("denominator", "denominator")
    report = session.finish(
        source_constant=lambda name: (
            "Actual source CG coefficients checked against labels"
            if name.startswith("convolution.")
            else None
        ),
        target_constant=lambda name: (
            "Declared activation gain" if name.endswith("._c") else None
        ),
    )
    x = torch.randn(4, Irreps(specification).dim, dtype=dtype, device=device)
    attr = torch.randn(7, 1, dtype=dtype, device=device)
    radial = torch.randn(7, 4, dtype=dtype, device=device)
    edges = torch.tensor([[0, 1, 2, 3, 0, 1, 2], [1, 2, 3, 0, 2, 3, 0]], device=device)
    _compare(
        source(x, edges, radial, attr),
        target(x, edges, radial, attr),
        "valid nonuniform original FullConv",
    )
    assert parameter_gradient_check(
        report,
        source,
        target,
        reference_objective=lambda model, value: (
            model(value, edges, radial, attr).square().sum()
        ),
        target_objective=lambda model, value: (
            model(value, edges, radial, attr).square().sum()
        ),
        variable=x,
    )()


@pytest.mark.model
@pytest.mark.parity
def test_tp_rejects_extra_coefficient_slots_instead_of_silently_slicing():
    specification = Irreps("2x0e+2x0o+2x1e+2x1o")
    core = TensorProduct(specification, specification, specification, mode="uuu")
    with pytest.raises(ValueError, match="coefficient/channel"):
        core(
            torch.randn(4, specification.dim + 1, core.C),
            torch.randn(4, specification.dim + 1, core.C),
        )


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
def test_actual_polynomial_weight_map_compiled_joint_three_hvps(dtype, device):
    import cuequivariance as cue
    from equitorch.convert.modules.tensor_product import PolynomialTPConversionPlan
    from equitorch.nn.models.ggnn.v2 import FullConv
    from equitorch.tests.utils.harness import _joint

    first = cue.Irreps("O3", "3x0e+3x1o+3x2e")
    second = cue.Irreps("O3", "2x0e+2x1o")
    descriptor = cue.descriptors.channelwise_tensor_product(
        first, second, first, simplify_irreps3=True
    )
    target = FullConv(str(first), str(second), str(first), [5], 4).to(
        dtype=dtype, device=device
    )
    plan = PolynomialTPConversionPlan(
        descriptor.polynomial,
        first,
        second,
        descriptor.outputs[0].irreps,
        target.messages,
    )
    width = len(plan.weight_indices)
    matrix = (
        torch.nn.functional.one_hot(
            torch.tensor(plan.weight_indices, device=device), width
        ).to(dtype)
        * torch.tensor(plan.weight_scales, dtype=dtype, device=device)[:, None]
    )
    weights = torch.randn(2, 3, width, dtype=dtype, device=device)
    control = torch.randn_like(weights)
    _joint(
        lambda value, factors: plan(value) * factors,
        lambda value, factors: (value @ matrix.T) * factors,
        (weights, control),
        (-2, -1),
        (tuple(range(weights.ndim)), tuple(range(control.ndim))),
        "actual polynomial parameter map",
    )
