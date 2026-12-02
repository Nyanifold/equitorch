"""Actual original-MACE polynomial coordinates survive GGNN conversion.

Features, their gradients and HVPs carry declared O(3) actions. Parameter
coordinates and element indices are invariant. Source block order/mul_ir and
canonical ir_mul are related by the public permutation plan. Source parameter
3HVP/mixed use exact coordinate pullback; comparisons retain coefficient L2,
mean batch/channel and worst-vector, with parameter Frobenius errors.
"""

import copy
import importlib

import pytest
import torch
from e3nn.o3 import Irreps as SourceIrreps

from equitorch.convert import (
    convert_symmetric_polynomial,
    ProjectedContractionConversionPlan,
    ConversionError,
)
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.irreps import Irreps, IrrepsOrderPlan, ChanneledIrreps
from equitorch.nn.polynomial import SymmetricPolynomial
from equitorch.tests.utils.metrics import _compare, _record_metrics, _METRICS  # noqa: F401
from equitorch.tests.utils import symmetry
from equitorch.tests.utils.allegro import default_dtype
from equitorch.tests.utils.ggnn import import_reference_equflash

dtype, device = symmetry.dtype, symmetry.device


def _polynomial(spec, *args, **kwargs):
    source_blocks = SourceIrreps(spec)
    channels = {mul for mul, _ in source_blocks}
    assert len(channels) == 1
    base = Irreps([(1, (ir.l, ir.p)) for _, ir in source_blocks])
    return SymmetricPolynomial(
        ChanneledIrreps(base, channels.pop()), *args, storage="flat", **kwargs
    )


def _pair(spec, degree, dtype, device, frozen=False):
    import_reference_equflash()
    original = importlib.import_module(
        "GGNN.model.EquFlash.nn.symmetric_contraction"
    ).SymmetricContraction
    with default_dtype(dtype):
        source = original(SourceIrreps(spec), contraction_degree=degree).cuda()
        target = _polynomial(spec, degree, basis_mode="recursive").to(device)
    source.requires_grad_(not frozen)
    target.requires_grad_(not frozen)
    with torch.no_grad():
        source.sym_contraction.weight.uniform_(-0.4, 0.6)
        source.sym_contraction.projection.mul_(1.17)
    report = convert_symmetric_polynomial(source, target)
    order = IrrepsOrderPlan(SourceIrreps(spec), storage="mul_ir")
    to_source = torch.tensor(order.from_canonical, device="cuda")
    to_native = torch.tensor(order.to_canonical, device="cuda")

    def rc(module, value):
        return module(value.index_select(-1, to_source)).index_select(-1, to_native)

    return source, target, report, rc


@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="Actual source segmented transpose requires CUDA",
)
@pytest.mark.parametrize(
    "spec", ["2x1o", "2x0e+2x1o", "2x0e+2x1o+2x2e", "2x0o+2x0e+2x1o+2x1e"]
)
@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("frozen", [False, True])
def test_actual_projected_coordinates_forward_ad_state(
    spec, degree, frozen, dtype, device, record_property
):
    torch.manual_seed(845)
    source, target, report, rc = _pair(spec, degree, dtype, device, frozen)
    assert report.complete
    assert source.sym_contraction.weight.numel() == target.weights.numel()
    x = (
        torch.randn(4, Irreps(spec).dim, dtype=dtype, device="cuda") * 0.15
    ).requires_grad_()

    def tc(module, value):
        return module(value.to(device)).cuda()

    a, b = rc(source, x), tc(target, x)
    D, C = target.contraction.irreps_out.dim, target.C

    def compare(u, v, name, second=False):
        _compare(
            u.reshape(4, D, C),
            v.reshape(4, D, C),
            name,
            second=second,
            representation_axes=(-2,),
        )

    compare(a, b, "actual projected polynomial")
    probe = torch.randn_like(a)

    def loss(y):
        return ((y * probe).sum() / 10).sin() + 0.03 * y.square().sum()

    ga = torch.autograd.grad(loss(a), x, create_graph=True)[0]
    gb = torch.autograd.grad(loss(b), x, create_graph=True)[0]
    compare(ga, gb, "projected input gradient")
    # Frozen structurally linear source kernels return an incorrect H_xx=0
    # contribution. Use the analytic chain rule J.T @ H_loss @ Jv from actual
    # source forward/first VJP in that case, without changing source flags or
    # forward/backend. This does not claim frozen source double backward works.
    linear = all(
        not desc.paths or len(op.buffers) == 3
        for op, desc in source.sym_contraction.etp.polynomial.operations
    )
    if frozen and linear:
        record_property(
            "source_hvp_scope",
            "Frozen linear source structural H_xx is incorrect; analytic chain rule from actual source forward/first VJP",
        )
    for _ in range(3):
        tangent = torch.randn_like(x)
        if frozen and linear:
            jv = rc(source, tangent).detach()
            covector = (
                0.06 * jv
                - ((a.detach() * probe).sum() / 10).sin()
                * probe
                * (probe * jv).sum()
                / 100
            )
            ha = torch.autograd.grad((a * covector).sum(), x, retain_graph=True)[0]
        else:
            ha = torch.autograd.grad((ga * tangent).sum(), x, retain_graph=True)[0]
        hb = torch.autograd.grad((gb * tangent).sum(), x, retain_graph=True)[0]
        compare(ha, hb, "projected input 3HVP", True)
    metrics = parameter_gradient_check(
        report,
        source,
        target,
        variable=x,
        reference_objective=lambda m, v: loss(rc(m, v)),
        target_objective=lambda m, v: loss(tc(m, v)),
        parameter_hvp_projections=3,
    )()
    _METRICS.extend(
        dict(
            name=k,
            dtype=str(dtype),
            worst_l2=v.worst_l2,
            reference_norm=v.reference_norm,
        )
        for k, v in metrics.items()
    )
    with default_dtype(dtype):
        restored = _polynomial(spec, degree, basis_mode="recursive").to(device)
    restored.requires_grad_(not frozen)
    restored.load_state_dict(target.state_dict(), strict=True)
    for model in (restored, copy.deepcopy(target)):
        compare(tc(target, x), tc(model, x), "projected fresh state/copy")
        model.float().to(dtype=dtype, device=device)
    restored.load_state_dict(target.state_dict(), strict=True)
    compare(b, tc(restored, x), "projected dtype/cache rebuild")


@pytest.mark.parity
def test_projected_coordinate_map_keeps_nullspace_and_rejects_reduced_coordinates():
    import_reference_equflash()
    original = importlib.import_module(
        "GGNN.model.EquFlash.nn.symmetric_contraction"
    ).SymmetricContraction
    with default_dtype(torch.float64):
        source = original(SourceIrreps("2x0e+2x1o"), contraction_degree=3)
        target = _polynomial("2x0e+2x1o", 3, basis_mode="recursive")
        reduced = _polynomial("2x0e+2x1o", 3)
    plan = ProjectedContractionConversionPlan(
        source.sym_contraction, target.contraction
    )
    assert (
        source.sym_contraction.weight.numel() == 32
        and reduced.contraction.weight_numel == 18
    )
    assert sum(mapping.rank for _, mapping in plan.parts) < 16
    for _, mapping in plan.parts:
        assert torch.linalg.matrix_rank(mapping.matrix) == mapping.matrix.shape[0]
    with pytest.raises(ValueError, match="recursive"):
        ProjectedContractionConversionPlan(source.sym_contraction, reduced.contraction)


@pytest.mark.parity
@pytest.mark.parametrize(
    "problem", ["basis", "nonfinite", "rank", "dimension", "differentiable_projection"]
)
def test_projected_conversion_rejection_is_transactional(problem):
    import_reference_equflash()
    original = importlib.import_module(
        "GGNN.model.EquFlash.nn.symmetric_contraction"
    ).SymmetricContraction
    with default_dtype(torch.float64):
        source = original(SourceIrreps("2x0e+2x1o"), contraction_degree=3)
        target = _polynomial(
            "2x0e+2x1o",
            2 if problem == "dimension" else 3,
            basis_mode="joint" if problem == "basis" else "recursive",
        )
    if problem == "nonfinite":
        source.sym_contraction.projection.fill_(float("nan"))
    if problem == "rank":
        source.sym_contraction.projection.zero_()
    if problem == "differentiable_projection":
        source.sym_contraction.projection.requires_grad_(True)
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ConversionError) as caught:
        convert_symmetric_polynomial(source, target)
    assert caught.value.report.unsupported
    assert all(torch.equal(v, target.state_dict()[k]) for k, v in before.items())


@pytest.mark.parity
def test_projection_is_an_explicit_source_and_stale_maps_reject():
    import_reference_equflash()
    original = importlib.import_module(
        "GGNN.model.EquFlash.nn.symmetric_contraction"
    ).SymmetricContraction
    source = original(SourceIrreps("2x0e+2x1o"), contraction_degree=3)
    target = _polynomial("2x0e+2x1o", 3, basis_mode="recursive")
    report = convert_symmetric_polynomial(source, target)
    assert report.transforms[0].sources == (
        "sym_contraction.weight",
        "sym_contraction.projection",
    )
    assert not report.ignored_source
    params = dict(source.named_parameters()) | dict(source.named_buffers())
    report.mapped_parameters(params, target=target)
    source.sym_contraction.projection.mul_(1.03)
    with pytest.raises(ValueError, match="projection changed"):
        report.mapped_parameters(params, target=target)


@pytest.mark.parity
@pytest.mark.compile
def test_compiled_projection_guard_rejects_stale_values_on_cpu():
    import_reference_equflash()
    original = importlib.import_module(
        "GGNN.model.EquFlash.nn.symmetric_contraction"
    ).SymmetricContraction
    with default_dtype(torch.float64):
        source = original(SourceIrreps("2x0e+2x1o"), contraction_degree=3)
        target = _polynomial("2x0e+2x1o", 3, basis_mode="recursive")
    plan = ProjectedContractionConversionPlan(
        source.sym_contraction, target.contraction
    )
    weight = source.sym_contraction.weight.detach().cpu()
    projection = source.sym_contraction.projection.detach().cpu().clone()
    compiled = torch.compile(plan.apply, fullgraph=True)
    _compare(
        plan.apply(weight, projection),
        compiled(weight, projection),
        "compiled fixed projection map",
        representation_axes=(0,),
    )
    with pytest.raises(RuntimeError, match="projection changed"):
        compiled(weight, projection * 1.03)


@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Actual source requires CUDA")
def test_projected_report_map_compiled_joint_three_hvps(dtype):
    from equitorch.tests.utils.harness import _joint

    source, target, report, _ = _pair("2x0e+2x1o", 3, dtype, "cuda")
    plan = ProjectedContractionConversionPlan(
        source.sym_contraction, target.contraction
    )
    weights = source.sym_contraction.weight
    projection = source.sym_contraction.projection
    control = torch.randn_like(target.weights)
    transform = report.transforms[0].apply
    _joint(
        lambda value, factors: transform(value, projection) * factors,
        lambda value, factors: plan(value) * factors,
        (weights, control),
        (0,),
        (tuple(range(weights.ndim)), (0,)),
        "actual projected report parameter map",
    )


@pytest.mark.parity
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_projected_polynomial_native_fullgraph(dtype):
    torch.manual_seed(126)
    _, model, _, _ = _pair("2x0e+2x1o+2x2e", 3, dtype, "cuda")
    torch._dynamo.reset()
    x = torch.randn(4, 18, dtype=dtype, device="cuda", requires_grad=True) * 0.15
    compiled = torch.compile(model, fullgraph=True, dynamic=False)
    compiled(x)
    a, b = compiled(x), model(x)
    _compare(
        a.reshape(4, 9, 2),
        b.reshape(4, 9, 2),
        "projected compiled output",
        representation_axes=(-2,),
    )
    for i, (u, v) in enumerate(
        zip(
            torch.autograd.grad(a.square().sum(), (x, model.weights)),
            torch.autograd.grad(b.square().sum(), (x, model.weights)),
        )
    ):
        _compare(
            u,
            v,
            "projected compiled input/parameter gradient",
            representation_axes=(-1,) if i == 0 else (0,),
        )
