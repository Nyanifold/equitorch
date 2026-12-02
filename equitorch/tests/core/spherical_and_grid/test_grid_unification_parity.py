"""Actual spherical/frame source projections and independent mathematical checks.

Coefficients transform on m, independently of function copy, frame k, focus F
and channel C. Grid values carry the sampled left-regular action. Projection
products are tested only with adequate polynomial quadrature; non-polynomial
finite-grid operations are not asserted analytically equivariant. Squared
coefficient losses give covariant input gradients/HVPs and invariant parameters.
All errors retain representation L2 and worst samples/channels.
"""

import importlib
import json
import pytest
import torch

from equitorch import Irreps
from equitorch.irreps.grid import SphericalGridLayout, SO3FrameLayout
from equitorch.core.spherical_grid import ToSphericalGrid, FromSphericalGrid
from equitorch.core.so3_grid import SO3GridProjection
from equitorch.nn.grid import FocusFrameProjection
from equitorch.nn.linears import DegreeChannelLinear
from equitorch.core.wigner_d import WignerD
from equitorch.convert.base.verification import compare_tensor, parameter_gradient_check
from equitorch.convert.base.session import ConversionSession
from equitorch.tests.utils import symmetry
from equitorch.tests.utils.allegro import default_dtype

dtype = symmetry.dtype
device = symmetry.device
_GRID_METRICS = []


@pytest.fixture(autouse=True)
def _record_grid_metrics(record_property):
    _GRID_METRICS.clear()
    yield
    if _GRID_METRICS:
        record_property("grid_comparisons", json.dumps(_GRID_METRICS))


def _compare(a, b, name="grid", second=False, axes=None):
    result = compare_tensor(
        a,
        b,
        representation_axes=axes
        if axes is not None
        else ((-2,) if a.ndim >= 3 else (-1,)),
        atol=(1e-8 if second else 1e-10)
        if a.dtype == torch.float64
        else (1e-4 if second else 1e-5),
        rtol=(1e-6 if second else 1e-8)
        if a.dtype == torch.float64
        else (1e-3 if second else 1e-4),
        name=name,
    )
    _GRID_METRICS.append(
        {"name": name, "dtype": str(a.dtype), "worst_l2": result.worst_l2}
    )
    return result


def _sezm(module="projection"):
    from equitorch.tests.utils.norm_unification_helpers import _sezm as initialize

    initialize()
    return importlib.import_module("deepmd.pt.model.descriptor.sezm_nn." + module)


def _derivatives(call, x, probe, tangent):
    x = x.detach().requires_grad_(True)
    value = call(x)
    gradient = torch.autograd.grad((value * probe).sum(), x, create_graph=True)[0]
    # Linear maps have constant first derivatives; a squared norm supplies a
    # nontrivial Hessian without pretending a fixed covector is invariant.
    first = torch.autograd.grad(value.square().sum(), x, create_graph=True)[0]
    hessian = torch.autograd.grad((first * tangent).sum(), x)[0]
    return value, gradient, hessian


@pytest.mark.parity
@pytest.mark.parametrize("grid", ["e3nn", "lebedev"])
@pytest.mark.parametrize("degree,order_limit", [(0, 0), (2, 1), (3, 3)])
@pytest.mark.parametrize("order", ["l_major", "m_negative"])
def test_original_s2_projector_matrices_and_derivatives(
    grid, degree, order_limit, order, dtype, device
):
    module = _sezm()
    source_order = "packed" if order == "l_major" else "m_major"
    with default_dtype(dtype):
        source = module.S2GridProjector(
            lmax=degree,
            mmax=order_limit,
            dtype=dtype,
            coefficient_layout=source_order,
            grid_method=grid,
        ).to(device)
        precision = (
            (source.theta_resolution, source.phi_resolution)
            if grid == "e3nn"
            else source.lebedev_precision
        )
        target = ToSphericalGrid(
            Irreps([(1, (degree_label, None)) for degree_label in range(degree + 1)]),
            grid="equiangular" if grid == "e3nn" else grid,
            grid_precision=precision,
            projection_scale="e3nn",
            mmax=order_limit,
            order=order,
            dtype=dtype,
        ).to(device)
    _compare(source.to_grid_mat, target.to_grid_mat, "original S2 synthesis matrix")
    _compare(source.from_grid_mat, target.from_grid_mat, "original S2 analysis matrix")
    x = torch.randn(4, target.coefficient_dim, 3, dtype=dtype, device=device)
    probe = torch.randn(4, target.grid_size, 3, dtype=dtype, device=device)
    tangent = torch.randn_like(x)
    a = _derivatives(source.to_grid, x, probe, tangent)
    b = _derivatives(target.to_grid, x, probe, tangent)
    for index, (u, v) in enumerate(zip(a, b)):
        _compare(u, v, "S2 source derivative " + str(index), second=index == 2)
    samples = torch.randn_like(probe)
    _compare(
        source.from_grid(samples),
        target.from_grid(samples),
        "original S2 analysis output",
    )


@pytest.mark.parity
@pytest.mark.parametrize(
    "degree,mmax,kmax", [(1, 1, 0), (2, 1, 1), (2, 0, 2), (3, 3, 1)]
)
@pytest.mark.parametrize("order", ["l_major", "m_negative"])
def test_original_so3_frame_projector_and_support(
    degree, mmax, kmax, order, dtype, device
):
    module = _sezm()
    with default_dtype(dtype):
        source = module.SO3GridProjector(
            lmax=degree,
            mmax=mmax,
            kmax=kmax,
            dtype=dtype,
            coefficient_layout="packed" if order == "l_major" else "m_major",
        ).to(device)
        target = SO3GridProjection(
            Irreps([(1, (degree_label, None)) for degree_label in range(degree + 1)]),
            mmax=mmax,
            kmax=kmax,
            order=order,
            basis="sezm",
            dtype=dtype,
        ).to(device)
    _compare(source.to_grid_mat, target.to_grid_mat, "actual SO3 synthesis matrix")
    _compare(
        source.from_grid_mat, target.from_grid_mat, "actual SO3 Haar analysis matrix"
    )
    x = torch.randn(4, target.coefficient_dim, 3, dtype=dtype, device=device)
    probe = torch.randn(4, target.grid_size, 3, dtype=dtype, device=device)
    tangent = torch.randn_like(x)
    a = _derivatives(source.to_grid, x, probe, tangent)
    b = _derivatives(target.to_grid, x, probe, tangent)
    for index, (u, v) in enumerate(zip(a, b)):
        _compare(u, v, "SO3 source derivative " + str(index), second=index == 2)
    inverse = target.from_grid(target.to_grid(x))
    expected = x * target.frame_support.reshape(1, -1, 1)
    _compare(inverse, expected, "supported frame linear roundtrip")
    assert target.to_grid_mat[:, ~target.frame_support].norm() == 0
    assert target.from_grid_mat[~target.frame_support].norm() == 0


@pytest.mark.parity
@pytest.mark.parametrize("grid", ["lebedev", "equiangular"])
def test_nonuniform_function_copies_are_not_dropped_or_mixed(grid, dtype, device):
    spec = Irreps("3x0+2x1+1x2")
    options = dict(
        grid=grid, grid_precision=11 if grid == "lebedev" else (12, 13), dtype=dtype
    )
    to = ToSphericalGrid(spec, **options).to(device)
    fr = FromSphericalGrid(spec, **options).to(device)
    x = torch.randn(4, spec.dim, 3, dtype=dtype, device=device, requires_grad=True)
    assert to.num_functions == 3 and to.to_grid_mat.shape[1] == spec.dim
    actual = to(x).unflatten(-2, (to.num_points, 3))
    for copy in range(3):
        pieces = []
        blocks = []
        offset = 0
        for mul, ir in spec:
            if copy < mul:
                block = x[:, offset : offset + mul * ir.dim].unflatten(
                    -2, (ir.dim, mul)
                )
                pieces.append(block[:, :, copy, :])
                blocks.append((1, ir))
            offset += mul * ir.dim
        one = ToSphericalGrid(Irreps(blocks), **options).to(device)
        _compare(
            actual[:, :, copy, :],
            one(torch.cat(pieces, dim=-2)),
            "independent spherical function copy",
        )
    _compare(fr(to(x)), x, "nonuniform copy linear roundtrip")
    loss = fr(to(x).square()).square().sum()
    first = torch.autograd.grad(loss, x, create_graph=True)[0]
    assert torch.isfinite(torch.autograd.grad(first.sum(), x)[0]).all()


@pytest.mark.parity
def test_focus_and_frame_axes_are_distinct(dtype, device):
    from types import SimpleNamespace

    source = _sezm().SO3GridProjector(lmax=2, mmax=1, kmax=2, dtype=dtype).to(device)
    target = SO3GridProjection(
        "1x0+1x1+1x2", mmax=1, kmax=2, basis="sezm", dtype=dtype
    ).to(device)
    # Copy actual construction-rounded constants before comparing mixed layouts.
    with torch.no_grad():
        target.to_grid_mat.copy_(source.to_grid_mat)
        target.from_grid_mat.copy_(source.from_grid_mat)
    focus = FocusFrameProjection(target, 3, 2)
    x = torch.randn(4, 7, 3, 10, dtype=dtype, device=device, requires_grad=True)
    owner = SimpleNamespace(n_frames=5, projector=source)
    original = _sezm("grid_net").BaseGridNet
    actual = focus.to_grid(x)
    _compare(
        original._to_grid(owner, x),
        actual,
        "actual independent F/K synthesis",
        axes=(-3,),
    )
    _compare(
        original._from_grid(owner, actual),
        focus.from_grid(actual),
        "actual independent F/K analysis",
        axes=(-3,),
    )
    first = torch.autograd.grad(
        focus.from_grid(actual).square().sum(), x, create_graph=True
    )[0]
    assert torch.isfinite(torch.autograd.grad(first.sum(), x)[0]).all()


@pytest.mark.parity
@pytest.mark.parametrize("contract", [False, True])
@pytest.mark.parametrize("order", ["l_major", "m_negative"])
def test_frame_channel_linear_actual_parameter_contract(contract, order, dtype, device):
    module = _sezm("grid_net")
    source_cls = module.FrameContract if contract else module.FrameExpand
    source = source_cls(
        lmax=2,
        mmax=1,
        coefficient_layout="packed" if order == "l_major" else "m_major",
        n_frames=5,
        channels=3,
        dtype=dtype,
        trainable=True,
    ).to(device)
    layout = SphericalGridLayout("1x0+1x1+1x2", mmax=1, order=order).spherical
    target = DegreeChannelLinear(
        layout, 15 if contract else 3, 3 if contract else 15, dtype=dtype
    ).to(device)
    session = ConversionSession(source, target)
    session.add(
        "weight",
        "weight",
        operation="per-degree input/output to conventional output/input",
        transform=lambda value: value.transpose(-1, -2),
    )
    report = session.finish(
        source_constant=lambda _: None, target_constant=lambda _: None
    )
    x = torch.randn(4, layout.dim, 2, 15 if contract else 3, dtype=dtype, device=device)
    _compare(source(x), target(x), "actual FrameExpand/Contract", axes=(-3,))
    assert parameter_gradient_check(
        report,
        source,
        target,
        reference_objective=lambda model, value: model(value).square().sum(),
        target_objective=lambda model, value: model(value).square().sum(),
        variable=x,
    )()


@pytest.mark.parity
@pytest.mark.parametrize("frame", [False, True])
def test_actual_projection_constants_rounding_move_and_checkpoint(frame, device):
    import copy
    from equitorch.convert.modules.grid import convert_grid_projection

    module = _sezm()
    with default_dtype(torch.float32):
        source = (
            module.SO3GridProjector(lmax=2, mmax=1, kmax=1, dtype=torch.float32)
            if frame
            else module.S2GridProjector(
                lmax=2, mmax=1, dtype=torch.float32, grid_method="e3nn"
            )
        )
    source = source.to(device=device, dtype=torch.float64)
    if frame:
        target = SO3GridProjection(
            "1x0+1x1+1x2", mmax=1, basis="sezm", dtype=torch.float64
        ).to(device)
    else:
        target = ToSphericalGrid(
            "1x0+1x1+1x2",
            grid="equiangular",
            grid_precision=(source.theta_resolution, source.phi_resolution),
            mmax=1,
            projection_scale="e3nn",
            dtype=torch.float64,
        ).to(device)
    report = convert_grid_projection(source, target)
    assert report.complete and report.constant_transforms
    x = torch.randn(4, target.coefficient_dim, 3, dtype=torch.float64, device=device)
    _compare(source.to_grid(x), target.to_grid(x), "source actual rounded matrix")
    clone = copy.deepcopy(target)
    clone.load_state_dict(target.state_dict())
    _compare(
        clone.to_grid(x), source.to_grid(x), "projection checkpoint after promotion"
    )


@pytest.mark.parity
def test_frame_product_quadrature_and_gradient_group_actions(dtype, device):
    projector = SO3GridProjection("1x0+1x1+1x2", kmax=1, dtype=dtype).to(device)
    x = torch.randn(3, 9, 3, 2, dtype=dtype, device=device) * 0.3
    y = torch.randn_like(x) * 0.3
    q = torch.tensor([[0.8, 0.2, -0.3, 0.4]], dtype=dtype, device=device)
    q = q / q.norm(dim=-1, keepdim=True)
    flat = WignerD(2).to(device)(q)[0]
    matrices = []
    offset = 0
    for degree in range(3):
        dim = 2 * degree + 1
        matrices.append(flat[offset : offset + dim * dim].reshape(dim, dim))
        offset += dim * dim

    def rotate(value):
        result = []
        offset = 0
        for degree, matrix in enumerate(matrices):
            dim = 2 * degree + 1
            result.append(
                torch.einsum("ab,nbkc->nakc", matrix, value[:, offset : offset + dim])
            )
            offset += dim
        return torch.cat(result, dim=1)

    def product(a, b):
        a = a.flatten(1, 2)
        b = b.flatten(1, 2)
        return projector.from_grid(
            projector.to_grid(a) * projector.to_grid(b)
        ).unflatten(1, (9, 3))

    expected = rotate(product(x, y))
    actual = product(rotate(x), rotate(y))
    _compare(expected.flatten(-2), actual.flatten(-2), "SO3 quadratic Haar product")
    tangent = torch.randn_like(x)

    def derivatives(a, b, direction):
        a = a.detach().requires_grad_(True)
        loss = product(a, b).square().sum()
        first = torch.autograd.grad(loss, a, create_graph=True)[0]
        return first, torch.autograd.grad((first * direction).sum(), a)[0]

    a = derivatives(x, y, tangent)
    b = derivatives(rotate(x), rotate(y), rotate(tangent))
    for first, second in zip(a, b):
        _compare(
            rotate(first).flatten(-2),
            second.flatten(-2),
            "frame product derivative action",
            second=True,
        )


@pytest.mark.parity
@pytest.mark.parametrize("kwargs", [{"mmax": -1}, {"order": "guess"}, {"mmax": 3}])
def test_invalid_grid_layout_rejects(kwargs):
    with pytest.raises(ValueError):
        SphericalGridLayout("1x0+1x1+1x2", **kwargs)


@pytest.mark.parity
def test_explicit_frame_layout_regular_support():
    plan = SO3FrameLayout("2x0+1x1+1x2", mmax=1, kmax=2, order="m_negative")
    assert plan.num_frames == 5 and plan.dim == plan.spherical.dim * 5
    assert plan.num_functions == 2
    for coordinate, active in zip(plan.components, plan.support):
        assert active == (abs(coordinate[-1]) <= coordinate[0])


@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.parametrize(
    "kind",
    [
        "s2",
        "sep_s2",
        "s2_swiglu",
        "sep_s2_swiglu",
        "sep-merge_s2_swiglu",
        "sep-merge_s2_swiglu_mem",
        "sep_s2_square",
        "sep-merge_gates2_swiglu",
        "sep-merge_gates2_swiglu_mem",
    ],
)
@pytest.mark.parametrize("primary", [False, True])
def test_original_ev3_grid_combinations_training_and_derivatives(
    kind, primary, dtype, device
):
    from equitorch.tests.utils.equiformer_v3 import REF
    from equitorch.nn.models.equiformer_v3.activation import get_activation, add_dropout

    source_module = REF["activation"]
    with default_dtype(dtype):
        source = source_module.get_activation(
            kind, 2, 1, grid_resolution_list=[12, 8], use_m_primary=primary
        ).to(device)
        target = get_activation(
            kind, 2, 1, 4, grid_resolution_list=[12, 8], use_m_primary=primary
        ).to(device)
    source_module.add_dropout(source, 0.2)
    add_dropout(target, 0.2)
    width = 4 if kind in ("s2", "sep_s2") else 8
    scalar_width = 12 if "gates2" in kind else width
    inputs = torch.randn(4, 7, width, dtype=dtype, device=device, requires_grad=True)
    scalars = torch.randn(
        4, scalar_width, dtype=dtype, device=device, requires_grad=True
    )

    def a():
        return (
            source(inputs, scalars)
            if source_module.has_scalars(kind)
            else source(inputs)
        )

    def b():
        return (
            target(inputs, scalars.unsqueeze(-2))
            if source_module.has_scalars(kind)
            else target(inputs)
        )

    state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state() if device == "cuda" else None
    expected = a()
    torch.random.set_rng_state(state)
    if cuda_state is not None:
        torch.cuda.set_rng_state(cuda_state)
    actual = b()
    _compare(expected, actual, "EV3 actual grid training " + kind)
    variables = (inputs, scalars) if source_module.has_scalars(kind) else (inputs,)
    gs = torch.autograd.grad(expected.square().sum(), variables, create_graph=True)
    gt = torch.autograd.grad(actual.square().sum(), variables, create_graph=True)
    directions = tuple(torch.randn_like(value) for value in variables)
    hs = torch.autograd.grad(
        sum((u * v).sum() for u, v in zip(gs, directions)), variables
    )
    ht = torch.autograd.grad(
        sum((u * v).sum() for u, v in zip(gt, directions)), variables
    )
    for u, v in zip(gs, gt):
        _compare(u, v, "EV3 actual grid gradient " + kind)
    for u, v in zip(hs, ht):
        _compare(u, v, "EV3 actual grid HVP " + kind, second=True)


@pytest.mark.parity
@pytest.mark.parametrize("kind", ["s2_swiglu_mem", "sep_s2_swiglu_mem"])
def test_original_ev3_memory_kernel_wrong_input_is_not_called_equivalent(kind):
    from equitorch.tests.utils.equiformer_v3 import REF
    from equitorch.nn.models.equiformer_v3.activation import get_activation

    source = REF["activation"].get_activation(kind, 2, 1, grid_resolution_list=[12, 8])
    inputs = torch.randn(4, 7, 8, requires_grad=True)
    scalars = torch.randn(4, 8, requires_grad=True)
    with pytest.raises(RuntimeError):
        source(inputs, scalars) if REF["activation"].has_scalars(kind) else source(
            inputs
        )
    # Native checkpoint is an execution strategy around the valid operator;
    # compare it to the original non-memory class, never to this broken kernel.
    base_kind = "sep_s2_swiglu" if kind.startswith("sep") else "s2_swiglu"
    reference = REF["activation"].get_activation(
        base_kind, 2, 1, grid_resolution_list=[12, 8]
    )
    native = get_activation(kind, 2, 1, 4, grid_resolution_list=[12, 8])
    expected = (
        reference(inputs, scalars) if kind.startswith("sep") else reference(inputs)
    )
    actual = (
        native(inputs, scalars.unsqueeze(-2))
        if kind.startswith("sep")
        else native(inputs)
    )
    _compare(expected, actual, "correct checkpoint operator")


@pytest.mark.parity
@pytest.mark.parametrize(
    "family,kind,separate",
    [
        ("equiformer_v2", "grid_mlp", False),
        ("equiformer_v2", "grid_mlp", True),
        ("equiformer_v2", "activation", False),
        ("equiformer_v3", "s2", False),
        ("equiformer_v3", "sep_s2", True),
        ("equiformer_v3", "s2_swiglu", False),
        ("equiformer_v3", "sep_s2_swiglu", True),
        ("equiformer_v3", "sep_s2_square", True),
        ("equiformer_v3", "sep-merge_gates2_swiglu", True),
    ],
)
def test_original_grid_ffn_actual_weights_and_second_derivatives(
    family, kind, separate, dtype, device
):
    utils = importlib.import_module("equitorch.tests.utils." + family)
    converter = importlib.import_module("equitorch.convert.models." + family)
    options = dict(use_grid_mlp=True)
    if family == "equiformer_v2":
        options.update(use_sep_s2_act=separate, use_grid_mlp=kind == "grid_mlp")
    else:
        options.update(ffn_activation=kind)
    cfg = utils.default_cfg(**options)
    with default_dtype(dtype):
        source = utils.build_reference_model(cfg).to(device)
        target = utils.build_eqt_model(cfg).to(device)
    report = converter.convert_weights(source, target)

    def source_ffn(model, value):
        if family == "equiformer_v2":
            embedding = utils._REF["so3"].SO3_Embedding(
                0, [2], 8, value.device, value.dtype
            )
            embedding.embedding = value
            return model.blocks[0].ffn(embedding).embedding
        return model.blocks[0].ffn(value)

    x = torch.randn(3, 9, 8, dtype=dtype, device=device) * 0.3
    probe = torch.randn_like(x)
    tangent = torch.randn_like(x)
    a = _derivatives(lambda value: source_ffn(source, value), x, probe, tangent)
    b = _derivatives(target.blocks[0].ffn, x, probe, tangent)
    for index, (u, v) in enumerate(zip(a, b)):
        _compare(u, v, "actual FFN " + family + "/" + kind, second=index == 2)
    assert parameter_gradient_check(
        report,
        source,
        target,
        reference_objective=lambda model, value: (
            source_ffn(model, value).square().sum()
        ),
        target_objective=lambda model, value: model.blocks[0].ffn(value).square().sum(),
        variable=x,
    )()


@pytest.mark.parity
@pytest.mark.parametrize(
    "wrong", ["normalization", "scaling", "sampling", "order", "truncation"]
)
def test_projection_conversion_rejects_semantics_before_writing(wrong):
    from equitorch.convert import ConversionError, convert_grid_projection

    source = _sezm().S2GridProjector(lmax=2, mmax=1, dtype=torch.float64)
    options = dict(
        grid="equiangular",
        mmax=1,
        projection_scale="e3nn",
        dtype=torch.float64,
        grid_precision=(source.theta_resolution, source.phi_resolution),
    )
    options.update(
        {
            "normalization": {"normalization": "norm"},
            "scaling": {"projection_scale": "harmonic"},
            "sampling": {"grid_precision": (12, 13)},
            "order": {"order": "m_block"},
            "truncation": {"rescale_truncated": False},
        }[wrong]
    )
    target = ToSphericalGrid("1x0+1x1+1x2", **options)
    before = {name: value.clone() for name, value in target.state_dict().items()}
    with pytest.raises(ConversionError):
        convert_grid_projection(source, target)
    for name, value in target.state_dict().items():
        assert torch.equal(value, before[name])


@pytest.mark.parity
def test_broken_source_memory_model_conversion_is_atomic():
    from equitorch.tests.utils import equiformer_v3 as utils
    from equitorch.convert.models.equiformer_v3 import convert_weights
    from equitorch.convert import ConversionError

    cfg = utils.default_cfg(attn_activation="sep_s2_swiglu_mem")
    source = utils.build_reference_model(cfg)
    target = utils.build_eqt_model(cfg)
    before = {name: value.clone() for name, value in target.state_dict().items()}
    with pytest.raises(ConversionError, match="Original EV3 memory grid kernel"):
        convert_weights(source, target)
    for name, value in target.state_dict().items():
        assert torch.equal(value, before[name])


@pytest.mark.parity
@pytest.mark.parametrize("kind", ["s2_e3nn", "s2_lebedev", "so3"])
@pytest.mark.parametrize("mode", ["self", "cross"])
@pytest.mark.parametrize("operation", ["product", "mlp", "branch"])
@pytest.mark.parametrize("order", ["l_major", "m_negative"])
def test_original_sezm_polynomial_grid_networks(
    kind, mode, operation, order, dtype, device
):
    from equitorch.nn.grid_network import PolynomialGridNetwork
    from equitorch.convert.modules.grid import convert_polynomial_grid

    module = _sezm("grid_net")
    with default_dtype(dtype):
        options = dict(
            lmax=2,
            mmax=1,
            channels=2,
            n_focus=3,
            mode=mode,
            op_type="glu" if operation == "product" else operation,
            dtype=dtype,
            layout="ndfc",
            trainable=True,
            mlp_bias=True,
            grid_branches=3,
            residual_scale_init=0.4,
            coefficient_layout="packed" if order == "l_major" else "m_major",
        )
        source = (
            module.SO3GridNet(**options, kmax=1)
            if kind == "so3"
            else module.S2GridNet(**options, grid_method=kind.removeprefix("s2_"))
        ).to(device)
        with torch.no_grad():
            source.residual_scale.copy_(
                torch.linspace(
                    -0.6, 1.1, source.residual_scale.numel(), dtype=dtype, device=device
                ).reshape_as(source.residual_scale)
            )
        projection = (
            SO3GridProjection(
                "1x0+1x1+1x2", mmax=1, kmax=1, order=order, basis="sezm", dtype=dtype
            )
            if kind == "so3"
            else ToSphericalGrid(
                "1x0+1x1+1x2",
                mmax=1,
                order=order,
                dtype=dtype,
                grid="equiangular" if kind == "s2_e3nn" else "lebedev",
                grid_precision=(
                    (source.projector.theta_resolution, source.projector.phi_resolution)
                    if kind == "s2_e3nn"
                    else source.projector.lebedev_precision
                ),
                projection_scale="e3nn",
            )
        )
        target = PolynomialGridNetwork(
            projection,
            2,
            3,
            mode=mode,
            operation=operation,
            branches=3,
            expand_frames=kind == "so3" and mode == "cross",
            scalar_bias=True,
            residual_scale=0.4,
            dtype=dtype,
        ).to(device)
    report = convert_polynomial_grid(source, target)
    assert report.complete
    width = source.query_channels
    x = torch.randn(3, 7, 3, width, dtype=dtype, device=device) * 0.3
    context = torch.randn_like(x) if mode == "cross" else None
    a = source(x, context)
    calls = []
    hook = target.residual_gate.register_forward_hook(lambda *_: calls.append(1))
    try:
        b = target(x, context)
    finally:
        hook.remove()
    assert calls == [1]
    _compare(
        a,
        b,
        "actual SeZM polynomial " + kind + "/" + mode + "/" + operation,
        axes=(-3,),
    )
    covector = torch.randn_like(a)
    tangent = torch.randn_like(x)
    ds = _derivatives(lambda value: source(value, context), x, covector, tangent)
    dt = _derivatives(lambda value: target(value, context), x, covector, tangent)
    for index, (u, v) in enumerate(zip(ds, dt)):
        _compare(
            u,
            v,
            "actual SeZM polynomial derivative " + str(index),
            second=index == 2,
            axes=(-3,),
        )
    assert parameter_gradient_check(
        report,
        source,
        target,
        reference_objective=lambda model, value: model(value, context).square().sum(),
        target_objective=lambda model, value: model(value, context).square().sum(),
        variable=x,
        parameter_hvp_projections=3,
    )()
    if context is not None:
        variables = (
            x.detach().requires_grad_(True),
            context.detach().requires_grad_(True),
        )
        a = source(*variables).square().sum()
        b = target(*variables).square().sum()
        gs = torch.autograd.grad(a, variables, create_graph=True)
        gt = torch.autograd.grad(b, variables, create_graph=True)
        directions = tuple(torch.randn_like(value) for value in variables)
        hs = torch.autograd.grad(
            sum((u * v).sum() for u, v in zip(gs, directions)), variables
        )
        ht = torch.autograd.grad(
            sum((u * v).sum() for u, v in zip(gt, directions)), variables
        )
        for u, v in zip(gs, gt):
            _compare(u, v, "cross grid joint gradient", axes=(-3,))
        for u, v in zip(hs, ht):
            _compare(u, v, "cross grid joint HVP", second=True, axes=(-3,))


@pytest.mark.parity
@pytest.mark.parametrize("frame", [False, True])
@pytest.mark.parametrize("mode", ["self", "cross"])
@pytest.mark.parametrize("operation", ["product", "mlp", "branch"])
def test_polynomial_grid_network_full_so3_actions(
    frame, mode, operation, dtype, device
):
    from equitorch.nn import PolynomialGridNetwork
    from equitorch.core.rotation import representation_from_quaternion

    spec = Irreps("1x0+1x1+1x2")
    projection = (
        SO3GridProjection(spec, dtype=dtype)
        if frame
        else ToSphericalGrid(spec, dtype=dtype)
    )
    model = PolynomialGridNetwork(
        projection,
        2,
        3,
        mode=mode,
        operation=operation,
        branches=3,
        expand_frames=frame and mode == "cross",
        scalar_bias=True,
        residual_scale=0.5,
        dtype=dtype,
    ).to(device)
    width = (
        2 * model.expanded_channels
        if mode == "self"
        else model.channels
        if frame
        else model.expanded_channels
    )
    x = torch.randn(3, 9, 3, width, dtype=dtype, device=device) * 0.3
    context = torch.randn_like(x) if mode == "cross" else None
    q = torch.tensor([[0.8, 0.2, -0.3, 0.4]], dtype=dtype, device=device)
    q = q / q.norm(dim=-1, keepdim=True)
    flat = representation_from_quaternion(spec, q)[0]
    blocks = []
    offset = 0
    for degree in range(3):
        dim = 2 * degree + 1
        blocks.append(flat[offset : offset + dim * dim].reshape(dim, dim))
        offset += dim * dim
    rotation = torch.block_diag(*blocks)

    def rotate(value):
        return torch.einsum("ij,njfc->nifc", rotation, value)

    expected = rotate(model(x, context))
    actual = model(rotate(x), rotate(context) if context is not None else None)
    _compare(expected, actual, "polynomial grid network SO3 action", axes=(-3,))
    tangent = torch.randn_like(x)

    def derivatives(value, other, direction):
        value = value.detach().requires_grad_(True)
        gradient = torch.autograd.grad(
            model(value, other).square().sum(), value, create_graph=True
        )[0]
        return gradient, torch.autograd.grad((gradient * direction).sum(), value)[0]

    a = derivatives(x, context, tangent)
    b = derivatives(
        rotate(x), rotate(context) if context is not None else None, rotate(tangent)
    )
    for index, (u, v) in enumerate(zip(a, b)):
        _compare(
            rotate(u),
            v,
            "polynomial grid derivative SO3 action",
            second=index == 1,
            axes=(-3,),
        )


@pytest.mark.parity
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.parametrize("frame", [False, True])
@pytest.mark.parametrize("operation", ["product", "mlp", "branch"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_polynomial_grid_compile_cuda(frame, operation, dtype):
    from equitorch.nn import PolynomialGridNetwork

    # Independent model configurations share a Python code object; isolate the
    # compiler cache rather than spending its eight-recompile budget on fixtures.
    torch.compiler.reset()
    projection = (
        SO3GridProjection("1x0+1x1+1x2", dtype=dtype)
        if frame
        else ToSphericalGrid("1x0+1x1+1x2", dtype=dtype)
    )
    model = PolynomialGridNetwork(
        projection,
        2,
        3,
        operation=operation,
        branches=3,
        residual_scale=0.4,
        dtype=dtype,
    ).cuda()
    compiled = torch.compile(model, fullgraph=True, dynamic=False)
    x = (
        torch.randn(3, 9, 3, 2 * model.expanded_channels, dtype=dtype, device="cuda")
        * 0.3
    ).requires_grad_(True)
    compiled(x)  # Warm up the actual Inductor graph, with the tested grad state.
    actual = compiled(x)
    expected = model(x)
    _compare(actual, expected, "compiled grid polynomial", axes=(-3,))
    variables = (x, *model.parameters())
    a = torch.autograd.grad(actual.square().sum(), variables)
    b = torch.autograd.grad(expected.square().sum(), variables)
    _compare(a[0], b[0], "compiled grid input gradient", axes=(-3,))
    for u, v in zip(a[1:], b[1:]):
        _compare(
            u.reshape(1, -1, 1), v.reshape(1, -1, 1), "compiled grid parameter gradient"
        )


@pytest.mark.parity
@pytest.mark.parametrize("frame", [False, True])
@pytest.mark.parametrize("operation", ["product", "mlp", "branch"])
def test_polynomial_grid_fresh_checkpoint_and_empty_nodes(
    frame, operation, dtype, device
):
    from equitorch.nn import PolynomialGridNetwork

    def build():
        projection = (
            SO3GridProjection("1x0+1x1+1x2", dtype=dtype)
            if frame
            else ToSphericalGrid("1x0+1x1+1x2", dtype=dtype)
        )
        return PolynomialGridNetwork(
            projection,
            2,
            3,
            mode="cross",
            operation=operation,
            branches=3,
            expand_frames=frame,
            scalar_bias=True,
            residual_scale=0.7,
            dtype=dtype,
            trainable=False,
        ).to(device)

    original = build()
    assert not any(parameter.requires_grad for parameter in original.parameters())
    state = original.to(device="cpu", dtype=torch.float32).to(dtype=dtype).state_dict()
    clone = build()
    clone.load_state_dict(state)
    original = original.to(device)
    x = torch.randn(3, 9, 3, 2, dtype=dtype, device=device)
    context = torch.randn_like(x)
    _compare(
        original(x, context),
        clone(x, context),
        "fresh polynomial checkpoint",
        axes=(-3,),
    )
    empty = x[:0].detach().requires_grad_(True)
    output = clone(empty, context[:0])
    assert output.shape == (0, 9, 3, 2)
    gradient = torch.autograd.grad(output.sum(), empty)[0]
    assert gradient.shape == empty.shape and gradient.numel() == 0
    assert set(original.state_dict()) == set(clone.state_dict())


@pytest.mark.parity
@pytest.mark.parametrize(
    "frame,mode,layout",
    [
        (False, "self", "nfdc"),
        (False, "cross", "flat"),
        (True, "self", "nfdc"),
        (True, "cross", "flat"),
    ],
)
def test_source_grid_layout_is_prepared_explicitly(frame, mode, layout, dtype, device):
    from equitorch.nn import PolynomialGridNetwork
    from equitorch.convert import convert_polynomial_grid

    cls = _sezm("grid_net").SO3GridNet if frame else _sezm("grid_net").S2GridNet
    source = cls(
        lmax=2,
        mmax=1,
        channels=2,
        n_focus=3,
        mode=mode,
        op_type="branch",
        grid_branches=3,
        dtype=dtype,
        layout=layout,
        trainable=True,
    ).to(device)
    projection = (
        SO3GridProjection("1x0+1x1+1x2", mmax=1, basis="sezm", dtype=dtype)
        if frame
        else ToSphericalGrid(
            "1x0+1x1+1x2",
            mmax=1,
            grid="equiangular",
            projection_scale="e3nn",
            grid_precision=(
                source.projector.theta_resolution,
                source.projector.phi_resolution,
            ),
            dtype=dtype,
        )
    )
    target = PolynomialGridNetwork(
        projection,
        2,
        3,
        mode=mode,
        operation="branch",
        branches=3,
        expand_frames=frame and mode == "cross",
        dtype=dtype,
    ).to(device)
    convert_polynomial_grid(source, target)
    x = torch.randn(3, 7, 3, source.query_channels, dtype=dtype, device=device)
    context = torch.randn_like(x) if mode == "cross" else None

    def prepare(value):
        return value.transpose(-3, -2) if layout == "nfdc" else value.flatten(-2)

    result = source(prepare(x), prepare(context) if context is not None else None)
    expected = (
        result.transpose(-3, -2)
        if layout == "nfdc"
        else result.unflatten(-1, (3, target.output_channels))
    )
    _compare(expected, target(x, context), "explicit source grid layout", axes=(-3,))


@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.parametrize(
    "kind",
    [
        "s2",
        "sep_s2",
        "s2_swiglu",
        "sep_s2_swiglu",
        "sep_s2_square",
        "sep-merge_gates2_swiglu",
    ],
)
def test_original_grid_ffn_actual_training_dropout(kind, dtype, device):
    from equitorch.tests.utils.equiformer_v3 import REF
    from equitorch.nn.models.equiformer_v3 import FeedForwardNetwork
    from equitorch.convert.modules.grid import map_spherical_grid
    from equitorch.convert.models.equiformer import angular_constant

    options = dict(
        num_in_channels=4,
        num_hidden_channels=6,
        num_out_channels=5,
        lmax=2,
        mmax=1,
        activation=kind,
        use_grid_mlp=True,
        grid_resolution_list=[12, 13],
        dropout=0.2,
    )
    with default_dtype(dtype):
        source = REF["transformer_block"].FeedForwardNetwork(**options).to(device)
        target = FeedForwardNetwork(**options).to(device)
    session = ConversionSession(source, target)
    session.common()
    for name in ("so3_linear_1", "so3_linear_2"):
        session.so3_linear(getattr(source, name), getattr(target, name))
    map_spherical_grid(
        session,
        source.so3_grid,
        target.grid_projection,
        storage="flattened",
        normalization="component",
    )
    session.finish(source_constant=angular_constant, target_constant=angular_constant)
    x = torch.randn(3, 9, 4, dtype=dtype, device=device, requires_grad=True)
    state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state() if device == "cuda" else None
    a = source(x)
    torch.random.set_rng_state(state)
    if cuda_state is not None:
        torch.cuda.set_rng_state(cuda_state)
    b = target(x)
    _compare(a, b, "actual GridMLP training dropout")
    ga = torch.autograd.grad(a.square().sum(), x, create_graph=True)[0]
    gb = torch.autograd.grad(b.square().sum(), x, create_graph=True)[0]
    _compare(ga, gb, "actual GridMLP training gradient")
    direction = torch.randn_like(x)
    ha = torch.autograd.grad((ga * direction).sum(), x)[0]
    hb = torch.autograd.grad((gb * direction).sum(), x)[0]
    _compare(ha, hb, "actual GridMLP training HVP", second=True)


@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.parametrize("primary", [False, True])
def test_shared_gate_training_dropout_after_activation_unification(
    primary, dtype, device
):
    from equitorch.tests.utils.equiformer_v3 import REF
    from equitorch.nn.models.equiformer_v3.activation import get_activation, add_dropout

    source = (
        REF["activation"].get_activation("gate", 2, 1, use_m_primary=primary).to(device)
    )
    target = get_activation("gate", 2, 1, 4, use_m_primary=primary).to(device)
    REF["activation"].add_dropout(source, 0.2)
    add_dropout(target, 0.2)
    x = torch.randn(3, 7, 4, dtype=dtype, device=device, requires_grad=True)
    gates = torch.randn(3, 8, dtype=dtype, device=device, requires_grad=True)
    state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state() if device == "cuda" else None
    a = source(x, gates)
    torch.random.set_rng_state(state)
    if cuda_state is not None:
        torch.cuda.set_rng_state(cuda_state)
    b = target(x, gates.unflatten(-1, (2, 4)))
    _compare(a, b, "shared gate actual training dropout")
    variables = (x, gates)
    ga = torch.autograd.grad(a.square().sum(), variables, create_graph=True)
    gb = torch.autograd.grad(b.square().sum(), variables, create_graph=True)
    directions = tuple(torch.randn_like(value) for value in variables)
    ha = torch.autograd.grad(
        sum((u * v).sum() for u, v in zip(ga, directions)), variables
    )
    hb = torch.autograd.grad(
        sum((u * v).sum() for u, v in zip(gb, directions)), variables
    )
    for u, v in zip(ga, gb):
        _compare(u, v, "shared gate training gradient")
    for u, v in zip(ha, hb):
        _compare(u, v, "shared gate training HVP", second=True)
