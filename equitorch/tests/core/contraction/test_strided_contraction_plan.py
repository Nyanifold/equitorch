"""Actual strided source contractions with canonical copies and path freedom.

Each coefficient axis carries its declared O(3)/SO(3) action; channels, graph
indices and scalar parameters are invariant. Input covectors/HVPs transform as
features for transported scalar objectives. Source parameters compare in their
actual coordinate space. Every comparison uses representation L2 and worst
samples; repeated paths must retain their independent optimization coordinates.
"""

import copy
import pytest
import torch
from e3nn import o3

from equitorch.nn.models.allegro.contracter import Contracter
from equitorch.convert.models.allegro import convert_contracter
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.tests.utils.allegro import RefContracter, default_dtype
from equitorch.tests.utils.metrics import _compare, _record_metrics, _METRICS  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


def _case(kind):
    if kind == "single":
        return ("1x0e", "1x1o", "1x1o"), None
    specs = ("1x1o + 1x0e + 1x1o", "1x2e + 1x0e + 1x1o", "1x1o + 1x0e + 1x1o + 1x2e")
    paths = [(0, 1, 0), (2, 1, 2), (0, 1, 0)] if kind == "duplicate_paths" else None
    return specs, paths


def _pair(kind, coupled, normalization, dtype, device):
    specs, paths = _case(kind)
    with default_dtype(dtype):
        source = RefContracter(
            *(o3.Irreps(spec) for spec in specs),
            3,
            instructions=paths,
            path_channel_coupling=coupled,
            irrep_normalization=normalization,
        ).to(device)
        target = Contracter(
            *specs,
            3,
            instructions=paths,
            path_channel_coupling=coupled,
            irrep_normalization=normalization,
        ).to(device)
    report = convert_contracter(source, target)
    assert report.complete
    return source, target, report


def _source_features(value, plan):
    return (
        value.index_select(-2, torch.tensor(plan.from_canonical, device=value.device))
        .transpose(-1, -2)
        .contiguous()
    )


@pytest.mark.contract
def test_strided_parameter_map_compiled_joint_three_hvps(dtype, device):
    from equitorch.tests.utils.harness import _joint

    source, target, report = _pair("duplicate_paths", True, "component", dtype, device)
    transform = next(
        item.apply for item in report.transforms if item.target == "weights"
    )
    # The actual Source occurrence order and target path fans define this map.
    from equitorch.convert.modules.strided import ContracterConversionPlan

    plan = ContracterConversionPlan(source, target)
    assert sorted(plan.source_indices) == list(range(source.num_paths))
    matrix = torch.nn.functional.one_hot(
        torch.tensor(plan.source_indices, device=device), source.num_paths
    ).to(dtype)
    matrix = matrix * matrix.new_tensor(plan.scales)[:, None]
    control = torch.randn_like(target.weights)

    def actual(value, tensor):
        return transform(value) * tensor

    def definition(value, tensor):
        return (value.reshape(target.weights.shape) @ matrix.T) * tensor

    _joint(
        actual,
        definition,
        (source.weights, control),
        (-2, -1),
        (tuple(range(source.weights.ndim)), tuple(range(control.ndim))),
        "strided executable parameter map",
    )


@pytest.mark.contract
@pytest.mark.parametrize("kind", ["blocks", "duplicate_paths", "single"])
@pytest.mark.parametrize("coupled", [False, True])
@pytest.mark.parametrize("normalization", [None, "component"])
def test_actual_copy_occurrence_contraction(
    kind, coupled, normalization, dtype, device
):
    torch.manual_seed(714)
    source, target, report = _pair(kind, coupled, normalization, dtype, device)
    E, N, C = 7, 4, 3
    x = torch.randn(
        E, target.base_dim1, C, dtype=dtype, device=device, requires_grad=True
    )
    y = torch.randn(
        N, target.base_dim2, C, dtype=dtype, device=device, requires_grad=True
    )
    indices = torch.tensor([0, 1, 3, 0, 2, 1, 3], device=device)
    order = torch.tensor(target.input_orders[2].to_canonical, device=device)

    def reference(m, a, b):
        return (
            m(
                _source_features(a, target.input_orders[0]),
                _source_features(b, target.input_orders[1]),
                indices,
            )
            .transpose(1, 2)
            .index_select(1, order)
        )

    a, b = reference(source, x, y), target(x, y, indices)
    _compare(a, b, "actual copy/path forward", representation_axes=(-2,))
    probe = torch.randn_like(a)

    def loss(out):
        return ((out * probe).sum() / 20).sin() + 0.03 * out.square().sum()

    ga = torch.autograd.grad(loss(a), (x, y), create_graph=True)
    gb = torch.autograd.grad(loss(b), (x, y), create_graph=True)
    for left, right in zip(ga, gb):
        _compare(left, right, "strided input gradient", representation_axes=(-2,))
    for _ in range(3):
        directions = (torch.randn_like(x), torch.randn_like(y))
        ha = torch.autograd.grad(
            sum((g * d).sum() for g, d in zip(ga, directions)),
            (x, y),
            retain_graph=True,
        )
        hb = torch.autograd.grad(
            sum((g * d).sum() for g, d in zip(gb, directions)),
            (x, y),
            retain_graph=True,
        )
        for left, right in zip(ha, hb):
            _compare(
                left, right, "strided input HVP", second=True, representation_axes=(-2,)
            )
    packed = torch.cat((x.detach().flatten(), y.detach().flatten())).requires_grad_(
        True
    )

    def unpack(value):
        return value[: x.numel()].reshape(x.shape), value[x.numel() :].reshape(y.shape)

    metrics = parameter_gradient_check(
        report,
        source,
        target,
        variable=packed,
        reference_objective=lambda m, v: loss(reference(m, *unpack(v))),
        target_objective=lambda m, v: loss(m(*unpack(v), indices)),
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
    assert target.weights.numel() == source.weights.numel()
    if kind == "duplicate_paths":
        assert len(target.tp.plan.weight_paths) == 2 and target.num_paths == 3
    for clone in (
        copy.deepcopy(target),
        Contracter(
            *_case(kind)[0],
            3,
            instructions=_case(kind)[1],
            path_channel_coupling=coupled,
            irrep_normalization=normalization,
        ).to(device=device, dtype=dtype),
    ):
        clone.load_state_dict(target.state_dict())
        _compare(
            b, clone(x, y, indices), "strided state/copy", representation_axes=(-2,)
        )


@pytest.mark.contract
def test_copy_plan_o3_covariance_and_parameter_sharing(dtype, device):
    _, model, _ = _pair("duplicate_paths", False, None, dtype, device)
    x = torch.randn(5, model.base_dim1, 3, dtype=dtype, device=device)
    y = torch.randn(4, model.base_dim2, 3, dtype=dtype, device=device)
    indices = torch.tensor([0, 1, 3, 0, 2], device=device)
    out = model(x, y, indices)
    for improper in (False, True):
        expected = symmetry.rotate_features(out, model.irreps_out, improper=improper)
        result = model(
            symmetry.rotate_features(x, model.irreps_in1, improper=improper),
            symmetry.rotate_features(y, model.irreps_in2, improper=improper),
            indices,
        )
        _compare(expected, result, "strided O3 covariance", representation_axes=(-2,))
    before = model.weights.detach().clone()
    with torch.no_grad():
        model.weights[0] += 0.2
        model.weights[1] -= 0.2
    _compare(
        out,
        model(x, y, indices),
        "duplicate-path null coordinate",
        representation_axes=(-2,),
    )
    with torch.no_grad():
        model.weights.copy_(before)


@pytest.mark.contract
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("coupled", [False, True])
def test_copy_path_fullgraph(coupled, dtype):
    torch._dynamo.reset()
    _, model, _ = _pair("duplicate_paths", coupled, None, dtype, "cuda")
    x = torch.randn(
        5, model.base_dim1, 3, dtype=dtype, device="cuda", requires_grad=True
    )
    y = torch.randn(
        4, model.base_dim2, 3, dtype=dtype, device="cuda", requires_grad=True
    )
    indices = torch.tensor([0, 1, 3, 0, 2], device="cuda")
    compiled = torch.compile(model, fullgraph=True, dynamic=False)
    compiled(x, y, indices)
    a, b = model(x, y, indices), compiled(x, y, indices)
    _compare(a, b, "compiled copy-path forward", representation_axes=(-2,))
    probe = torch.randn_like(a)
    ga = torch.autograd.grad((a * probe).sum(), (x, y, model.weights))
    gb = torch.autograd.grad((b * probe).sum(), (x, y, model.weights))
    for i, (left, right) in enumerate(zip(ga, gb)):
        _compare(
            left,
            right,
            "compiled copy-path gradient",
            representation_axes=(-2,) if i < 2 else tuple(range(left.ndim)),
        )


@pytest.mark.contract
@pytest.mark.parametrize(
    "problem", ["channels", "multiplicity", "range", "selection", "empty"]
)
def test_invalid_strided_domains_rejected(problem):
    specs = ("1x0e", "1x0e", "1x0e")
    channels, paths = 3, None
    if problem == "channels":
        channels = True
    elif problem == "multiplicity":
        specs = ("2x0e", "1x0e", "1x0e")
    elif problem == "range":
        paths = [(0, 1, 0)]
    elif problem == "selection":
        specs = ("1x0e", "1x0e", "1x1o")
        paths = [(0, 0, 0)]
    else:
        paths = []
    with pytest.raises(ValueError):
        Contracter(*specs, channels, instructions=paths)


@pytest.mark.contract
def test_order_parser_retains_zero_duplicate_and_unsorted_blocks():
    from equitorch.irreps import IrrepsOrderPlan

    plan = IrrepsOrderPlan.from_spec("1x1o + 0x2e + 1x0e + 1x1o")
    assert [mul for mul, _ in plan.blocks] == [1, 0, 1, 1]
    assert plan.copy_ranges[-1] == (1, 2)
    assert len(plan.to_canonical) == 7


@pytest.mark.contract
def test_path_occurrence_mismatch_is_transactional():
    from equitorch.convert import ConversionError

    specs, _ = _case("duplicate_paths")
    source = RefContracter(
        *(o3.Irreps(spec) for spec in specs), 3, instructions=[(0, 1, 0)]
    )
    target = Contracter(*specs, 3, instructions=[(2, 1, 2)])
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ConversionError, match="occurrences"):
        convert_contracter(source, target)
    assert all(
        torch.equal(before[name], value) for name, value in target.state_dict().items()
    )


@pytest.mark.contract
def test_empty_gathered_edge_axis(dtype, device):
    _, model, _ = _pair("duplicate_paths", False, None, dtype, device)
    x = torch.empty(
        0, model.base_dim1, 3, dtype=dtype, device=device, requires_grad=True
    )
    y = torch.randn(
        4, model.base_dim2, 3, dtype=dtype, device=device, requires_grad=True
    )
    indices = torch.empty(0, dtype=torch.long, device=device)
    output = model(x, y, indices)
    assert output.shape == (0, model.base_dim_out, 3)
    gx, gy = torch.autograd.grad(output.sum(), (x, y), create_graph=True)
    assert gx.shape == x.shape
    _compare(
        torch.zeros_like(y),
        gy,
        "empty gathered-domain derivative",
        representation_axes=(-2,),
    )
