"""Raw V2 blocks survive polynomial construction, rounding and fixed routing.

Feature copies/C and route scales are invariant; component axes carry O(3).
Energy is invariant; force/edge gradients/HVPs are Cartesian vectors; stress
carries both Cartesian axes. Exact original classes are used without replacing
forward/backend. Source-coordinate parameter 3HVP/mixed use Frobenius errors.
"""

import copy
import importlib

import pytest
import torch
from e3nn.o3 import Irreps as SourceIrreps

from equitorch import Irreps
from equitorch.irreps import CopyRoute, IrrepsOrderPlan
from equitorch.nn import IrrepsRoute
from equitorch.nn.models.ggnn.v2 import nonlinearity
from equitorch.convert import ConversionError
from equitorch.convert.models.ggnn import convert_weights, verify_conversion
from equitorch.convert.models.ggnn_v2 import _skip
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.tests.utils.ggnn_v2_helpers import configuration, build, data
from equitorch.tests.utils.metrics import _compare, _METRICS, _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry
from equitorch.tests.utils.ggnn import import_reference_equflash_v2

dtype, device = symmetry.dtype, symmetry.device
_PROFILES = [
    ("3x0e+3x0e+3x1o", 1.0, "equflash", "identity"),
    ("3x0e+3x0e+3x1o", 1.0, "equflash", "linear"),
    ("3x1o+3x0e+3x0e", 1.0, "nequip", "linear"),
    ("2x0e+2x0e+2x1o", 0.75, "equflash", "linear"),
]


@pytest.mark.contract
@pytest.mark.parametrize("spec,scale,architecture,skip", _PROFILES)
def test_actual_raw_v2_network_polynomials(
    spec, scale, architecture, skip, dtype, device
):
    torch.manual_seed(642)
    cfg = configuration("full", "symmetric_contraction", architecture, "feedforward")
    cfg["irreps_manual"] = ["3x0e", spec, "3x0e"]
    cfg["interaction_kwargs"]["sc_type"] = skip
    if scale != 1:
        cfg["interaction_kwargs"]["nonlinear_kwargs"]["irreps_scale"] = scale
        cfg["feedforward_kwargs"]["nonlinear_kwargs"]["irreps_scale"] = scale
    source, target = build(cfg, dtype, device)
    assert len(target.declaration_orders[1].blocks) == 3
    assert target.declaration_orders[1].canonical_irreps == Irreps(spec)
    report = convert_weights(source, target)
    assert report.complete
    actual = SourceIrreps(spec)
    expected = Irreps([(1, (ir.l, ir.p)) for _, ir in actual])
    assert target.interaction_blocks[0].nonlinear.contraction.irreps_in == expected
    C = int(actual[0][0] * scale)
    assert target.interaction_blocks[0].nonlinear.C == C
    graph = data(dtype, device)

    def energy(module, edges):
        values = module.node_embedding(dict(graph, edge_vec=edges))
        values = module.edge_embedding(values)
        for block, ffn in zip(module.interaction_blocks, module.ff_blocks):
            values = ffn(block(values))
        e = module.atomic_reduce(values)["total_energy"]
        return e.sum().sin() + 0.03 * e.square().sum()

    check = parameter_gradient_check(
        report,
        source,
        target,
        variable=graph["edge_vec"],
        reference_objective=energy,
        target_objective=energy,
        parameter_hvp_projections=3,
    )
    verified = verify_conversion(source, target, graph, parameter_check=check)
    assert verified.fully_verified and not verified.not_checked
    _METRICS.extend(
        dict(
            name=k,
            dtype=str(dtype),
            worst_l2=v.worst_l2,
            reference_norm=v.reference_norm,
        )
        for k, v in verified.comparisons.items()
    )
    restored = copy.deepcopy(target)
    restored.load_state_dict(target.state_dict(), strict=True)
    _compare(
        target.forward_energy(dict(graph))["total_energy"],
        restored.forward_energy(dict(graph))["total_energy"],
        "raw V2 checkpoint",
        representation_axes=(),
    )


@pytest.mark.contract
def test_raw_scale_rounds_each_original_term_before_merge():
    # Source int(2*.75)+int(2*.75)=2 differs from int((2+2)*.75)=3.
    model = nonlinearity(
        "symmetric_contraction",
        "2x0e+2x0e+2x1o",
        {"irreps_scale": 0.75, "contraction_degree": 2},
    )
    assert model.C == 1
    assert model.irreps_in == Irreps("2x0e+1x1o")
    assert model.contraction.irreps_in == Irreps("2x0e+1x1o")


@pytest.mark.contract
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_raw_scalar_profile_complete_native_fullgraph(dtype):
    torch.manual_seed(519)
    cfg = configuration("full", "symmetric_contraction", "equflash", "feedforward")
    cfg["irreps_manual"] = ["3x0e", "3x0e+3x0e+3x1o", "3x0e"]
    source, target = build(cfg, dtype, "cuda")
    assert convert_weights(source, target).complete
    graph = data(dtype, "cuda")
    x = graph["edge_vec"].detach().requires_grad_()
    torch._dynamo.reset()

    def call(edges):
        return target.forward_energy(dict(graph, edge_vec=edges))["total_energy"]

    compiled = torch.compile(call, fullgraph=True, dynamic=False)
    compiled(x)
    a, b = call(x), compiled(x)
    _compare(a, b, "raw profile compiled energy", representation_axes=())
    variables = (x, *[p for p in target.parameters() if p.requires_grad])
    ga = torch.autograd.grad(a.square().sum(), variables)
    gb = torch.autograd.grad(b.square().sum(), variables)
    for i, (u, v) in enumerate(zip(ga, gb)):
        _compare(
            u,
            v,
            "raw profile compiled input/parameter gradient",
            representation_axes=(-1,) if i == 0 else tuple(range(u.ndim)),
        )


@pytest.mark.contract
@pytest.mark.parametrize("architecture", ["equflash", "nequip"])
def test_source_raw_vector_producer_mismatch_is_rejected(architecture):
    cfg = configuration("full", "symmetric_contraction", architecture, "feedforward")
    cfg["irreps_manual"] = ["2x0e", "2x0e+2x1o+2x1o", "2x0e"]
    cfg["interaction_kwargs"]["sc_type"] = "linear"
    source, target = build(cfg, torch.float64, "cpu")
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ConversionError, match="producer storage") as caught:
        convert_weights(source, target)
    assert caught.value.report.unsupported
    assert all(torch.equal(v, target.state_dict()[k]) for k, v in before.items())


@pytest.mark.contract
@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Original CUDA module witness"
)
def test_original_raw_vector_connection_has_a_rotation_witness(record_property):
    torch.manual_seed(800)
    cfg = configuration("full", "symmetric_contraction", "equflash", "identity")
    cfg["irreps_manual"] = ["2x0e", "2x0e+2x1o+2x1o", "2x0e"]
    cfg["interaction_kwargs"]["sc_type"] = "linear"
    source, _ = build(cfg, torch.float64, "cuda")
    original = source.interaction_blocks[0].nonlinear
    # The actual producing Linear uses simplified ir_mul storage.
    incoming = Irreps(str(source.interaction_blocks[0].self_interaction_2.irreps_out))
    outplan = IrrepsOrderPlan(original.irreps_out, storage="ir_mul")
    outgoing = outplan.canonical_irreps
    indices = torch.tensor(outplan.to_canonical, device="cuda")
    x = torch.randn(4, incoming.dim, dtype=torch.float64, device="cuda") * 0.2
    a = original(symmetry.rotate_features(x, incoming)).index_select(-1, indices)
    b = symmetry.rotate_features(original(x).index_select(-1, indices), outgoing)
    error = float(torch.linalg.vector_norm((a - b).detach(), dim=-1).max())
    record_property("original_raw_vector_rotation_worst_l2", error)
    assert error > 1e-3


def _original_skip(first, last):
    import_reference_equflash_v2()
    cls = importlib.import_module("GGNN.model.EquFlashV2.nn.skip").SkipId
    return cls(SourceIrreps(first), SourceIrreps(last))


@pytest.mark.contract
def test_nonleading_source_copy_route_and_target_equality(dtype, device):
    source = _original_skip("2x0e+2x1o+2x1o", "2x1o").to(device)
    source.proj.idx.copy_(torch.arange(8, 14, device=device))
    first, last = Irreps("2x0e+4x1o"), Irreps("2x1o")
    ir = last[0][1]
    target = IrrepsRoute(first, last, [CopyRoute(ir, 2, 0), CopyRoute(ir, 3, 1)]).to(
        device
    )
    _skip(source, target)
    incoming = IrrepsOrderPlan(source.irreps_in, storage="ir_mul")
    idx = torch.tensor(incoming.from_canonical, device=device)
    x = torch.randn(4, first.dim, dtype=dtype, device=device, requires_grad=True)
    a, b = source(x.index_select(-1, idx)), target(x)
    _compare(a, b, "actual nonleading copy route", representation_axes=(-1,))
    ga = torch.autograd.grad(a.square().sum().sin(), x, create_graph=True)[0]
    gb = torch.autograd.grad(b.square().sum().sin(), x, create_graph=True)[0]
    _compare(ga, gb, "nonleading route gradient", representation_axes=(-1,))
    tangent = torch.randn_like(x)
    _compare(
        torch.autograd.grad((ga * tangent).sum(), x)[0],
        torch.autograd.grad((gb * tangent).sum(), x)[0],
        "nonleading route HVP",
        second=True,
        representation_axes=(-1,),
    )
    with pytest.raises(ValueError, match="routing differs"):
        _skip(source, IrrepsRoute(first, last))
    summed = IrrepsRoute(
        first,
        last,
        [CopyRoute(ir, 2, 0, 0.5), CopyRoute(ir, 2, 0, 0.5), CopyRoute(ir, 3, 1)],
    )
    _skip(source, summed)


@pytest.mark.contract
@pytest.mark.parametrize(
    "problem", ["split_copy", "wrong_m", "duplicate_up", "dtype", "rank"]
)
def test_original_skip_invalid_indices_reject(problem):
    if problem == "duplicate_up":
        source = _original_skip("2x0e", "2x0e+2x1o")
        source.proj.idx.copy_(torch.tensor([0, 0]))
        target = IrrepsRoute(Irreps("2x0e"), Irreps("2x0e+2x1o"))
    else:
        source = _original_skip("2x0e+2x1o+2x1o", "2x1o")
        target = IrrepsRoute(Irreps("2x0e+4x1o"), Irreps("2x1o"))
        if problem == "split_copy":
            source.proj.idx[2] = 10
        elif problem == "wrong_m":
            source.proj.idx[0] = 4
        elif problem == "dtype":
            source.proj.idx = source.proj.idx.float()
        else:
            source.proj.idx = source.proj.idx.reshape(2, 3)
    with pytest.raises(ValueError, match="indices|projection"):
        _skip(source, target)


@pytest.mark.contract
def test_routing_mismatch_is_transactional_in_whole_conversion():
    cfg = configuration("full", "symmetric_contraction", "equflash", "identity")
    source, target = build(cfg, torch.float64, "cpu")
    first = target.interaction_blocks[0]
    routes = [
        CopyRoute(r.irrep, r.source, r.destination, 2.0)
        for r in first.skip_con.plan.routes
    ]
    first.skip_con = IrrepsRoute(first.irreps_in, first.irreps_out, routes)
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ConversionError, match="routing differs") as caught:
        convert_weights(source, target)
    assert caught.value.report.unsupported
    assert all(torch.equal(v, target.state_dict()[k]) for k, v in before.items())
