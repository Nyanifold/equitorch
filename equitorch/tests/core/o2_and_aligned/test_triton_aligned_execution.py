"""Actual source Triton operations, their first-order domain and model use.

Nodes/edge coefficients transform on spherical m, degree copies/C are invariant.
Dense Wigner blocks carry two coefficient axes. Source kernels read only their
declared l=0/1/2 blocks; off-block entries are outside the dense-block action.
Input/parameter comparisons keep L2/Frobenius axes and separately check unused
snapshot parameter None. Source kernel/forward methods are never replaced.
"""

import importlib

import pytest
import torch

from equitorch import Irreps, ChanneledIrreps, SO3ToSO2Aligned, SO2AlignedToSO3
from equitorch.nn._aligned_execution import (
    validate_aligned_execution,
    gather_aligned_pair,
    inverse_aligned_edges,
)
from equitorch.nn.models.fairchem import eSCNMDBackbone, FairchemGradientModel
from equitorch.convert.models.fairchem import convert_weights, convert_gradient_model
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry, nequip as utils
from equitorch.tests.utils.fairchem import RefBackbone, RefData
from equitorch.tests.utils.uma_expert_backbone_helpers import _data, _basis

from equitorch.tests.utils.triton_aligned_execution_helpers import (
    _inputs as _inputs,
)

dtype = symmetry.dtype


def _source():
    return importlib.import_module("fairchem.core.models.uma.triton")


@pytest.mark.backend
@pytest.mark.triton
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("C,E", [(4, 7), (128, 7), (4, 2057)])
@pytest.mark.parametrize("inverse", [False, True])
def test_actual_triton_forward_and_first_input_matrix_gradients(C, E, inverse, dtype):
    nodes, edges, matrix = _inputs(dtype, C, E)
    spec = ChanneledIrreps(Irreps("1x0+1x1+1x2"), C if inverse else 2 * C)
    plan = (SO2AlignedToSO3(spec, 2) if inverse else SO3ToSO2Aligned(spec, 2)).cuda()
    validate_aligned_execution(plan, "triton_l2")
    if inverse:
        value = torch.randn(E, 9, C, dtype=dtype, device="cuda", requires_grad=True)
        a = _source().UMASFastGPUPermuteWignerInvEdgeToNode.apply(value, matrix)
        b = inverse_aligned_edges(plan, value, matrix, execution="triton_l2")
        definition = inverse_aligned_edges(plan, value, matrix, execution="torch")
    else:
        value = nodes
        a = _source().UMASFastGPUNodeToEdgeWignerPermute.apply(value, edges, matrix)
        b = gather_aligned_pair(plan, value, edges, matrix, execution="triton_l2")
        definition = gather_aligned_pair(plan, value, edges, matrix, execution="torch")
    _compare(a, b, "actual Triton execution", representation_axes=(1,))
    _compare(
        definition, b, "Triton versus shared aligned math", representation_axes=(1,)
    )
    probe = torch.randn_like(a)
    gradients = [
        torch.autograd.grad((v * probe).sum(), (value, matrix))
        for v in (a, b, definition)
    ]
    for index, (s, t, reference) in enumerate(zip(*gradients)):
        axes = (1,) if index == 0 else (1, 2)
        _compare(s, t, "actual Triton first VJP", representation_axes=axes)
        _compare(reference, t, "Triton first VJP math", representation_axes=axes)


def _pair(dtype, ff_type="spectral"):
    from fairchem.core.units.mlip_unit.api.inference import InferenceSettings

    args = dict(
        sphere_channels=4,
        hidden_channels=5,
        edge_channels=3,
        num_distance_basis=4,
        max_num_elements=10,
        num_layers=2,
        lmax=2,
        mmax=2,
        use_dataset_embedding=False,
        ff_type=ff_type,
        otf_graph=False,
    )
    with utils.default_dtype(dtype):
        source = (
            RefBackbone(
                **args,
                execution_mode="umas_fast_gpu",
                radius_pbc_version=1,
                max_neighbors=20,
            )
            .cuda()
            .eval()
        )
        source.prepare_for_inference(
            None,
            InferenceSettings(
                activation_checkpointing=False,
                merge_mole=True,
                base_precision_dtype=dtype,
            ),
        )
        target = (
            eSCNMDBackbone(
                **args,
                radial_execution="snapshot",
                so2_weight_state="snapshot",
                aligned_execution="triton_l2",
            )
            .cuda()
            .eval()
        )
    return source, target, convert_weights(source, target)


@pytest.mark.backend
@pytest.mark.triton
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("ff_type", ["spectral", "grid"])
def test_actual_prepared_gpu_backbone_first_derivatives(ff_type, dtype):
    source, target, report = _pair(dtype, ff_type)
    assert report.complete
    data, basis = _data(dtype, "cuda"), _basis(dtype, "cuda")
    x = data["pos"].detach().requires_grad_()

    def call(module, reference):
        graph = dict(data, pos=x)
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(698)
            if reference:
                return module(RefData(**graph))["node_embedding"]
            graph["unit_shifts"] = -graph.pop("cell_offsets")
            return basis(module(graph)["node_embedding"])

    a, b = call(source, True), call(target, False)
    _compare(
        a[:, :, None],
        b[:, :, None],
        "actual prepared GPU backbone",
        representation_axes=(-3,),
    )
    probe = torch.randn_like(a)
    sp = source.blocks[0].edge_wise.so2_conv_1
    tp = target.blocks[0].edge_wise.so2_conv_1
    sa = torch.autograd.grad(
        (a * probe).sum(),
        (x, sp.fc_m0.weight, sp.so2_m_conv[0].fc.weight),
        allow_unused=True,
    )
    tb = torch.autograd.grad(
        (b * probe).sum(),
        (x, tp.fc_m0.weight, tp.so2_m_conv[0].fc.weights),
        allow_unused=True,
    )
    assert sa[-1] is tb[-1] is None
    for index, (s, t) in enumerate(zip(sa[:-1], tb[:-1])):
        _compare(
            s,
            t,
            "actual GPU backbone first gradients",
            representation_axes=(-1,) if index == 0 else (0, 1),
        )


@pytest.mark.backend
@pytest.mark.triton
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_actual_gpu_eval_force_stress_profile(dtype):
    from equitorch.tests.utils.dataset_expert_model_helpers import OriginalModel
    from equitorch.tests.utils.uma_physical_contracts_helpers import (
        _data as physical_data,
        _native_data,
        _outputs,
        _compare_outputs,
    )

    source_backbone, target_backbone, _ = _pair(dtype)
    for backbone in (source_backbone, target_backbone):
        cfg = backbone.regress_config
        cfg.direct_forces, cfg.forces, cfg.stress = False, True, True
        cfg.direct_stress = cfg.hessian = False
    cls = importlib.import_module("fairchem.core.models.uma.escn_md").MLP_EFS_Head
    with utils.default_dtype(dtype):
        source = (
            OriginalModel(source_backbone, cls(source_backbone, wrap_property=False))
            .cuda()
            .eval()
        )
        target = FairchemGradientModel(target_backbone).cuda().eval()
    convert_gradient_model(source, target)
    data = physical_data(dtype, "cuda")
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(699)
        a = source(RefData(**data))
        torch.manual_seed(699)
        b = _outputs(target(_native_data(data)))
    _compare_outputs(a, b, dtype, "cuda")


@pytest.mark.backend
@pytest.mark.triton
def test_triton_constructor_domain_is_explicit():
    for spec, M, order in (
        ("1x0+1x1+1x2", 1, "m_block"),
        ("2x0+1x1+1x2", 2, "m_block"),
        ("1x0+1x1+1x2", 2, "l_major"),
    ):
        plan = SO3ToSO2Aligned(ChanneledIrreps(Irreps(spec), 8), M, order=order)
        with pytest.raises(ValueError):
            validate_aligned_execution(plan, "triton_l2")
    with pytest.raises(ValueError, match="power-of-two"):
        validate_aligned_execution(
            SO2AlignedToSO3(ChanneledIrreps(Irreps("1x0+1x1+1x2"), 3), 2), "triton_l2"
        )


@pytest.mark.backend
@pytest.mark.triton
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_native_triton_live_hessian_and_source_channel_assertion():
    nodes, edges, matrix = _inputs(torch.float64, 4, 7)
    plan = SO3ToSO2Aligned(ChanneledIrreps(Irreps("1x0+1x1+1x2"), 8), 2).cuda()
    actual = gather_aligned_pair(plan, nodes, edges, matrix, execution="triton_l2")
    expected = gather_aligned_pair(plan, nodes, edges, matrix, execution="torch")
    gradients = [
        torch.autograd.grad(v.square().sum(), (nodes, matrix), create_graph=True)
        for v in (expected, actual)
    ]
    hs = [
        torch.autograd.grad(sum(g.sum() for g in group), (nodes, matrix))
        for group in gradients
    ]
    for index, (a, b) in enumerate(zip(*hs)):
        _compare(
            a,
            b,
            "native fused full Hessian",
            second=True,
            representation_axes=(1,) if index == 0 else (1, 2),
        )
    odd = nodes[:, :, :3].detach().requires_grad_()
    source = _source().UMASFastGPUNodeToEdgeWignerPermute.apply(odd, edges, matrix)
    with pytest.raises(AssertionError):
        torch.autograd.grad(source.sum(), odd)


@pytest.mark.backend
@pytest.mark.compile
@pytest.mark.triton
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_native_triton_cuda_compile(dtype):
    source, target, _ = _pair(dtype)
    data = _data(dtype, "cuda")
    data["unit_shifts"] = -data.pop("cell_offsets")
    data["pos"] = data["pos"].detach().requires_grad_()
    compiled = torch.compile(target, fullgraph=True, dynamic=False)

    def call(module):
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(700)
            return module(dict(data))["node_embedding"]

    call(compiled)
    a, b = call(target), call(compiled)
    _compare(
        a[:, :, None],
        b[:, :, None],
        "compiled actual Triton backbone",
        representation_axes=(-3,),
    )
    probe = torch.randn_like(a)
    weight = target.blocks[0].edge_wise.so2_conv_1.fc_m0.weight
    gradients = [
        torch.autograd.grad((value * probe).sum(), (data["pos"], weight))
        for value in (a, b)
    ]
    for index, (u, v) in enumerate(zip(*gradients)):
        _compare(
            u,
            v,
            "compiled Triton first gradients",
            representation_axes=(-1,) if index == 0 else (0, 1),
        )


@pytest.mark.backend
@pytest.mark.triton
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.xfail(
    strict=True,
    reason="Original fused gather backward does not retain the full mixed input/Wigner Hessian",
)
def test_original_source_gather_full_hessian_pending():
    nodes, edges, matrix = _inputs(torch.float64, 4, 7)
    plan = SO3ToSO2Aligned(ChanneledIrreps(Irreps("1x0+1x1+1x2"), 8), 2).cuda()
    source = _source().UMASFastGPUNodeToEdgeWignerPermute.apply(nodes, edges, matrix)
    expected = gather_aligned_pair(plan, nodes, edges, matrix, execution="torch")
    gradients = [
        torch.autograd.grad(value.square().sum(), (nodes, matrix), create_graph=True)
        for value in (expected, source)
    ]
    hvps = [
        torch.autograd.grad(
            sum(g.sum() for g in group), (nodes, matrix), allow_unused=True
        )
        for group in gradients
    ]
    _compare(
        hvps[0][0],
        hvps[1][0],
        "original gather full input Hessian",
        second=True,
        representation_axes=(1,),
    )


@pytest.mark.backend
@pytest.mark.triton
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_shared_math_hessian_matches_actual_source_first_vjp_finite_differences():
    nodes, edges, matrix = _inputs(torch.float64, 4, 7)
    plan = SO3ToSO2Aligned(ChanneledIrreps(Irreps("1x0+1x1+1x2"), 8), 2).cuda()
    value = gather_aligned_pair(plan, nodes, edges, matrix, execution="torch")
    gradient = torch.autograd.grad(
        value.square().sum(), (nodes, matrix), create_graph=True
    )
    for _ in range(3):
        tangent = (torch.randn_like(nodes), torch.randn_like(matrix))
        expected = torch.autograd.grad(
            sum((g * v).sum() for g, v in zip(gradient, tangent)),
            (nodes, matrix),
            retain_graph=True,
        )
        pairs = []
        step = 1e-5
        for sign in (-1, 1):
            x = (nodes.detach() + sign * step * tangent[0]).requires_grad_()
            w = (matrix.detach() + sign * step * tangent[1]).requires_grad_()
            y = _source().UMASFastGPUNodeToEdgeWignerPermute.apply(x, edges, w)
            pairs.append(torch.autograd.grad(y.square().sum(), (x, w)))
        for index, (a, lo, hi) in enumerate(zip(expected, pairs[0], pairs[1])):
            _compare(
                a,
                (hi - lo) / (2 * step),
                "actual source first VJP finite-difference Hessian",
                second=True,
                representation_axes=(1,) if index == 0 else (1, 2),
            )
