"""Fused forward with live higher VJPs, JVPs and physical-loss derivatives.

Feature pairs carry SO(2); Wigner blocks carry two coefficient axes; all
degree/channel copies and parameter coordinates are invariant. Joint feature/
matrix HVPs retain both input domains and full Frobenius axes. Full backbone
features carry spherical m, positions/covectors Cartesian coordinates. Source
PyTorch prepared modules are untouched higher-AD oracles; the separately
reproduced Source fused mixed-Hessian defect is not used as a numeric oracle.
"""

import importlib

import pytest
import torch

from equitorch import Irreps, ChanneledIrreps, SO3ToSO2Aligned, SO2AlignedToSO3
from equitorch.nn._aligned_execution import (
    gather_aligned_pair,
    inverse_aligned_edges,
    validate_aligned_execution,
)
from equitorch.tests.utils.triton_aligned_execution_helpers import _inputs
from equitorch.tests.utils.metrics import _compare, _check, _METRICS, _record_metrics  # noqa: F401
from equitorch.tests.utils.prepared_uma_pytorch_helpers import _pair, _calls
from equitorch.tests.utils.uma_expert_backbone_helpers import _data
from equitorch.tests.utils import symmetry, nequip as utils

dtype = symmetry.dtype


def _operator(dtype, inverse):
    nodes, edges, matrix = _inputs(dtype, 4, 7)
    value = (
        torch.randn(7, 9, 4, dtype=dtype, device="cuda", requires_grad=True)
        if inverse
        else nodes
    )
    spec = ChanneledIrreps(Irreps("1x0+1x1+1x2"), 4 if inverse else 8)
    plan = (SO2AlignedToSO3(spec, 2) if inverse else SO3ToSO2Aligned(spec, 2)).cuda()
    validate_aligned_execution(plan, "triton_l2")

    def run(x, w, mode):
        return (
            inverse_aligned_edges(plan, x, w, execution=mode)
            if inverse
            else gather_aligned_pair(plan, x, edges, w, execution=mode)
        )

    return value, matrix, run


@pytest.mark.higher_ad
@pytest.mark.triton
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("inverse", [False, True])
def test_joint_three_hvps_mixed_and_eager_forward_over_reverse(inverse, dtype):
    torch.manual_seed(795)
    x, w, run = _operator(dtype, inverse)
    probe = torch.randn_like(run(x, w, "torch"))

    def loss(a, b, mode):
        y = run(a, b, mode)
        return ((y * probe).sum() * y.new_tensor(0.1)).sin() + y.new_tensor(
            0.03
        ) * y.square().sum()

    gradients = [
        torch.autograd.grad(loss(x, w, mode), (x, w), create_graph=True)
        for mode in ("torch", "triton_l2")
    ]
    for index, (a, b) in enumerate(zip(*gradients)):
        _compare(
            a,
            b,
            "live fused input/matrix gradient",
            representation_axes=(1,) if index == 0 else (1, 2),
        )
    for _ in range(3):
        tangent = (torch.randn_like(x), torch.randn_like(w))
        values = [
            torch.autograd.grad(
                sum((g * v).sum() for g, v in zip(group, tangent)),
                (x, w),
                retain_graph=True,
            )
            for group in gradients
        ]
        for index, (a, b) in enumerate(zip(*values)):
            _compare(
                a,
                b,
                "joint fused three HVP",
                second=True,
                representation_axes=(1,) if index == 0 else (1, 2),
            )
    tangent = (torch.randn_like(x), torch.randn_like(w))
    primals = (x.detach(), w.detach())
    forwards = [
        torch.func.jvp(lambda a, b: run(a, b, mode), primals, tangent)[1]
        for mode in ("torch", "triton_l2")
    ]
    _compare(*forwards, "fused eager joint JVP", representation_axes=(1,))
    hvps = []
    for mode in ("torch", "triton_l2"):
        gradient = torch.func.grad(lambda a, b: loss(a, b, mode), argnums=(0, 1))
        hvps.append(torch.func.jvp(gradient, primals, tangent)[1])
    for index, (a, b) in enumerate(zip(*hvps)):
        _compare(
            a,
            b,
            "fused eager forward over reverse",
            second=True,
            representation_axes=(1,) if index == 0 else (1, 2),
        )


@pytest.mark.higher_ad
@pytest.mark.compile
@pytest.mark.triton
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("inverse", [False, True])
def test_fused_compiled_materialized_reverse_three_hvps(inverse, dtype):
    torch.manual_seed(796)
    x, w, run = _operator(dtype, inverse)
    probe = torch.randn_like(run(x, w, "torch"))

    def loss(a, b):
        return ((run(a, b, "triton_l2") * probe).sum() * 0.1).sin()

    gradient = torch.func.grad(loss, argnums=(0, 1))

    def bundle(a, b, va, vb):
        def contraction(u, v):
            gu, gv = gradient(u, v)
            return (gu * va).sum() + (gv * vb).sum()

        second = torch.func.grad(contraction, argnums=(0, 1))
        return gradient(a, b), second(a, b)

    compiled = torch.compile(bundle, fullgraph=True, dynamic=False)
    for _ in range(3):
        args = (x.detach(), w.detach(), torch.randn_like(x), torch.randn_like(w))
        expected, actual = bundle(*args), compiled(*args)
        for group_a, group_b in zip(expected, actual):
            for index, (a, b) in enumerate(zip(group_a, group_b)):
                _compare(
                    a,
                    b,
                    "compiled live fused reverse HVP",
                    second=True,
                    representation_axes=(1,) if index == 0 else (1, 2),
                )


@pytest.mark.higher_ad
@pytest.mark.compile
@pytest.mark.triton
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("requires_grad", [False, True])
def test_fused_compiled_forward_over_reverse_three_joint_hvps(
    inverse, requires_grad, dtype
):
    torch.manual_seed(800)
    x, w, run = _operator(dtype, inverse)
    x, w = (value.detach().requires_grad_(requires_grad) for value in (x, w))
    probe = torch.randn_like(run(x, w, "torch"))

    def loss(a, b, mode):
        y = run(a, b, mode)
        return ((y * probe).sum() * y.new_tensor(0.1)).sin() + y.new_tensor(
            0.03
        ) * y.square().sum()

    def bundle(a, b, va, vb, mode):
        gradient = torch.func.grad(lambda u, v: loss(u, v, mode), argnums=(0, 1))
        return torch.func.jvp(gradient, (a, b), (va, vb))

    compiled = torch.compile(
        lambda a, b, va, vb: bundle(a, b, va, vb, "triton_l2"),
        fullgraph=True,
        dynamic=False,
    )
    for _ in range(3):
        args = (x, w, torch.randn_like(x), torch.randn_like(w))
        expected, actual = bundle(*args, "torch"), compiled(*args)
        for group_a, group_b in zip(expected, actual):
            for index, (a, b) in enumerate(zip(group_a, group_b)):
                _compare(
                    a,
                    b,
                    "compiled fused forward over reverse",
                    second=True,
                    representation_axes=(1,) if index == 0 else (1, 2),
                )


@pytest.mark.higher_ad
@pytest.mark.compile
@pytest.mark.triton
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("inverse", [False, True])
def test_fused_compiled_joint_and_single_input_jvps(inverse, dtype):
    x, w, run = _operator(dtype, inverse)
    x, w = x.detach(), w.detach()

    def bundle(a, b, va, vb, mode):
        return torch.func.jvp(lambda u, v: run(u, v, mode), (a, b), (va, vb))

    compiled = torch.compile(
        lambda a, b, va, vb: bundle(a, b, va, vb, "triton_l2"),
        fullgraph=True,
        dynamic=False,
    )
    for active in ("features", "matrix", "joint"):
        va = torch.zeros_like(x) if active == "matrix" else torch.randn_like(x)
        vb = torch.zeros_like(w) if active == "features" else torch.randn_like(w)
        expected, actual = bundle(x, w, va, vb, "torch"), compiled(x, w, va, vb)
        for a, b in zip(expected, actual):
            _compare(a, b, "compiled fused joint/single JVP", representation_axes=(1,))


@pytest.mark.higher_ad
@pytest.mark.triton
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("ff_type", ["spectral", "grid"])
def test_actual_pytorch_source_backbone_vs_native_fused_higher_ad(ff_type, dtype):
    torch.manual_seed(797)
    source, target, report = _pair(dtype, "cuda", order=2, ff_type=ff_type)
    target.configure_aligned_execution("triton_l2")
    data = _data(dtype, "cuda")
    call = _calls(dtype, "cuda", data)
    _check(
        source,
        target,
        report,
        data["pos"],
        reference_call=lambda m, x: call(m, x, True),
        target_call=call,
        input_hvp_projections=3,
        input_representation_axes=(-1,),
        objective=lambda y: y.square().sum() / 6,
    )


@pytest.mark.higher_ad
@pytest.mark.compile
@pytest.mark.triton
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("ff_type", ["spectral", "grid"])
def test_actual_source_backbone_vs_fullgraph_position_forward_over_reverse(
    ff_type, dtype
):
    from equitorch.tests.utils.uma_expert_backbone_helpers import _basis
    from equitorch.tests.utils.fairchem import RefData

    torch._dynamo.reset()
    torch.manual_seed(814)
    source, target, _ = _pair(dtype, "cuda", order=2, ff_type=ff_type)
    target.configure_aligned_execution("triton_l2")
    data = _data(dtype, "cuda")
    native_data = dict(data)
    native_data["unit_shifts"] = -native_data.pop("cell_offsets")
    basis = _basis(dtype, "cuda")
    x = data["pos"].detach().requires_grad_()
    probe = torch.randn(x.shape[0], 9, 4, dtype=dtype, device=x.device)

    def loss(pos, reference):
        y = (
            source(RefData(**dict(data, pos=pos)))["node_embedding"]
            if reference
            else basis(target(dict(native_data, pos=pos))["node_embedding"])
        )
        return ((y * probe).sum() * y.new_tensor(0.01)).sin() + y.new_tensor(
            0.001
        ) * y.square().sum()

    gradient = torch.func.grad(lambda value: loss(value, False))

    def bundle(pos, tangent):
        return torch.func.jvp(gradient, (pos,), (tangent,))

    compiled = torch.compile(bundle, fullgraph=True, dynamic=False)

    def call(function, *args):
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(815)
            return function(*args)

    original = torch.autograd.grad(
        call(lambda value: loss(value, True), x), x, create_graph=True
    )[0]
    for _ in range(3):
        tangent = torch.randn_like(x)
        expected = torch.autograd.grad(
            (original * tangent).sum(), x, retain_graph=True
        )[0]
        eager = call(bundle, x.detach(), tangent)
        actual = call(compiled, x.detach(), tangent)
        for result in (eager, actual):
            _compare(
                original,
                result[0],
                "fullgraph UMA position gradient",
                representation_axes=(-1,),
            )
            _compare(
                expected,
                result[1],
                "fullgraph UMA three FoR HVP",
                second=True,
                representation_axes=(-1,),
            )


@pytest.mark.higher_ad
@pytest.mark.triton
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_fused_training_force_stress_parameter_hvps_vs_actual_pytorch(dtype):
    from equitorch.nn.models.fairchem import FairchemGradientModel
    from equitorch.convert.models.fairchem import convert_gradient_model
    from equitorch.convert.base.verification import parameter_gradient_check
    from equitorch.tests.utils.dataset_expert_model_helpers import OriginalModel
    from equitorch.tests.utils.uma_physical_contracts_helpers import (
        _data as physical_data,
        _native_data,
        _outputs,
        _compare_outputs,
    )
    from equitorch.tests.utils.fairchem import RefData

    source_backbone, target_backbone, _ = _pair(dtype, "cuda", order=2)
    target_backbone.configure_aligned_execution("triton_l2")
    for backbone in (source_backbone, target_backbone):
        cfg = backbone.regress_config
        cfg.direct_forces, cfg.forces, cfg.stress = False, True, True
        cfg.direct_stress = cfg.hessian = False
    cls = importlib.import_module("fairchem.core.models.uma.escn_md").MLP_EFS_Head
    with utils.default_dtype(dtype):
        source = (
            OriginalModel(source_backbone, cls(source_backbone, wrap_property=False))
            .cuda()
            .train()
        )
        target = FairchemGradientModel(target_backbone).cuda().train()
    report = convert_gradient_model(source, target)
    data = physical_data(dtype, "cuda")

    def call(module, value, reference=False):
        graph = {
            key: tensor.to(dtype=value.dtype)
            if isinstance(tensor, torch.Tensor) and tensor.is_floating_point()
            else tensor
            for key, tensor in dict(data, pos=value).items()
        }
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(798)
            return module(RefData(**graph) if reference else _native_data(graph))

    x = data["pos"].detach().requires_grad_()
    _compare_outputs(call(source, x, True), _outputs(call(target, x)), dtype, "cuda")

    def loss(out):
        return 1e4 * (0.3 * out["forces"].square().sum() + out["stress"].square().sum())

    metrics = parameter_gradient_check(
        report,
        source,
        target,
        variable=x,
        reference_objective=lambda m, v: loss(call(m, v, True)),
        target_objective=lambda m, v: loss(call(m, v)),
        parameter_hvp_projections=3,
        reference_second_order="finite_difference",
        reference_fd_dtype=torch.float64,
    )()
    _METRICS.extend(
        dict(
            name="fused physical/" + name,
            dtype=str(dtype),
            worst_l2=value.worst_l2,
            reference_norm=value.reference_norm,
        )
        for name, value in metrics.items()
    )


@pytest.mark.higher_ad
@pytest.mark.compile
@pytest.mark.triton
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_fused_training_efs_fullgraph_loss_backward(dtype):
    from equitorch.tests.utils.uma_physical_contracts_helpers import (
        _models,
        _data as physical_data,
        _native_data,
        _outputs,
        _compare_outputs,
        _loss,
    )
    from equitorch.tests.utils.dataset_expert_head_helpers import HeadData

    source, target, _ = _models(dtype, "cuda", reduction="mean", experts=0)
    target.backbone.configure_aligned_execution("triton_l2")
    source.train()
    target.train()
    data = physical_data(dtype, "cuda")
    data["pos"].requires_grad_()
    data["cell"].requires_grad_()
    graph = _native_data(data)
    compiled = torch.compile(target, fullgraph=True, dynamic=False)

    def call(module, reference=False):
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(799)
            output = module(HeadData(**dict(data)) if reference else dict(graph))
            return output if reference else _outputs(output)

    original, expected, actual = call(source, True), call(target), call(compiled)
    _compare_outputs(original, actual, dtype, "cuda")
    variables = [
        data["pos"],
        data["cell"],
        *[p for p in target.parameters() if p.requires_grad],
    ]

    def loss(value):
        return _loss(value) + 0.01 * value["energy"].square().sum()

    gradients = [
        torch.autograd.grad(loss(out), variables, allow_unused=True)
        for out in (expected, actual)
    ]
    for index, (a, b) in enumerate(zip(*gradients)):
        assert (a is None) == (b is None)
        if a is not None:
            _compare(
                a,
                b,
                "compiled fused full EFS loss gradient",
                second=True,
                representation_axes=(-1,) if index < 2 else tuple(range(a.ndim)),
            )
