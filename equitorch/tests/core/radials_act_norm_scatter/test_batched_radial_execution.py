"""Actual batched radial execution with live parameter/state semantics.

Scalar MLP coordinates and weights are invariant; row permutations transport
scalar inputs/gradients/HVPs. Backbone features transform on spherical m,
positions and their covectors are Cartesian. All parameter derivatives retain
full Source-coordinate Frobenius norms. Source UnifiedRadialMLP has detached
inference snapshots; it is an input-AD oracle, not a parameter-AD oracle.
"""

import copy
import importlib
import inspect
import importlib.util

import pytest
import torch
from torch import nn

from equitorch.nn import batched_scalar_mlps
from equitorch.nn.models.fairchem import eSCNMDBackbone, eSCNMDMoeBackbone
from equitorch.nn.models.fairchem.radial import RadialMLP
from equitorch.convert.base.session import ConversionSession
from equitorch.tests.utils.metrics import _compare, _check, _record_metrics  # noqa: F401
from equitorch.tests.utils.uma_expert_backbone_helpers import _pair, _data, _basis
from equitorch.tests.utils.fairchem import RefData
from equitorch.tests.utils import symmetry, nequip as utils

dtype, device = symmetry.dtype, symmetry.device


def _radials(dtype, device):
    source_cls = importlib.import_module("fairchem.core.models.uma.nn.radial").RadialMLP
    with utils.default_dtype(dtype):
        source = nn.ModuleList([source_cls([5, 6, 6, 4]) for _ in range(3)]).to(device)
        target = nn.ModuleList([RadialMLP([5, 6, 6, 4]) for _ in range(3)]).to(device)
    session = ConversionSession(source, target)
    with session.planning():
        session.common()
    return (
        source,
        target,
        session.finish(source_constant=lambda _: None, target_constant=lambda _: None),
    )


@pytest.mark.backend
def test_actual_unified_radial_input_three_hvps_and_snapshot_boundary(dtype, device):
    torch.manual_seed(391)
    source, target, _ = _radials(dtype, device)
    cls = importlib.import_module(
        "fairchem.core.models.uma.nn.unified_radial"
    ).UnifiedRadialMLP
    snapshot = cls(list(source)).to(device)
    x = torch.randn(7, 5, device=device, dtype=dtype, requires_grad=True)

    def native(value):
        return torch.stack(batched_scalar_mlps(value, [m.net for m in target]))

    a, b = torch.stack(snapshot(x)), native(x)
    _compare(a, b, "actual unified radial forward", representation_axes=())
    probe = torch.randn_like(a)
    gradients = [
        torch.autograd.grad(((v * probe).sum() * 0.1).sin(), x, create_graph=True)[0]
        for v in (a, b)
    ]
    _compare(*gradients, "actual unified radial input gradient", representation_axes=())
    for _ in range(3):
        tangent = torch.randn_like(x)
        values = [
            torch.autograd.grad((g * tangent).sum(), x, retain_graph=True)[0]
            for g in gradients
        ]
        _compare(
            *values,
            "actual unified radial input 3HVP",
            second=True,
            representation_axes=(),
        )
    before = native(x).detach()
    with torch.no_grad():
        source[0].net[0].weight[0, 0].add_(0.5)
        target[0].net[0].weight[0, 0].add_(0.5)
    # Source snapshots stay unchanged by design. Native live batching matches
    # the actual source's ordinary live modules after an optimizer-like update.
    assert torch.equal(torch.stack(snapshot(x)), a)
    _compare(
        torch.stack([m(x) for m in source]),
        native(x),
        "live radial weight update",
        representation_axes=(),
    )
    assert not torch.equal(before, native(x))


@pytest.mark.backend
def test_actual_live_radial_parameter_hvps_aliases_reload_and_move(dtype, device):
    torch.manual_seed(392)
    source, target, report = _radials(dtype, device)
    x = torch.randn(7, 5, device=device, dtype=dtype)
    probe = torch.randn(7, 3, 1, 4, device=device, dtype=dtype)

    def serial(module, value):
        return torch.stack([m(value) for m in module], dim=1).unsqueeze(-2)

    def batched(module, value):
        return torch.stack(
            batched_scalar_mlps(value, [m.net for m in module]), dim=1
        ).unsqueeze(-2)

    _check(
        source,
        target,
        report,
        x,
        reference_call=serial,
        target_call=batched,
        input_representation_axes=(),
        input_hvp_projections=3,
        objective=lambda y: ((y * probe).sum() * 0.1).sin() + y.square().sum() * 0.03,
    )
    expected = batched(target, x)
    for clone in (copy.deepcopy(target), _radials(dtype, device)[1]):
        clone.load_state_dict(target.state_dict())
        _compare(
            expected,
            batched(clone, x),
            "batched radial copy/reload",
            representation_axes=(),
        )
    tied = [target[0].net, target[0].net]
    assert torch.equal(*batched_scalar_mlps(x, tied))
    actual = torch.autograd.grad(
        sum(v.sum() for v in batched_scalar_mlps(x, tied)), target[0].net[0].weight
    )[0]
    expected_grad = torch.autograd.grad(
        (target[0](x) * 2).sum(), target[0].net[0].weight
    )[0]
    _compare(
        expected_grad,
        actual,
        "batched scalar shared parameter gradient",
        representation_axes=(0, 1),
    )


@pytest.mark.backend
@pytest.mark.cuda
@pytest.mark.parametrize("experts,checkpoint", [(0, False), (3, False), (3, True)])
def test_actual_uma_batched_radials_full_parameter_derivatives(
    experts, checkpoint, dtype, device
):
    source, target, report = _pair(
        dtype, device, shared=True, experts=experts, checkpoint=checkpoint
    )
    target.configure_radial_execution("batched")
    data, basis = _data(dtype, device), _basis(dtype, device)

    def call(module, value, reference=False):
        graph = dict(data, pos=value)
        devices = [torch.cuda.current_device()] if value.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(393)
            if reference:
                result = module(RefData(**graph))["node_embedding"]
            else:
                graph["unit_shifts"] = -graph.pop("cell_offsets")
                result = basis(module(graph)["node_embedding"])
        return result[:, :, None]

    _check(
        source,
        target,
        report,
        data["pos"],
        reference_call=lambda m, x: call(m, x, True),
        target_call=call,
        input_representation_axes=(-1,),
        input_hvp_projections=3,
        objective=lambda y: y.square().sum() / 6,
    )
    expected = call(target, data["pos"])
    restored = copy.deepcopy(target)
    restored.load_state_dict(target.state_dict())
    _compare(
        expected,
        call(restored, data["pos"]),
        "batched backbone reload",
        representation_axes=(-3,),
    )
    target.configure_radial_execution("serial")
    _compare(
        expected,
        call(target, data["pos"]),
        "actual radial mode switch",
        representation_axes=(-3,),
    )


@pytest.mark.backend
def test_batched_first_matrix_and_tail_call_counts():
    from unittest.mock import patch
    import equitorch.nn.scalar_network as scalar

    networks = [
        nn.Sequential(nn.Linear(4, 3), nn.SiLU(), nn.Linear(3, 2)) for _ in range(3)
    ]
    calls = []
    handles = [
        net[-1].register_forward_hook(lambda *args: calls.append(True))
        for net in networks
    ]
    original = scalar.scalar_functions.scalar_linear
    with patch.object(
        scalar.scalar_functions, "scalar_linear", wraps=original
    ) as kernel:
        batched_scalar_mlps(torch.randn(6, 4), networks)
        assert kernel.call_count == 1 and len(calls) == 3
    for handle in handles:
        handle.remove()


@pytest.mark.backend
def test_current_radial_execution_schema_and_no_placeholder_backend():
    import equitorch.nn.models.fairchem as native

    assert importlib.util.find_spec("equitorch.nn.models.fairchem.execution_backends") is None
    assert not any(
        hasattr(native, n)
        for n in ("ExecutionBackend", "ExecutionMode", "get_execution_backend")
    )
    with pytest.raises(TypeError):
        inspect.signature(eSCNMDBackbone).bind(execution_mode="umas_fast_gpu")
    for mode in ("umas_fast_gpu", "umas_fast_pytorch", "general", True):
        with pytest.raises(ValueError, match="serial or batched"):
            eSCNMDBackbone(radial_execution=mode)
    assert batched_scalar_mlps(torch.randn(2, 3), []) == ()
    with pytest.raises(ValueError):
        batched_scalar_mlps(torch.randn(2, 3), [nn.Sequential(nn.Linear(4, 2))])
    network = nn.Sequential(nn.utils.spectral_norm(nn.Linear(3, 2)))
    with pytest.raises(ValueError, match="module hooks"):
        batched_scalar_mlps(torch.randn(2, 3), [network])
    backward = nn.Sequential(nn.Linear(3, 2))
    handle = backward[0].register_full_backward_hook(lambda *args: None)
    with pytest.raises(ValueError, match="module hooks"):
        batched_scalar_mlps(torch.randn(2, 3), [backward])
    handle.remove()


@pytest.mark.backend
def test_active_expert_radial_domain_is_not_silently_dense():
    args = dict(
        sphere_channels=4,
        hidden_channels=5,
        edge_channels=3,
        num_distance_basis=4,
        num_layers=2,
        lmax=2,
        mmax=1,
        use_dataset_embedding=False,
        ff_type="spectral",
        num_experts=3,
        moe_type="all",
    )
    model = eSCNMDMoeBackbone(**args)
    before = copy.deepcopy(model.state_dict())
    with pytest.raises(ValueError, match="ordinary or merged"):
        model.configure_radial_execution("batched")
    assert model.radial_execution == "serial"
    assert all(b.edge_wise.so2_conv_1.radial_input == "raw" for b in model.blocks)
    assert all(torch.equal(v, model.state_dict()[n]) for n, v in before.items())
    with pytest.raises(ValueError, match="ordinary or merged"):
        eSCNMDMoeBackbone(**args, radial_execution="batched")
    merged = model.eval().merge_experts(_data(torch.float32, "cpu"), system=0)
    merged.configure_radial_execution("batched")
    assert merged.radial_execution == "batched"


@pytest.mark.backend
@pytest.mark.compile
@pytest.mark.cuda
def test_batched_radial_cuda_compile_three_hvps(dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(394)
    source, target, _ = _radials(dtype, "cuda")
    x = torch.randn(7, 5, dtype=dtype, device="cuda", requires_grad=True)

    def run(value):
        return torch.stack(batched_scalar_mlps(value, [m.net for m in target]))

    compiled = torch.compile(run, fullgraph=True, dynamic=False)
    compiled(x)
    expected, actual = run(x), compiled(x)
    _compare(expected, actual, "compiled batched radial", representation_axes=())
    gradients = [
        torch.autograd.grad(v.square().sum(), x)[0] for v in (expected, actual)
    ]
    _compare(
        *gradients, "compiled batched radial input gradient", representation_axes=()
    )
    probe = torch.randn_like(expected)
    gradient = torch.func.grad(lambda v: ((run(v) * probe).sum() * 0.1).sin())

    def bundle(value, direction):
        second = torch.func.grad(lambda v: (gradient(v) * direction).sum())
        return gradient(value), second(value)

    materialized = torch.compile(bundle, fullgraph=True, dynamic=False)
    for _ in range(3):
        args = (x.detach(), torch.randn_like(x))
        for a, b in zip(bundle(*args), materialized(*args)):
            _compare(
                a,
                b,
                "compiled batched radial 3HVP",
                second=True,
                representation_axes=(),
            )


@pytest.mark.backend
def test_mixed_bias_widths_leading_axes_inplace_tails_and_rng():
    torch.manual_seed(395)
    networks = [
        nn.Sequential(
            nn.Linear(4, 3, bias=False), nn.ReLU(inplace=True), nn.Dropout(0.2)
        ),
        nn.Sequential(nn.Linear(4, 5), nn.SiLU(inplace=True), nn.Linear(5, 2)),
    ]
    x = torch.randn(2, 3, 4, requires_grad=True)
    torch.manual_seed(396)
    expected = tuple(m(x) for m in networks)
    state = torch.get_rng_state().clone()
    torch.manual_seed(396)
    actual = batched_scalar_mlps(x, networks)
    assert torch.equal(state, torch.get_rng_state())
    for a, b in zip(expected, actual):
        _compare(a, b, "heterogeneous live scalar batch", representation_axes=())
    params = [x] + list(networks[0].parameters()) + list(networks[1].parameters())
    grads = [
        torch.autograd.grad(sum(v.square().sum() for v in values), params)
        for values in (expected, actual)
    ]
    for i, (a, b) in enumerate(zip(*grads)):
        _compare(
            a,
            b,
            "heterogeneous scalar gradients",
            representation_axes=() if i == 0 else tuple(range(a.ndim)),
        )


@pytest.mark.backend
@pytest.mark.compile
@pytest.mark.cuda
def test_batched_backbone_cuda_compile_switch_and_live_update(dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    _, model, _ = _pair(dtype, "cuda", shared=True, experts=0)
    model.configure_radial_execution("batched")
    data = _data(dtype, "cuda")
    data["unit_shifts"] = -data.pop("cell_offsets")
    compiled = torch.compile(model, fullgraph=True, dynamic=False)

    def call(module, x):
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(397)
            return module(dict(data, pos=x))["node_embedding"]

    x = data["pos"].detach().requires_grad_()
    call(compiled, x)
    expected, actual = call(model, x), call(compiled, x)
    _compare(expected, actual, "compiled batched backbone", representation_axes=(1,))
    probe = torch.randn_like(expected)
    weight = model.blocks[0].edge_wise.so2_conv_1.rad_func.net[0].weight
    gs = [
        torch.autograd.grad((v * probe).sum(), (x, weight)) for v in (expected, actual)
    ]
    for i, (a, b) in enumerate(zip(*gs)):
        _compare(
            a,
            b,
            "compiled batched backbone gradients",
            representation_axes=(-1,) if i == 0 else (0, 1),
        )
    with torch.no_grad():
        weight[0, 0].add_(0.1)
    for mode in ("batched", "serial", "batched"):
        model.configure_radial_execution(mode)
        _compare(
            call(model, x),
            call(compiled, x),
            "compiled radial mode/cache update",
            representation_axes=(1,),
        )


@pytest.mark.backend
@pytest.mark.cuda
def test_actual_batched_radial_physical_force_stress_loss(dtype, device):
    from equitorch.nn.models.fairchem import FairchemGradientModel
    from equitorch.convert.models.fairchem import convert_gradient_model
    from equitorch.convert.base.verification import parameter_gradient_check
    from equitorch.tests.utils.dataset_expert_model_helpers import OriginalModel
    from equitorch.tests.utils.uma_physical_contracts_helpers import (
        _data as physical_data,
        _native_data,
        _compare_outputs,
        _outputs,
    )
    from equitorch.tests.utils.metrics import _METRICS

    sb, nb, _ = _pair(dtype, device, shared=True, experts=0)
    for backbone in (sb, nb):
        cfg = backbone.regress_config
        cfg.direct_forces, cfg.forces, cfg.stress = False, True, True
        cfg.direct_stress = cfg.hessian = False
    cls = importlib.import_module("fairchem.core.models.uma.escn_md").MLP_EFS_Head
    with utils.default_dtype(dtype):
        source = (
            OriginalModel(sb, cls(sb, reduce="sum", wrap_property=False))
            .to(device)
            .train()
        )
        target = FairchemGradientModel(nb, reduce="sum").to(device).train()
    nb.configure_radial_execution("batched")
    report = convert_gradient_model(source, target)
    data = physical_data(dtype, device)

    def outputs(module, x, reference=False):
        graph = {
            key: value.to(dtype=x.dtype)
            if isinstance(value, torch.Tensor) and value.is_floating_point()
            else value
            for key, value in dict(data, pos=x).items()
        }
        with torch.random.fork_rng(
            devices=[torch.cuda.current_device()] if x.is_cuda else []
        ):
            torch.manual_seed(398)
            return module(RefData(**graph) if reference else _native_data(graph))

    x = data["pos"].detach().requires_grad_()
    _compare_outputs(
        outputs(source, x, True), _outputs(outputs(target, x)), dtype, device
    )

    def loss(values):
        return 1e4 * (
            0.3 * values["forces"].square().sum() + values["stress"].square().sum()
        )

    metrics = parameter_gradient_check(
        report,
        source,
        target,
        variable=x,
        reference_objective=lambda m, v: loss(outputs(m, v, True)),
        target_objective=lambda m, v: loss(outputs(m, v)),
        parameter_hvp_projections=3,
        reference_second_order="finite_difference",
        reference_fd_dtype=torch.float64,
    )()
    assert metrics
    _METRICS.extend(
        dict(
            name="batched physical/" + name,
            dtype=str(dtype),
            worst_l2=value.worst_l2,
            reference_norm=value.reference_norm,
        )
        for name, value in metrics.items()
    )
