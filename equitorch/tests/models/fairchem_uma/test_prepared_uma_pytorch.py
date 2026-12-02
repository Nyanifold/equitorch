"""Real prepared UMA PyTorch inference state and full-model derivatives.

Radial buffers/parameter coordinates are invariant scalars. Node coefficients
carry SO(3) on m, positions/forces and input covectors Cartesian vectors, cell
rows Cartesian vectors and stress two Cartesian axes. Source snapshots keep
original unused parameters registered; None connectivity is checked directly.
No reference forward or preparation function is replaced.
"""

import copy
import importlib

import pytest
import torch
from torch import nn

from equitorch.nn import ScalarMLPSnapshot
from equitorch.nn.models.fairchem import eSCNMDBackbone, FairchemGradientModel
from equitorch.nn.models.fairchem.radial import RadialMLP
from equitorch.convert import ConversionError
from equitorch.convert.base.session import ConversionSession
from equitorch.convert.modules.scalar_snapshot import map_scalar_snapshot
from equitorch.convert.models.fairchem import convert_weights, convert_gradient_model
from equitorch.tests.utils.metrics import _check, _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils.uma_expert_backbone_helpers import _data
from equitorch.tests.utils import symmetry, nequip as utils
from equitorch.tests.utils.fairchem import RefData

from equitorch.tests.utils.prepared_uma_pytorch_helpers import (
    _pair as _pair,
    _calls as _calls,
)

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.model
@pytest.mark.parity
def test_actual_radial_snapshot_persistent_buffers_and_input_hvps(dtype, device):
    torch.manual_seed(591)
    source_lib = importlib.import_module("fairchem.core.models.uma.nn.radial")
    snapshot_lib = importlib.import_module("fairchem.core.models.uma.nn.unified_radial")
    with utils.default_dtype(dtype):
        original = nn.ModuleList(
            [source_lib.RadialMLP([5, 6, 6, 4]) for _ in range(3)]
        ).to(device)
        source = snapshot_lib.UnifiedRadialMLP(list(original))
        target = ScalarMLPSnapshot([RadialMLP([5, 6, 6, 4]).net for _ in range(3)]).to(
            device
        )
    session = ConversionSession(source, target)
    with session.planning():
        map_scalar_snapshot(session, source, target)
    report = session.finish(
        source_constant=lambda _: None, target_constant=lambda _: None
    )
    assert len(list(target.parameters())) == len(list(source.parameters())) == 0
    assert len(target.state_dict()) == len(source.state_dict()) == 10
    x = torch.randn(7, 5, device=device, dtype=dtype)
    _check(
        source,
        target,
        report,
        x,
        reference_call=lambda m, v: torch.stack(m(v), dim=1).unsqueeze(-2),
        target_call=lambda m, v: torch.stack(m(v), dim=1).unsqueeze(-2),
        input_hvp_projections=3,
        input_representation_axes=(),
    )
    for clone in (copy.deepcopy(target), copy.deepcopy(target).float().to(dtype=dtype)):
        clone.load_state_dict(target.state_dict())
        _compare(
            torch.stack(source(x)),
            torch.stack(clone(x)),
            "scalar snapshot move/reload",
            representation_axes=(),
        )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("ff_type", ["spectral", "grid"])
@pytest.mark.parametrize("order", [1, 2])
def test_actual_prepared_backbone_three_hvps_and_unused_parameter_connectivity(
    order, ff_type, dtype, device
):
    torch.manual_seed(592)
    source, target, report = _pair(dtype, device, order=order, ff_type=ff_type)
    assert report.complete and len(report.cache_states) == 4 * order
    data = _data(dtype, device)
    call = _calls(dtype, device, data)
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
    a, b = call(source, data["pos"], True), call(target, data["pos"])
    sp = source.blocks[0].edge_wise.so2_conv_1
    tp = target.blocks[0].edge_wise.so2_conv_1
    for p, v in (
        (sp.rad_func.net[0].weight, a),
        (sp.so2_m_conv[0].fc.weight, a),
        (tp.rad_func.net[0].weight, b),
        (tp.so2_m_conv[0].fc.weights, b),
    ):
        assert (
            torch.autograd.grad(
                v.square().sum(), p, allow_unused=True, retain_graph=True
            )[0]
            is None
        )
    with torch.no_grad():
        sp.rad_func.net[0].weight.add_(0.3)
        sp.so2_m_conv[0].fc.weight.add_(0.3)
        tp.rad_func.net[0].weight.add_(0.3)
        tp.so2_m_conv[0].fc.weights.add_(0.3)
    assert torch.equal(a, call(source, data["pos"], True))
    assert torch.equal(b, call(target, data["pos"]))
    restored = copy.deepcopy(target)
    restored.load_state_dict(target.state_dict())
    _compare(
        b,
        call(restored, data["pos"]),
        "prepared backbone snapshot reload",
        representation_axes=(-3,),
    )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.parametrize("ff_type", ["spectral", "grid"])
def test_full_prepared_physical_model_force_stress_and_parameter_hvps(
    ff_type, dtype, device
):
    from equitorch.tests.utils.dataset_expert_model_helpers import OriginalModel
    from equitorch.tests.utils.uma_physical_contracts_helpers import (
        _data as physical_data,
        _native_data,
        _compare_outputs,
        _outputs,
    )
    from equitorch.convert.base.verification import parameter_gradient_check

    sb, nb, _ = _pair(dtype, device, ff_type=ff_type)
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
    report = convert_gradient_model(source, target)
    data = physical_data(dtype, device)

    def call(module, x, reference=False):
        graph = {
            key: value.to(dtype=x.dtype)
            if isinstance(value, torch.Tensor) and value.is_floating_point()
            else value
            for key, value in dict(data, pos=x).items()
        }
        with torch.random.fork_rng(
            devices=[torch.cuda.current_device()] if x.is_cuda else []
        ):
            torch.manual_seed(595)
            return module(RefData(**graph) if reference else _native_data(graph))

    x = data["pos"].detach().requires_grad_()
    _compare_outputs(call(source, x, True), _outputs(call(target, x)), dtype, device)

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
    assert metrics


@pytest.mark.model
@pytest.mark.parity
def test_prepared_source_to_live_and_unprepared_fast_rejection_is_atomic():
    source, target, _ = _pair(torch.float64, "cpu")
    with utils.default_dtype(torch.float64):
        live = eSCNMDBackbone(
            sphere_channels=4,
            hidden_channels=5,
            edge_channels=3,
            num_distance_basis=4,
            max_num_elements=10,
            num_layers=2,
            lmax=2,
            mmax=1,
            use_dataset_embedding=False,
            ff_type="spectral",
            otf_graph=False,
        )
    before = copy.deepcopy(live.state_dict())
    with pytest.raises(ConversionError, match="snapshot policies"):
        convert_weights(source, live)
    assert all(torch.equal(v, live.state_dict()[k]) for k, v in before.items())
    unprepared, fresh, _ = _pair(torch.float64, "cpu", prepared=False)
    with pytest.raises(ConversionError, match="prepare_for_inference"):
        convert_weights(unprepared, fresh)
    # A true snapshot buffer carries arbitrary source state; nonfinite state
    # must reject before touching any target parameter, buffer or ready flag.
    source._unified_radial_mlp.W1_cat[0, 0] = float("nan")
    before = copy.deepcopy(target.state_dict())
    caches = [
        m.cached_weights.clone()
        for block in target.blocks
        for conv in (block.edge_wise.so2_conv_1, block.edge_wise.so2_conv_2)
        for m in conv.so2_m_conv
    ]
    with pytest.raises(ConversionError, match="Nonfinite"):
        convert_weights(source, target)
    assert all(torch.equal(v, target.state_dict()[k]) for k, v in before.items())
    actual = [
        m.cached_weights
        for block in target.blocks
        for conv in (block.edge_wise.so2_conv_1, block.edge_wise.so2_conv_2)
        for m in conv.so2_m_conv
    ]
    assert all(torch.equal(a, b) for a, b in zip(caches, actual))


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.cuda
def test_prepared_backbone_cuda_compile_input_parameter_and_export(dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    source, target, _ = _pair(dtype, "cuda")
    data = _data(dtype, "cuda")
    native_data = dict(data)
    native_data["unit_shifts"] = -native_data.pop("cell_offsets")
    compiled = torch.compile(target, fullgraph=True, dynamic=False)

    def call(module, x):
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(596)
            return module(dict(native_data, pos=x))["node_embedding"]

    x = data["pos"].detach().requires_grad_()
    call(compiled, x)
    a, b = call(target, x), call(compiled, x)
    _compare(
        a[:, :, None],
        b[:, :, None],
        "compiled prepared backbone",
        representation_axes=(-3,),
    )
    probe = torch.randn_like(a)
    live = target.blocks[0].edge_wise.so2_conv_1.fc_m0.weight
    unused = target.blocks[0].edge_wise.so2_conv_1.so2_m_conv[0].fc.weights
    gradients = [
        torch.autograd.grad(value, (x, live, unused), allow_unused=True)
        for value in ((a * probe).sum(), (b * probe).sum())
    ]
    assert gradients[0][-1] is gradients[1][-1] is None
    for index, (u, v) in enumerate(zip(gradients[0][:-1], gradients[1][:-1])):
        _compare(
            u,
            v,
            "compiled prepared gradients",
            representation_axes=(-1,) if index == 0 else (0, 1),
        )
    example = dict(native_data, pos=x.detach())
    example.pop("graph_partition")
    exported = torch.export.export(target, (example,))
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(596)
        result = exported.module()(example)["node_embedding"]
    _compare(
        a[:, :, None],
        result[:, :, None],
        "exported prepared backbone",
        representation_axes=(-3,),
    )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("mode", ["serial", "batched"])
def test_actual_live_uma_partial_order_inverse_policy(mode, dtype, device):
    """General Source also omits T7; the policy is not fast-backend-specific."""
    torch.manual_seed(597)
    source, target, report = _pair(dtype, device, order=1, fast=False)
    target.configure_radial_execution(mode)
    assert not target.edge_frame.plan.inverse_rescale
    data = _data(dtype, device)
    call = _calls(dtype, device, data)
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


@pytest.mark.model
@pytest.mark.parity
def test_actual_merged_experts_prepared_pytorch_backbone(dtype, device):
    from fairchem.core.units.mlip_unit.api.inference import InferenceSettings
    from equitorch.tests.utils.expert_merge_helpers import _consistent
    from equitorch.tests.utils.dataset_expert_head_helpers import HeadData

    torch.manual_seed(598)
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
        ff_type="spectral",
        otf_graph=False,
    )
    cls = importlib.import_module("fairchem.core.models.uma.escn_moe").eSCNMDMoeBackbone
    data = _consistent(dtype, device)
    with utils.default_dtype(dtype):
        original = (
            cls(
                **args,
                execution_mode="umas_fast_pytorch",
                num_experts=3,
                model_version=2.0,
                radius_pbc_version=1,
                max_neighbors=20,
            )
            .to(device)
            .eval()
        )
        source = original.prepare_for_inference(
            HeadData(**data),
            InferenceSettings(
                activation_checkpointing=False,
                merge_mole=True,
                base_precision_dtype=dtype,
            ),
        ).to(device)
        target = eSCNMDBackbone(
            **args, radial_execution="snapshot", so2_weight_state="snapshot"
        ).to(device)
    source.on_predict_check(HeadData(**data))
    report = convert_weights(source, target)
    call = _calls(dtype, device, data)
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
