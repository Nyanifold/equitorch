"""Actual SO(2) snapshot state, input AD and inactive parameter connectivity.

Each real/imag pair transforms with SO(2)_m(phi); degree copies and channels
are independent invariant axes. Gradients/HVPs carry the dual pair action.
Original matrix coordinates are invariant but disconnected under a ready
detached cache: None is checked explicitly, not replaced by a zero gradient.
Snapshot buffers/readiness have state semantics without optimizer coordinates.
"""

import copy
import importlib

import pytest
import torch

from equitorch.irreps import SphericalLayout
from equitorch.nn.models.fairchem import SO2_m_Conv_Block, SO2_m_Conv, SO2_Convolution
from equitorch.convert import ConversionError
from equitorch.convert.models.fairchem import convert_so2_module
from equitorch.convert.base.session import ConversionSession
from equitorch.convert.modules.so2_snapshot import map_so2_snapshot
from equitorch.tests.utils.metrics import _compare, _check, _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry, nequip as utils
from equitorch.tests.utils import fairchem  # noqa: F401 - real source loader
from equitorch.tests.utils.harness import _joint
from torch.func import functional_call

dtype, device = symmetry.dtype, symmetry.device


def _source():
    return importlib.import_module("fairchem.core.models.uma.nn.so2_layers")


def _block(dtype, device, *, m=1, L=2, M=2):
    with utils.default_dtype(dtype):
        source = _source().SO2_m_Conv_Block(m, 3, 4, L, M).to(device)
        target = SO2_m_Conv_Block(m, 3, 4, L, M).to(device)
    return source, target


def _value(module, x):
    return torch.stack(module(x), dim=1)


@pytest.mark.contract
@pytest.mark.parametrize("m,L,M", [(1, 2, 1), (2, 3, 2)])
def test_actual_live_local_conversion_joint_ad_empty_and_reload(m, L, M, dtype, device):
    with utils.default_dtype(dtype):
        source = _source().SO2_m_Conv(m, 3, 4, L, M).to(device)
        target = SO2_m_Conv(m, 3, 4, L, M).to(device)
    report = convert_so2_module(source, target)
    assert report.complete
    x = torch.randn(3, 2, source.fc.in_features, dtype=dtype, device=device)

    def actual(value, weight):
        result = functional_call(target, {"fc.weights": weight.flatten()}, (value,))
        return torch.stack(result, 1)

    def definition(value, weight):
        result = functional_call(source, {"fc.weight": weight}, (value,))
        return torch.stack(result, 1)

    _joint(
        actual,
        definition,
        (x, source.fc.weight),
        (1,),
        ((1,), (0, 1)),
        "actual UMA live local conversion",
    )
    clone = copy.deepcopy(target).float().to(dtype=dtype)
    clone.load_state_dict(target.state_dict())
    assert torch.equal(_value(clone, x), _value(target, x))
    assert all(part.shape == (0, L - m + 1, 4) for part in target(x[:0]))
    rotated = symmetry.rotate_so2(x.reshape(3, 2 * (L - m + 1), 3), target.fc.irreps_in)
    _compare(
        _value(target, rotated.reshape_as(x)).flatten(1, 2),
        symmetry.rotate_so2(_value(target, x).flatten(1, 2), target.fc.irreps_out),
        "live local SO2 action",
        representation_axes=(1,),
    )


@pytest.mark.contract
@pytest.mark.parametrize("cls", [SO2_m_Conv, SO2_m_Conv_Block])
@pytest.mark.parametrize(
    "args", [(0, 2, 3, 2, 2), (1, 2, 3, 2, 3), (True, 2, 3, 2, 2), (1, 0, 3, 2, 2)]
)
def test_local_frequency_constructor_rejects_invalid_domain_before_rng(cls, args):
    state = torch.get_rng_state().clone()
    with pytest.raises(ValueError, match="positive channels"):
        cls(*args)
    assert torch.equal(state, torch.get_rng_state())


@pytest.mark.contract
@pytest.mark.parametrize("shape", [(3, 1, 6), (3, 2, 5), (3, 2, 2, 3)])
def test_live_local_rejects_undeclared_feature_shape(shape):
    module = SO2_m_Conv(1, 3, 4, 2, 2)
    with pytest.raises(ValueError, match="storage"):
        module(torch.randn(shape))


@pytest.mark.contract
@pytest.mark.parametrize("snapshot", [False, True])
@pytest.mark.parametrize("L,M", [(0, 0), (2, 1)])
def test_actual_internal_convolution_radial_argument_connectivity(
    snapshot, L, M, dtype, device
):
    mapping_cls = importlib.import_module(
        "fairchem.core.models.uma.common.so3"
    ).CoefficientMapping
    with utils.default_dtype(dtype):
        ordinary = _source().SO2_Convolution(
            3, 4, L, M, mapping_cls(L, M), internal_weights=True
        )
        source = (_source().convert_so2_conv2(ordinary) if snapshot else ordinary).to(
            device
        )
        target = SO2_Convolution(
            3,
            4,
            L,
            M,
            SphericalLayout(L, M, order="m_block"),
            internal_weights=True,
            weight_state="snapshot" if snapshot else "live",
        ).to(device)
    report = convert_so2_module(source, target)
    assert report.complete
    x = torch.randn(
        3, target.coefficient_layout.dim, 3, dtype=dtype, device=device
    ).requires_grad_(True)
    gates = torch.randn(
        3, target.radial_gate.num_gates * 3, dtype=dtype, device=device
    ).requires_grad_(True)
    source(x)  # Prepare actual detached caches before torch.func transforms.
    outputs = (source(x, gates), target(x, gates))
    _compare(*outputs, "internal SO2 radial argument", representation_axes=(1,))
    gradients = [
        torch.autograd.grad(value.square().sum(), (x, gates), allow_unused=True)
        for value in outputs
    ]
    if snapshot:
        assert gradients[0][1] is gradients[1][1] is None
        assert torch.equal(source(x), source(x, gates))
        assert torch.equal(target(x), target(x, gates))
    else:
        _compare(
            gradients[0][1],
            gradients[1][1],
            "live radial gate gradient",
            representation_axes=(0, 1),
        )
        assert gradients[1][1].norm() > 0
    _joint(
        target,
        source,
        (x, gates),
        (1,),
        ((1,), (0, 1)),
        "actual internal SO2 radial policy",
    )
    assert target(x[:0], gates[:0]).shape == (0, target.coefficient_layout.dim, 4)


@pytest.mark.contract
@pytest.mark.parametrize("mismatch", ["epsilon", "activation"])
@pytest.mark.parametrize("frozen", [False, True])
def test_actual_radial_formula_mismatch_rejected_atomically(
    mismatch, frozen, dtype, device
):
    mapping_cls = importlib.import_module(
        "fairchem.core.models.uma.common.so3"
    ).CoefficientMapping
    source = (
        _source()
        .SO2_Convolution(
            3,
            4,
            2,
            1,
            mapping_cls(2, 1),
            internal_weights=False,
            edge_channels_list=[4, 5, 6],
        )
        .to(dtype=dtype, device=device)
        .requires_grad_(not frozen)
    )
    target = (
        SO2_Convolution(
            3,
            4,
            2,
            1,
            SphericalLayout(2, 1, order="m_block"),
            internal_weights=False,
            edge_channels_list=[4, 5, 6],
        )
        .to(dtype=dtype, device=device)
        .requires_grad_(not frozen)
    )
    if mismatch == "epsilon":
        source.rad_func.net[1].eps = 0.25
    else:
        source.rad_func.net[2] = torch.nn.Tanh()
    before = [
        (module, copy.deepcopy(module.state_dict())) for module in (source, target)
    ]
    with pytest.raises(
        ConversionError, match="Scalar activation/network policy"
    ) as caught:
        convert_so2_module(source, target)
    assert caught.value.report.unsupported
    for module, state in before:
        assert all(
            torch.equal(value, state[name])
            for name, value in module.state_dict().items()
        )


@pytest.mark.contract
@pytest.mark.parametrize("mismatch", ["epsilon", "activation", "execution"])
def test_actual_expert_radial_formula_mismatch_rejected_atomically(
    mismatch, dtype, device
):
    from equitorch.tests.utils.uma_expert_backbone_helpers import _pair
    from equitorch.convert.models.fairchem import convert_weights

    source, target, report = _pair(
        dtype, device, projections="all", node_partition="edges"
    )
    assert report.complete
    if mismatch == "epsilon":
        source.blocks[0].edge_wise.so2_conv_1.rad_func.net[1].eps = 0.25
    elif mismatch == "activation":
        source.blocks[0].edge_wise.so2_conv_1.rad_func.net[2] = torch.nn.Tanh()
    else:
        target.blocks[0].edge_wise.so2_conv_1.rad_func.net[0].execution = "matmul"
    before = [
        (module, copy.deepcopy(module.state_dict())) for module in (source, target)
    ]
    with pytest.raises(ConversionError, match="Scalar activation/network policy"):
        convert_weights(source, target)
    for module, state in before:
        assert all(
            torch.equal(value, state[name])
            for name, value in module.state_dict().items()
        )


@pytest.mark.contract
@pytest.mark.parametrize("state", ["cold", "warm", "stale"])
@pytest.mark.parametrize("m,L,M", [(1, 2, 1), (2, 3, 2)])
def test_actual_snapshot_state_none_gradients_and_three_hvps(
    state, m, L, M, dtype, device
):
    torch.manual_seed(492)
    source, target = _block(dtype, device, m=m, L=L, M=M)
    x = torch.randn(
        5, 2, source.in_size, dtype=dtype, device=device, requires_grad=True
    )
    if state != "cold":
        source._build_w_block()
    if state == "stale":
        with torch.no_grad():
            source.fc.weight.add_(0.3)
    report = convert_so2_module(source, target)
    assert report.complete and report.cache_states[0].ready == (state != "cold")
    assert target.cache_ready == (state != "cold")
    a, b = _value(source, x), _value(target, x)
    _compare(a, b, "actual cached SO2 forward", representation_axes=(1,))
    probe = torch.randn_like(a)
    losses = [((v * probe).sum() * 0.1).sin() + 0.03 * v.square().sum() for v in (a, b)]
    gs = [
        torch.autograd.grad(loss, (x, weight), create_graph=True, allow_unused=True)
        for loss, weight in zip(losses, (source.fc.weight, target.fc.weights))
    ]
    assert gs[0][1] is gs[1][1] is None
    _compare(gs[0][0], gs[1][0], "snapshot input gradient", representation_axes=(1,))
    for _ in range(3):
        tangent = torch.randn_like(x)
        hs = [
            torch.autograd.grad((g[0] * tangent).sum(), x, retain_graph=True)[0]
            for g in gs
        ]
        _compare(*hs, "snapshot input three HVP", second=True, representation_axes=(1,))
    old = b.detach()
    with torch.no_grad():
        source.fc.weight.add_(0.2)
        target.fc.weights.add_(0.2)
    assert torch.equal(_value(source, x), a) and torch.equal(_value(target, x), old)
    for training in (False, True):
        source.train(training)
        target.train(training)
        assert torch.equal(_value(source, x), a) and torch.equal(_value(target, x), old)
    source._build_w_block()
    target.refresh_cache()
    _compare(
        _value(source, x),
        _value(target, x),
        "explicit snapshot refresh",
        representation_axes=(1,),
    )
    assert not torch.equal(old, _value(target, x))


@pytest.mark.contract
def test_ready_reload_copy_move_and_old_input_graph(dtype, device):
    source, target = _block(dtype, device)
    x = torch.randn(5, 2, 6, device=device, dtype=dtype, requires_grad=True)
    source._build_w_block()
    convert_so2_module(source, target)
    old_a, old_b = _value(source, x), _value(target, x)
    with torch.no_grad():
        source.fc.weight.add_(0.2)
        target.fc.weights.add_(0.2)
    source.load_state_dict(copy.deepcopy(source.state_dict()))
    target.load_state_dict(copy.deepcopy(target.state_dict()))
    assert torch.equal(old_a, _value(source, x)) and torch.equal(
        old_b, _value(target, x)
    )
    clone = copy.deepcopy(target)
    assert clone.cache_ready and torch.equal(_value(clone, x), old_b)
    source._build_w_block()
    target.refresh_cache()
    ga, gb = [torch.autograd.grad(v.square().sum(), x)[0] for v in (old_a, old_b)]
    _compare(ga, gb, "old snapshot input graph after refresh", representation_axes=(1,))
    source.float().to(dtype=dtype)
    target.float().to(dtype=dtype)
    _compare(
        _value(source, x),
        _value(target, x),
        "snapshot dtype roundtrip",
        representation_axes=(1,),
    )


@pytest.mark.contract
@pytest.mark.parametrize("kind", [1, 2])
@pytest.mark.parametrize("L,M", [(0, 0), (2, 1), (2, 2)])
def test_actual_fast_convolution_layers_with_input_and_parameter_hvps(
    kind, L, M, dtype, device
):
    torch.manual_seed(493)
    source_lib = _source()
    mapping_cls = importlib.import_module(
        "fairchem.core.models.uma.common.so3"
    ).CoefficientMapping
    with utils.default_dtype(dtype):
        mapping = mapping_cls(L, M)
        ordinary = source_lib.SO2_Convolution(
            3,
            4,
            L,
            M,
            mapping,
            internal_weights=kind == 2,
            edge_channels_list=[5, 6, 6] if kind == 1 else None,
            extra_m0_output_channels=2 if kind == 1 else None,
        )
        source = (
            source_lib.convert_so2_conv1(ordinary)
            if kind == 1
            else source_lib.convert_so2_conv2(ordinary)
        ).to(device)
        target = SO2_Convolution(
            3,
            4,
            L,
            M,
            SphericalLayout(L, M, order="m_block"),
            internal_weights=kind == 2,
            edge_channels_list=[5, 6, 6] if kind == 1 else None,
            extra_m0_output_channels=2 if kind == 1 else None,
            radial_input="precomputed" if kind == 1 else "raw",
            weight_state="snapshot",
        ).to(device)
    report = convert_so2_module(source, target)
    D = target.coefficient_layout.dim
    gate_width = target.radial_gate.num_gates * 3 if kind == 1 else 0
    feature_width = 5 * D * 3
    x = torch.randn(feature_width + 5 * gate_width, dtype=dtype, device=device) * 0.2

    def call(module, value):
        features = value[:feature_width].reshape(5, D, 3)
        output = (
            module(features, value[feature_width:].reshape(5, gate_width))
            if kind == 1
            else module(features)
        )
        if kind == 1:
            output = torch.cat((output[0].flatten(1), output[1]), dim=-1)
        return output.reshape(5, -1, 1, 1)

    probe = torch.randn_like(call(source, x))
    _check(
        source,
        target,
        report,
        x,
        reference_call=call,
        target_call=call,
        input_hvp_projections=3,
        input_representation_axes=(0,),
        objective=lambda y: ((y * probe).sum() * 0.1).sin() + 0.03 * y.square().sum(),
    )
    for original, native in zip(source.so2_m_conv, target.so2_m_conv):
        a, b = [
            torch.autograd.grad(
                call(m, x.detach().requires_grad_()).sum(), p, allow_unused=True
            )[0]
            for m, p in ((source, original.fc.weight), (target, native.fc.weights))
        ]
        assert a is b is None


@pytest.mark.contract
def test_source_cold_replaces_ready_target_and_invalid_cache_is_atomic():
    source, target = _block(torch.float64, "cpu")
    target.refresh_cache()
    assert not convert_so2_module(source, target).cache_states[0].ready
    assert not target.cache_ready
    source._build_w_block()
    target.refresh_cache()
    with torch.no_grad():
        source.fc.weight.add_(0.4)
    source._w_block[0, -1].add_(1)
    old_params = copy.deepcopy(target.state_dict())
    old_cache = target.cached_weights.clone()
    with pytest.raises(ConversionError, match="complex block structure"):
        convert_so2_module(source, target)
    assert target.cache_ready and torch.equal(old_cache, target.cached_weights)
    assert all(
        torch.equal(value, target.state_dict()[name])
        for name, value in old_params.items()
    )
    source._build_w_block()
    session = ConversionSession(source, target)
    with session.planning():
        map_so2_snapshot(session, source, target)
    target.cache_ready = False
    with pytest.raises(ConversionError, match="changed during conversion"):
        session.finish(source_constant=lambda _: None, target_constant=lambda _: None)
    assert torch.equal(old_cache, target.cached_weights)


@pytest.mark.contract
def test_cached_to_live_conversion_is_rejected_and_frozen_flags_preserved():
    source, target = _block(torch.float64, "cpu")
    source.requires_grad_(False)
    target.requires_grad_(False)
    source._build_w_block()
    assert convert_so2_module(source, target).complete
    assert not target.fc.weights.requires_grad
    live = SO2_m_Conv(1, 3, 4, 2, 2).double()
    session = ConversionSession(source, live)
    with pytest.raises(ConversionError, match="snapshot conversion"):
        session.so2_blocks([source], live.fc)


@pytest.mark.contract
@pytest.mark.compile
@pytest.mark.cuda
def test_cached_so2_cuda_compile_export_and_prepared_input_three_hvps(dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    source, target = _block(dtype, "cuda")
    source._build_w_block()
    convert_so2_module(source, target)
    x = torch.randn(5, 2, 6, device="cuda", dtype=dtype, requires_grad=True)
    compiled = torch.compile(target, fullgraph=True, dynamic=False)
    compiled(x)
    compiled_value = _value(compiled, x)
    _compare(
        _value(source, x),
        compiled_value,
        "compiled cached SO2",
        representation_axes=(1,),
    )
    assert (
        torch.autograd.grad(
            compiled_value.square().sum(), target.fc.weights, allow_unused=True
        )[0]
        is None
    )
    probe = torch.randn_like(_value(target, x))
    gradient = torch.func.grad(
        lambda v: ((_value(target, v) * probe).sum() * 0.1).sin()
    )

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
                "compiled snapshot three HVP",
                second=True,
                representation_axes=(1,),
            )
    exported = torch.export.export(target, (x.detach(),))
    _compare(
        _value(target, x),
        _value(exported.module(), x),
        "exported cached SO2",
        representation_axes=(1,),
    )
