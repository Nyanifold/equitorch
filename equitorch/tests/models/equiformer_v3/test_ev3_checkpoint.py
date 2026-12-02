"""Independent block recomputation policy and exact source AD/RNG contracts.

Energy is invariant, forces carry Cartesian vectors, stress carries two
Cartesian axes. Position gradients/HVPs use the Cartesian action; parameter
coordinates use source-coordinate Frobenius. Grid masks are sampled fields,
not fixed SO(3)-invariant gates. All paired executions replay the same RNG.
Source direct models retain their declared detached-frame coordinate contract;
native smooth-frame cases differentiate live rotations through checkpoints.
"""

import copy
import json
import os
from pathlib import Path
import subprocess

import pytest
import torch

from equitorch.tests.utils.ev3_model_stochastic_helpers import _cfg
from equitorch.tests.utils.metrics import _compare, _record_metrics, _METRICS  # noqa: F401
from equitorch.tests.utils import symmetry, equiformer_v3 as utils

dtype, device = symmetry.dtype, symmetry.device


def _inputs(cfg, dtype, device):
    frame = dict(
        pos=torch.tensor([[0.1, -0.2, 0.3], [0.8, 0.2, -0.1], [-0.3, 0.9, 0.4]],
                         dtype=dtype, device=device),
        atomic_numbers=torch.tensor([1, 6, 8], device=device),
    )
    data = utils.fixture_data([frame, frame], cfg, dtype)
    data.pop('edge_vectors')
    data.pop('edge_lengths')
    return data


def _state(device):
    return (torch.get_rng_state().clone(),
            torch.cuda.get_rng_state().clone() if device == 'cuda' else None)


def _same_state(a, b):
    assert torch.equal(a[0], b[0])
    if a[1] is not None:
        assert torch.equal(a[1], b[1])


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.parametrize('grid', [False, True])
def test_checkpoint_preserves_forward_parameters_hvp_rng(grid, dtype, device):
    torch.manual_seed(265)
    cfg = _cfg(grid)
    cfg.update(frame_policy='smooth', norm_type='merge_layer_norm')
    with utils.default_dtype(dtype):
        plain = utils.build_eqt_model(cfg).to(device)
    enabled = copy.deepcopy(plain)
    enabled.gradient_checkpointing_block_list = (1, 0)
    assert set(plain.state_dict()) == set(enabled.state_dict())
    assert list(dict(plain.named_parameters())) == list(dict(enabled.named_parameters()))
    data = _inputs(cfg, dtype, device)
    x = data['pos'].detach().requires_grad_(True)
    devices = [torch.cuda.current_device()] if device == 'cuda' else []

    def call(module, pos):
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(266)
            return module(dict(data, pos=pos)), _state(device)

    entries = []
    hook = enabled.blocks[0].register_forward_pre_hook(lambda *_: entries.append(1))
    try:
        a, ra = call(plain, x)
        b, rb = call(enabled, x)
        _same_state(ra, rb)
        assert len(entries) == 1
        axes = {'total_energy': (), 'forces': (-1,), 'stress': (-2, -1)}
        probes = {key: torch.randn_like(a[key]) for key in axes}
        for key, rep in axes.items():
            left, right = a[key], b[key]
            if key == 'stress':
                left, right = left.reshape(-1, 3, 3), right.reshape(-1, 3, 3)
            _compare(left, right, 'checkpoint output ' + key, representation_axes=rep)

        def objective(out):
            score = sum((out[key] * p).sum() for key, p in probes.items())
            return 0.2 * score.sin() + 0.03 * sum(out[key].square().sum() for key in axes)

        params_a, params_b = tuple(plain.parameters()), tuple(enabled.parameters())
        ga = torch.autograd.grad(objective(a), (x, *params_a), create_graph=True)
        state = _state(device)
        gb = torch.autograd.grad(objective(b), (x, *params_b), create_graph=True)
        _same_state(state, _state(device))
        assert len(entries) > 1  # Recomputed a real mathematical block.
        for i, (left, right) in enumerate(zip(ga, gb)):
            _compare(left, right, f'checkpoint gradient {i}',
                     representation_axes=(-1,) if i == 0 else tuple(range(left.ndim)))
        for _ in range(3):
            directions = tuple(torch.randn_like(v) for v in (x, *params_a))
            ha = torch.autograd.grad(
                sum((g * d).sum() for g, d in zip(ga, directions)),
                (x, *params_a), retain_graph=True,
            )
            state = _state(device)
            hb = torch.autograd.grad(
                sum((g * d).sum() for g, d in zip(gb, directions)),
                (x, *params_b), retain_graph=True,
            )
            _same_state(state, _state(device))
            assert ha[0].norm() > 1e-5
            for i, (left, right) in enumerate(zip(ha, hb)):
                _compare(left, right, f'checkpoint joint HVP/mixed {i}', second=True,
                         representation_axes=(-1,) if i == 0 else tuple(range(left.ndim)))
    finally:
        hook.remove()
    for mode in (False, True):
        plain.train(mode)
        enabled.train(mode)
        with torch.no_grad():
            a, ra = call(plain, x)
            b, rb = call(enabled, x)
        _same_state(ra, rb)
        for key in axes:
            _compare(a[key], b[key], 'checkpoint no-grad ' + key,
                     representation_axes=() if key == 'total_energy' else (-1,))


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize('flags', [[], [0], [0, 2], [0, True], ['1', 0], [1., 0]])
def test_invalid_checkpoint_configuration_rejected(flags):
    cfg = _cfg()
    cfg['gradient_checkpointing_block_list'] = flags
    with pytest.raises(ValueError, match='one integer 0/1'):
        utils.build_eqt_model(cfg)


@pytest.mark.model
@pytest.mark.parity
def test_checkpoint_configuration_is_constructor_metadata():
    flags = [1, 0]
    cfg = _cfg(True)
    cfg.update(gradient_checkpointing_block_list=flags,
               attn_activation='sep-merge_gates2_swiglu_mem',
               ffn_activation='sep-merge_gates2_swiglu_mem')
    model = utils.build_eqt_model(cfg)
    flags[0] = 0
    assert model.gradient_checkpointing_block_list == (1, 0)
    assert model.blocks[0].ga.activation == 'sep-merge_gates2_swiglu'
    assert model.blocks[1].ga.activation == 'sep-merge_gates2_swiglu_mem'
    assert not model.blocks[0].ga.act.checkpoint
    assert model.blocks[1].ga.act.checkpoint
    assert not model.blocks[0].ffn.grid_checkpoint
    assert model.blocks[1].ffn.grid_checkpoint


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.subprocess
@pytest.mark.parametrize('memory_names', [False, True])
def test_untouched_original_checkpoint_network(memory_names, dtype, device):
    # Select the actual EV3 package in a fresh process, leaving both old EV3
    # and current UMA absolute namespaces and every reference implementation intact.
    root = Path(__file__).resolve().parents[4]
    env = os.environ.copy()
    env['PYTHONPATH'] = str(root / 'references/equiformer_v3/src') + os.pathsep + env.get('PYTHONPATH', '')
    script = (
        'import torch; from equitorch.tests.utils.ev3_model_stochastic_helpers import _verify_original_top; '
        f'_verify_original_top(torch.{str(dtype).split(".")[-1]}, {device!r}, '
        f'checkpoint_blocks=(1,1), memory_names={memory_names!r})'
    )
    result = subprocess.run(
        ['uv', 'run', '--no-sync', 'python', '-c', script], cwd=root, env=env,
        capture_output=True, text=True, timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    line = next(s for s in result.stdout.splitlines() if s.startswith('EV3_ORIGINAL_METRICS='))
    _METRICS.extend(json.loads(line.split('=', 1)[1]))


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.cuda
def test_checkpoint_keeps_each_forward_geometry_live(dtype, device):
    torch.manual_seed(735)
    cfg = _cfg(True)
    cfg.update(frame_policy='smooth', norm_type='merge_layer_norm')
    with utils.default_dtype(dtype):
        plain = utils.build_eqt_model(cfg).to(device)
    enabled = copy.deepcopy(plain)
    enabled.gradient_checkpointing_block_list = (1, 1)
    data = _inputs(cfg, dtype, device)
    first = data['pos'].detach().requires_grad_(True)
    second = (first.detach() * 1.17 + 0.2).requires_grad_(True)
    devices = [torch.cuda.current_device()] if device == 'cuda' else []

    def objective(model):
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(736)
            a = model(dict(data, pos=first))
            b = model(dict(data, pos=second))
        return sum(a[k].square().sum() + 0.7 * b[k].square().sum()
                   for k in ('total_energy', 'forces', 'stress'))

    left, right = objective(plain), objective(enabled)
    _compare(left, right, 'two-forward objective', representation_axes=())
    ga = torch.autograd.grad(left, (first, second), create_graph=True)
    gb = torch.autograd.grad(right, (first, second), create_graph=True)
    for a, b in zip(ga, gb):
        _compare(a, b, 'two-forward checkpoint gradient', representation_axes=(-1,))
    for _ in range(3):
        directions = (torch.randn_like(first), torch.randn_like(second))
        ha = torch.autograd.grad(sum((g * d).sum() for g, d in zip(ga, directions)),
                                 (first, second), retain_graph=True)
        hb = torch.autograd.grad(sum((g * d).sum() for g, d in zip(gb, directions)),
                                 (first, second), retain_graph=True)
        for a, b in zip(ha, hb):
            _compare(a, b, 'two-forward checkpoint HVP', second=True,
                     representation_axes=(-1,))


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is unavailable')
@pytest.mark.parametrize('grid', [False, True])
def test_checkpoint_fullgraph_outputs_and_gradients(grid, dtype):
    from equitorch.tests.utils.ev3_model_stochastic_helpers import _compiled_model_case

    torch._dynamo.reset()
    torch.manual_seed(328)
    model, data = _compiled_model_case(grid, dtype, checkpoint_blocks=(1, 1))
    model.eval()
    compiled = torch.compile(model, fullgraph=True, dynamic=False)
    compiled(dict(data))
    x = data['pos'].detach().requires_grad_(True)
    a, b = model(dict(data, pos=x)), compiled(dict(data, pos=x))
    losses = [x.new_zeros(()), x.new_zeros(())]
    for key, axes in [('total_energy', ()), ('forces', (-1,)), ('stress', (-2, -1))]:
        left, right = a[key], b[key]
        if key == 'stress':
            left, right = left.reshape(-1, 3, 3), right.reshape(-1, 3, 3)
        _compare(left, right, 'compiled checkpoint ' + key, representation_axes=axes)
        probe = torch.randn_like(a[key])
        losses[0] += (a[key] * probe).sum()
        losses[1] += (b[key] * probe).sum()
    params = tuple(model.parameters())
    ga = torch.autograd.grad(losses[0], (x, *params))
    gb = torch.autograd.grad(losses[1], (x, *params))
    for i, (left, right) in enumerate(zip(ga, gb)):
        _compare(left, right, f'compiled checkpoint gradient {i}',
                 representation_axes=(-1,) if i == 0 else tuple(range(left.ndim)))


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is unavailable')
@pytest.mark.parametrize('grid', [False, True])
def test_checkpoint_training_fullgraph_directional_derivatives(grid):
    from equitorch.tests.utils.ev3_model_stochastic_helpers import _verify_compiled_training

    _verify_compiled_training(grid, checkpoint_blocks=(1, 1), random_seeds=(834, 835, 836))


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.parametrize('gates', [False, True])
def test_original_grid_mlp_checkpoint_and_source_parameter_gradients(gates, dtype, device):
    from equitorch.nn.models.equiformer_v3 import FeedForwardNetwork
    from equitorch.convert.models.equiformer_v3 import convert_ffn
    from equitorch.convert.base.verification import parameter_gradient_check

    torch.manual_seed(912)
    kind = 'sep-merge_gates2_swiglu' if gates else 'sep-merge_s2_swiglu'
    args = dict(num_in_channels=4, num_hidden_channels=6, num_out_channels=3,
                lmax=2, mmax=1, grid_resolution_list=[8, 8],
                use_grid_mlp=True, dropout=0.2)
    with utils.default_dtype(dtype):
        original = utils.REF['transformer_block'].FeedForwardNetwork(
            **args, activation=kind + '_mem').to(device)
        oracle = utils.REF['transformer_block'].FeedForwardNetwork(
            **args, activation=kind).to(device)
        target = FeedForwardNetwork(**args, activation=kind + '_mem').to(device)
    oracle.load_state_dict(original.state_dict())
    conversion = convert_ffn(original, target)
    assert conversion.complete and target.grid_checkpoint
    x = torch.randn(4, 9, 4, dtype=dtype, device=device, requires_grad=True)
    other = x.detach().clone().requires_grad_(True)
    devices = [torch.cuda.current_device()] if device == 'cuda' else []

    def seeded(call):
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(913)
            return call()

    a = seeded(lambda: original(x))
    b = seeded(lambda: target(other))
    _compare(a, b, 'actual reentrant FFN forward', representation_axes=(-2,))
    probe = torch.randn_like(a)

    def loss(value):
        return (value * probe).sum().sin() + 0.1 * value.square().sum()

    # The original reentrant branch supports ordinary backward, but rejects
    # autograd.grad. Execute its real backward, then compare the target in its
    # exact source parameter coordinates through the executable weight map.
    state = _state(device)
    loss(a).backward()
    _same_state(state, _state(device))
    gx = x.grad.detach().clone()
    expected = {name: None if p.grad is None else p.grad.detach().clone()
                for name, p in original.named_parameters()}
    original.zero_grad(set_to_none=True)
    source_state = dict(original.named_parameters(remove_duplicate=False))
    source_state.update(dict(original.named_buffers(remove_duplicate=False)))
    mapped = conversion.mapped_parameters(source_state, target=target)
    b = seeded(lambda: torch.func.functional_call(target, mapped, (other,), tie_weights=False))
    state = _state(device)
    loss(b).backward()
    _same_state(state, _state(device))
    _compare(gx, other.grad, 'actual reentrant FFN input gradient', representation_axes=(-2,))
    for name, p in original.named_parameters():
        wanted = expected[name]
        assert (wanted is None) == (p.grad is None)
        if wanted is not None:
            _compare(wanted, p.grad, 'actual FFN source parameter gradient ' + name,
                     representation_axes=tuple(range(p.ndim)))
    with pytest.raises(RuntimeError, match='use_reentrant|incompatible'):
        torch.autograd.grad(seeded(lambda: original(x)).sum(), x)

    # Use the actual non-recomputed class for the common mathematical HVP oracle.
    # Execution policies may differ without introducing a new operation/weights.
    plain_conversion = convert_ffn(oracle, target)
    a, b = seeded(lambda: oracle(x)), seeded(lambda: target(x))
    ga = torch.autograd.grad(loss(a), x, create_graph=True)[0]
    gb = torch.autograd.grad(loss(b), x, create_graph=True)[0]
    _compare(ga, gb, 'grid checkpoint gradient', representation_axes=(-2,))
    for _ in range(3):
        direction = torch.randn_like(x)
        ha = torch.autograd.grad((ga * direction).sum(), x, retain_graph=True)[0]
        hb = torch.autograd.grad((gb * direction).sum(), x, retain_graph=True)[0]
        _compare(ha, hb, 'grid checkpoint HVP', second=True, representation_axes=(-2,))
    checked = parameter_gradient_check(
        plain_conversion, oracle, target, variable=x,
        reference_objective=lambda m, v: loss(seeded(lambda: m(v))),
        target_objective=lambda m, v: loss(seeded(lambda: m(v))),
        parameter_hvp_projections=3,
    )()
    _METRICS.extend(dict(name='grid checkpoint ' + k, dtype=str(dtype),
                         worst_l2=v.worst_l2, reference_norm=v.reference_norm)
                    for k, v in checked.items())


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is unavailable')
@pytest.mark.parametrize('gates', [False, True])
def test_grid_mlp_checkpoint_fullgraph(gates, dtype):
    from equitorch.nn.models.equiformer_v3 import FeedForwardNetwork
    from equitorch.convert.models.equiformer_v3 import convert_ffn

    torch._dynamo.reset()
    torch.manual_seed(914)
    kind = 'sep-merge_gates2_swiglu' if gates else 'sep-merge_s2_swiglu'
    args = dict(num_in_channels=4, num_hidden_channels=6, num_out_channels=3,
                lmax=2, mmax=1, grid_resolution_list=[8, 8], use_grid_mlp=True,
                dropout=0.2)
    with utils.default_dtype(dtype):
        source = utils.REF['transformer_block'].FeedForwardNetwork(
            **args, activation=kind).cuda().eval()
        model = FeedForwardNetwork(**args, activation=kind + '_mem').cuda().eval()
    assert convert_ffn(source, model).complete
    compiled = torch.compile(model, fullgraph=True, dynamic=False)
    x = torch.randn(4, 9, 4, dtype=dtype, device='cuda', requires_grad=True)
    compiled(x)
    a, b = model(x), compiled(x)
    _compare(a, b, 'compiled grid checkpoint output', representation_axes=(-2,))
    probe = torch.randn_like(a)
    params = tuple(model.parameters())
    ga = torch.autograd.grad((a * probe).sum(), (x, *params))
    gb = torch.autograd.grad((b * probe).sum(), (x, *params))
    for i, (left, right) in enumerate(zip(ga, gb)):
        _compare(left, right, f'compiled grid checkpoint gradient {i}',
                 representation_axes=(-2,) if i == 0 else tuple(range(left.ndim)))


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.cuda
def test_shared_checkpoint_compiled_random_scalar_program(device):
    from equitorch.nn.execution import checkpoint_call

    torch._dynamo.reset()
    torch.manual_seed(817)
    x = torch.randn(7, 3, dtype=torch.float64, device=device, requires_grad=True)
    w = torch.randn(3, 3, dtype=torch.float64, device=device, requires_grad=True)

    def operation(v, weight):
        y = torch.sin(v @ weight)
        noise = (0.8 + torch.rand((7, 1), dtype=v.dtype, device=v.device)).floor() / 0.8
        return torch.nn.functional.dropout(y, 0.2, True) * noise

    def call(v, weight):
        return checkpoint_call(operation, v, weight).square().sum().sin()

    compiled = torch.compile(call, fullgraph=True, dynamic=False)
    compiled(x, w)
    devices = [torch.cuda.current_device()] if device == 'cuda' else []

    def replay(v, weight):
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(818)
            return compiled(v, weight)

    a = replay(x, w)
    _compare(a, replay(x, w), 'compiled checkpoint scalar RNG replay', representation_axes=())
    gx, gw = torch.autograd.grad(a, (x, w))
    assert gx.norm() > 1e-4 and gw.norm() > 1e-4
    for _ in range(3):
        dx, dw = torch.randn_like(x), torch.randn_like(w)
        size = (dx.square().sum() + dw.square().sum()).sqrt()
        dx, dw = dx / size, dw / size
        h = 1e-3
        high = (replay(x + h * dx, w + h * dw) - replay(x - h * dx, w - h * dw)) / (2 * h)
        low = (replay(x + h / 2 * dx, w + h / 2 * dw) -
               replay(x - h / 2 * dx, w - h / 2 * dw)) / h
        _compare((gx * dx).sum() + (gw * dw).sum(), (4 * low - high) / 3,
                 'compiled scalar checkpoint direction', second=True, representation_axes=())


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.cuda
def test_checkpoint_conservative_force_stress_loss_higher_derivatives(dtype, device):
    from equitorch.nn.models.equiformer_v3 import EquiformerV3GradientModel

    torch.manual_seed(315)
    cfg = _cfg(True)
    cfg.update(frame_policy='smooth', norm_type='merge_layer_norm')
    with utils.default_dtype(dtype):
        plain = EquiformerV3GradientModel(**cfg).to(device).train()
    enabled = copy.deepcopy(plain)
    assert dict(enabled.named_modules())["force_out.func"] is enabled.force_out.func
    enabled.force_out.func.gradient_checkpointing_block_list = (1, 1)
    data = _inputs(cfg, dtype, device)
    data['cell'] = torch.eye(3, dtype=dtype, device=device).expand(2, 3, 3) * 10
    x = data['pos'].detach().requires_grad_(True)
    devices = [torch.cuda.current_device()] if device == 'cuda' else []

    def call(model):
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(316)
            return model(dict(data, pos=x))

    a, b = call(plain), call(enabled)
    probes = {}
    for key, axes in [('total_energy', ()), ('forces', (-1,)), ('stress', (-2, -1))]:
        _compare(a[key], b[key], 'conservative checkpoint ' + key, representation_axes=axes)
        probes[key] = torch.randn_like(a[key])

    def loss(out):
        score = sum((out[key] * p).sum() for key, p in probes.items())
        return score.sin() + 0.1 * sum(out[key].square().sum() for key in probes)

    params_a, params_b = tuple(plain.parameters()), tuple(enabled.parameters())
    ga = torch.autograd.grad(loss(a), (x, *params_a), create_graph=True)
    gb = torch.autograd.grad(loss(b), (x, *params_b), create_graph=True)
    for i, (left, right) in enumerate(zip(ga, gb)):
        _compare(left, right, f'conservative checkpoint loss gradient {i}',
                 representation_axes=(-1,) if i == 0 else tuple(range(left.ndim)))
    for _ in range(3):
        directions = tuple(torch.randn_like(v) for v in (x, *params_a))
        ha = torch.autograd.grad(sum((g * d).sum() for g, d in zip(ga, directions)),
                                 (x, *params_a), retain_graph=True)
        hb = torch.autograd.grad(sum((g * d).sum() for g, d in zip(gb, directions)),
                                 (x, *params_b), retain_graph=True)
        for i, (left, right) in enumerate(zip(ha, hb)):
            _compare(left, right, f'conservative checkpoint loss joint HVP {i}', second=True,
                     representation_axes=(-1,) if i == 0 else tuple(range(left.ndim)))
