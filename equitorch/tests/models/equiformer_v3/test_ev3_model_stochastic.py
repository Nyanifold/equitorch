"""EV3 model configuration and original-module training composition.

Energy and labels are invariant; forces carry a Cartesian vector and stress
carries two Cartesian indices. Source random_detached frames retain their
declared coefficient basis; these tests assert migration agreement rather than
claiming physical covariance of that source convention. Input gradients/HVPs
carry Cartesian coordinates and parameter maps use source-coordinate Frobenius.
Grid-point masks are orientation-dependent fields; fixed masks do not imply
SO(3) equivariance. Translation preserves graph differences and seeded masks.
"""

import copy
import json
import os
from pathlib import Path
import subprocess
import pytest
import torch

from equitorch.convert import ConversionError
from equitorch.convert.models.equiformer_v3 import convert_weights
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.tests.utils.metrics import _compare, _record_metrics, _METRICS  # noqa: F401
from equitorch.tests.utils import symmetry, equiformer_v3 as utils

from equitorch.tests.utils.ev3_model_stochastic_helpers import (
    _cfg as _cfg,
    _pair as _pair,
    _verify_original_top as _verify_original_top,
    _compiled_model_case as _compiled_model_case,
    _verify_compiled_training as _verify_compiled_training,
)

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.parametrize("grid", [False, True])
@pytest.mark.parametrize("training", [False, True])
def test_actual_module_composition_nonzero_dropout_model(grid, training, dtype, device):
    torch.manual_seed(404)
    cfg = _cfg(grid)
    source, target, conversion = _pair(cfg, dtype, device, training)
    frame = dict(
        pos=torch.tensor([[0.1, -0.2, 0.3], [0.8, 0.2, -0.1], [-0.3, 0.9, 0.4]],
                         dtype=dtype, device=device),
        atomic_numbers=torch.tensor([1, 6, 8], device=device),
    )
    second = dict(pos=frame['pos'][:2] + 0.2,
                  atomic_numbers=frame['atomic_numbers'][:2])
    data = utils.fixture_data([frame, second], cfg, dtype)
    x = data['pos'].detach().requires_grad_(True)
    rng_devices = [torch.cuda.current_device()] if device == "cuda" else []

    def call(module, pos):
        inputs = {k: v.clone() for k, v in data.items()}
        inputs['pos'] = pos
        edges = inputs['edge_index']
        inputs['edge_vectors'] = pos[edges[1]] - pos[edges[0]] + inputs['edge_cell_shift']
        inputs['edge_lengths'] = inputs['edge_vectors'].norm(dim=-1, keepdim=True)
        with torch.random.fork_rng(devices=rng_devices), utils.default_dtype(dtype):
            torch.manual_seed(440)
            output = module(inputs)
            state = (torch.get_rng_state().clone(),
                     torch.cuda.get_rng_state().clone() if device == "cuda" else None)
        return output, state

    a, ra = call(source, x)
    b, rb = call(target, x)
    assert torch.equal(ra[0], rb[0])
    if device == "cuda":
        assert torch.equal(ra[1], rb[1])
    axes = {'total_energy': (), 'forces': (-1,), 'stress': (-2, -1)}
    probes = {name: torch.randn_like(a[name]) for name in axes}

    def shaped(value, name):
        return value.reshape(-1, 3, 3) if name == 'stress' else value

    for name, rep in axes.items():
        assert a[name].norm() > 1e-5
        _compare(shaped(a[name], name), shaped(b[name], name),
                 "nonzero model " + name, representation_axes=rep)

    def loss(out):
        score = sum((out[k] * probes[k]).sum() for k in axes)
        return 0.2 * score.sin() + 0.03 * sum(out[k].square().sum() for k in axes)

    ga = torch.autograd.grad(loss(a), x, create_graph=True)[0]
    gb = torch.autograd.grad(loss(b), x, create_graph=True)[0]
    _compare(ga, gb, "nonzero model input gradient", representation_axes=(-1,))
    for _ in range(3):
        direction = torch.randn_like(x)
        ha = torch.autograd.grad((ga * direction).sum(), x, retain_graph=True)[0]
        hb = torch.autograd.grad((gb * direction).sum(), x, retain_graph=True)[0]
        assert ha.norm() > 1e-5
        _compare(ha, hb, "nonzero model input HVP", second=True,
                 representation_axes=(-1,))
    metrics = parameter_gradient_check(
        conversion, source, target, variable=x,
        reference_objective=lambda m, v: loss(call(m, v)[0]),
        target_objective=lambda m, v: loss(call(m, v)[0]),
        parameter_hvp_projections=3,
    )()
    _METRICS.extend(dict(name=k, dtype=str(dtype), worst_l2=m.worst_l2,
                         reference_norm=m.reference_norm) for k, m in metrics.items())

    with utils.default_dtype(dtype):
        restored_model = utils.build_eqt_model(cfg).to(device)
    for clone in (copy.deepcopy(target), restored_model):
        clone.train(training)
        clone.load_state_dict(target.state_dict())
        restored, _ = call(clone, x)
        for name, rep in axes.items():
            _compare(shaped(b[name], name), shaped(restored[name], name),
                     "stochastic model state/copy " + name, representation_axes=rep)
    translated, _ = call(target, x + x.new_tensor([0.3, -0.2, 0.7]))
    for name, rep in axes.items():
        _compare(shaped(b[name], name), shaped(translated[name], name),
                 "stochastic model translation " + name, representation_axes=rep)


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("slot", ["energy", "force", "stress", "backbone"])
def test_full_model_dropout_contract_rejection_is_atomic(slot):
    cfg = _cfg()
    source, target, _ = _pair(cfg, torch.float32, 'cpu', True)
    branch = {
        "energy": target.energy_block,
        "force": target.force_block,
        "stress": target.stress_block.act,
        "backbone": target.blocks[0].ga,
    }[slot]
    if slot == 'energy':
        branch.dropout = torch.nn.Dropout(0.2)
    elif slot == 'stress':
        branch.gate_act = torch.nn.Sequential(branch.gate_act, torch.nn.Dropout(0.2))
    else:
        branch.alpha_dropout = torch.nn.Dropout(0.3)
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ConversionError, match="Dropout|dropout"):
        convert_weights(source, target)
    assert all(torch.equal(before[k], v) for k, v in target.state_dict().items())


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.subprocess
def test_untouched_original_top_level_model(dtype, device):
    # The old EV3 fairchem and current UMA use the same absolute package name.
    # A fresh process selects the actual EV3 package without replacing modules,
    # graph methods, reference forward or any backend inside a shared namespace.
    root = Path(__file__).resolve().parents[4]
    env = os.environ.copy()
    env['PYTHONPATH'] = str(root / 'references/equiformer_v3/src') + os.pathsep + env.get('PYTHONPATH', '')
    script = (
        'import torch; from equitorch.tests.utils.ev3_model_stochastic_helpers import _verify_original_top; '
        f'_verify_original_top(torch.{str(dtype).split(".")[-1]}, {device!r})'
    )
    result = subprocess.run(
        ['uv', 'run', '--no-sync', 'python', '-c', script], cwd=root, env=env,
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    line = next(s for s in result.stdout.splitlines() if s.startswith('EV3_ORIGINAL_METRICS='))
    _METRICS.extend(json.loads(line.split('=', 1)[1]))


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is unavailable')
@pytest.mark.parametrize('grid', [False, True])
def test_nonzero_configuration_fullgraph_eval(grid, dtype):
    torch._dynamo.reset()
    torch.manual_seed(840)
    model, data = _compiled_model_case(grid, dtype)
    model.eval()
    compiled = torch.compile(model, fullgraph=True, dynamic=False)
    compiled(dict(data))
    x = data['pos'].detach().requires_grad_(True)
    a, b = model(dict(data, pos=x)), compiled(dict(data, pos=x))
    objective = []
    for key, axes in [('total_energy', ()), ('forces', (-1,)), ('stress', (-2, -1))]:
        left, right = a[key], b[key]
        if key == 'stress':
            left, right = left.reshape(-1, 3, 3), right.reshape(-1, 3, 3)
        _compare(left, right, 'fullgraph model eval ' + key, representation_axes=axes)
        probe = torch.randn_like(a[key])
        objective.append(((a[key] * probe).sum(), (b[key] * probe).sum()))
    params = tuple(model.parameters())
    ga = torch.autograd.grad(sum(v[0] for v in objective), (x, *params))
    gb = torch.autograd.grad(sum(v[1] for v in objective), (x, *params))
    _compare(ga[0], gb[0], 'fullgraph model eval input gradient', representation_axes=(-1,))
    for i, (left, right) in enumerate(zip(ga[1:], gb[1:])):
        _compare(left, right, f'fullgraph model eval parameter gradient {i}',
                 representation_axes=tuple(range(left.ndim)))


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is unavailable')
@pytest.mark.parametrize('grid', [False, True])
def test_nonzero_training_fullgraph_directional_derivatives(grid):
    _verify_compiled_training(grid)


