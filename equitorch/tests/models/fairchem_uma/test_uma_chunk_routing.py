"""UMA routing is bound to each forward and restored after chunk execution.

Node features carry SO(3) on their coefficient axis. Positions/gradients/HVPs
are Cartesian vectors; expert coefficients, graph counts and parameters are
invariant. Fixed source-basis conversion is applied before representation L2.
Repeated forwards transport independent geometry, conditions and row domains.
"""

import copy
import pytest
import torch

from equitorch.tests.utils.uma_expert_backbone_helpers import _pair, _data, _basis
from equitorch.tests.utils.fairchem import RefData
from equitorch.tests.utils.metrics import _compare, _METRICS, _record_metrics  # noqa: F401
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils import symmetry
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.nn.models.fairchem.mole import capture_mole_routing, mole_routing_scope
from equitorch.data import prepare_graph_partition

from equitorch.tests.utils.uma_chunk_routing_helpers import (
    _second as _second,
    _native as _native,
)

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.parametrize('mode,shared', [('so2', False), ('all', True)])
def test_actual_no_checkpoint_source_multiple_forward_routes(mode, shared, dtype, device):
    torch.manual_seed(741)
    source, target, report = _pair(
        dtype, device, projections=mode, shared=shared, node_partition='edges',
        composition=True, dropout=0.2,
    )
    source.train()
    target.train()
    target.edge_degree_embedding.activation_checkpoint_chunk_size = 3
    for block in target.blocks:
        block.edge_wise.activation_checkpoint_chunk_size = 4
    first = _data(dtype, device)
    second = _second(first)
    x = torch.cat((first['pos'], second['pos'])).detach().requires_grad_(True)
    basis = _basis(dtype, device)
    devices = [torch.cuda.current_device()] if device == 'cuda' else []

    def call(model, pos, original):
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(742)
            if original:
                a = model(RefData(**dict(first, pos=pos[:6])))['node_embedding']
                b = model(RefData(**dict(second, pos=pos[6:])))['node_embedding']
            else:
                a = basis(model(_native(first, pos[:6]))['node_embedding'])
                b = basis(model(_native(second, pos[6:]))['node_embedding'])
            return a, b

    a, b = call(source, x, True), call(target, x, False)
    for left, right in zip(a, b):
        _compare(left, right, 'actual two-forward features', representation_axes=(-2,))
    latest = target.global_mole_tensors
    coefficients, sizes = latest.expert_mixing_coefficients, latest.mole_sizes
    assert sizes == (2, 2) and latest.ac_start_idx == 0
    probes = tuple(torch.randn_like(y) for y in a)

    def loss(values):
        score = sum((v * p).sum() for v, p in zip(values, probes)) / 30
        return score.sin() + 0.01 * sum(v.square().sum() for v in values)

    ga = torch.autograd.grad(loss(a), x, create_graph=True)[0]
    gb = torch.autograd.grad(loss(b), x, create_graph=True)[0]
    _compare(ga, gb, 'two-forward source input gradient', representation_axes=(-1,))
    for _ in range(3):
        direction = torch.randn_like(x)
        ha = torch.autograd.grad((ga * direction).sum(), x, retain_graph=True)[0]
        hb = torch.autograd.grad((gb * direction).sum(), x, retain_graph=True)[0]
        assert ha[:6].norm() > 1e-5 and ha[6:].norm() > 1e-5
        _compare(ha, hb, 'two-forward source HVP', second=True, representation_axes=(-1,))
    assert latest.expert_mixing_coefficients is coefficients
    assert latest.mole_sizes is sizes and latest.ac_start_idx == 0
    checked = parameter_gradient_check(
        report, source, target, variable=x,
        reference_objective=lambda m, v: loss(call(m, v, True)),
        target_objective=lambda m, v: loss(call(m, v, False)),
        parameter_hvp_projections=3,
    )()
    _METRICS.extend(dict(name='two-forward ' + key, dtype=str(dtype),
                         worst_l2=value.worst_l2, reference_norm=value.reference_norm)
                    for key, value in checked.items())


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize('backward', [False, True])
def test_chunk_failure_restores_router_state(backward, dtype, device):
    _, model, _ = _pair(dtype, device, checkpoint=True)
    data = _data(dtype, device)
    x = data['pos'].detach().requires_grad_(True)
    if backward:
        result = model(_native(data, x))['node_embedding']
    edge = model.blocks[0].edge_wise
    calls = []

    def fail(*_):
        calls.append(model.global_mole_tensors.ac_start_idx)
        if model.global_mole_tensors.ac_start_idx > 0:
            raise RuntimeError('injected chunk failure')

    hook = edge.act.register_forward_pre_hook(fail)
    try:
        with pytest.raises(RuntimeError, match='injected chunk failure'):
            if backward:
                torch.autograd.grad(result.square().sum(), x)
            else:
                model(_native(data, x))
    finally:
        hook.remove()
    assert any(offset > 0 for offset in calls)
    assert model.global_mole_tensors.ac_start_idx == 0
    # A failed run must not poison an ordinary subsequent forward.
    assert torch.isfinite(model(_native(data, x))['node_embedding']).all()


@pytest.mark.model
@pytest.mark.parity
def test_nested_route_scope_preserves_coefficients_counts_and_offset(dtype, device):
    _, model, _ = _pair(dtype, device, checkpoint=True)
    data = _data(dtype, device)
    model(_native(data, data['pos']))
    edge = model.blocks[0].edge_wise
    first = capture_mole_routing(edge)
    assert len(first) == 1
    context = model.global_mole_tensors
    original = (context.expert_mixing_coefficients, context.mole_sizes, context.ac_start_idx)
    with mole_routing_scope(first, start=4):
        assert context.ac_start_idx == 4 and context.mole_sizes == (6, 6)
        second = capture_mole_routing(edge)
        with pytest.raises(RuntimeError, match='nested failure'):
            with mole_routing_scope(second, start=8):
                assert context.ac_start_idx == 8
                raise RuntimeError('nested failure')
        assert context.ac_start_idx == 4
    assert context.expert_mixing_coefficients is original[0]
    assert context.mole_sizes is original[1] and context.ac_start_idx == original[2]
    cloned = copy.deepcopy(model)
    assert cloned.global_mole_tensors.expert_mixing_coefficients is None
    assert cloned.global_mole_tensors.mole_sizes is None
    cloned.load_state_dict(model.state_dict())
    assert set(cloned.state_dict()) == set(model.state_dict())


@pytest.mark.model
@pytest.mark.parity
def test_captured_partition_survives_new_runtime_counts(dtype, device):
    _, model, _ = _pair(dtype, device)
    data = _data(dtype, device)
    model(_native(data, data['pos']))
    edge, context = model.blocks[0].edge_wise, model.global_mole_tensors
    bindings = capture_mole_routing(edge)
    first = context.expert_mixing_coefficients
    latest = first + 0.2
    counts = torch.tensor([12, 0])
    context.expert_mixing_coefficients, context.mole_sizes = latest, counts
    with mole_routing_scope(bindings, start=4):
        assert context.expert_mixing_coefficients is first
        assert context.partition(4).segments == ((0, 0, 2), (1, 2, 4))
    assert context.expert_mixing_coefficients is latest
    assert context.mole_sizes is counts and context.ac_start_idx == 0


@pytest.mark.model
@pytest.mark.parity
def test_empty_expert_edge_domain_keeps_derivatives_finite(dtype, device):
    _, model, _ = _pair(dtype, device, checkpoint=True)
    data = _data(dtype, device)
    data['edge_index'] = data['edge_index'][:, :0]
    data['cell_offsets'] = data['cell_offsets'][:0]
    data['nedges'] = data['nedges'] * 0
    data['graph_partition'] = prepare_graph_partition(data['batch'], data['edge_index'], 2)
    x = data['pos'].detach().requires_grad_(True)
    output = model(_native(data, x))['node_embedding']
    assert output.shape == (6, 9, 4) and torch.isfinite(output).all()
    gradient = torch.autograd.grad(output.square().sum(), x, create_graph=True)[0]
    _compare(torch.zeros_like(x), gradient, 'empty-edge gradient', representation_axes=(-1,))
    direction = torch.randn_like(x)
    hessian = torch.autograd.grad((gradient * direction).sum(), x)[0]
    _compare(torch.zeros_like(x), hessian, 'empty-edge HVP', second=True,
             representation_axes=(-1,))
    assert model.global_mole_tensors.ac_start_idx == 0


@pytest.mark.model
@pytest.mark.parity
def test_actual_source_checkpoint_reuses_newer_forward_partition():
    # Keep the actual source defect visible; its non-checkpointed class is the
    # valid mathematical oracle used above. Do not reproduce this state leak.
    source, _, _ = _pair(torch.float64, 'cpu', checkpoint=True)
    first = _data(torch.float64, 'cpu')
    second = _second(first)
    x = torch.cat((first['pos'], second['pos'])).detach().requires_grad_(True)
    a = source(RefData(**dict(first, pos=x[:6])))['node_embedding']
    b = source(RefData(**dict(second, pos=x[6:])))['node_embedding']
    with pytest.raises(ValueError, match='non-empty list'):
        torch.autograd.grad(a.square().sum() + b.square().sum(), x)


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is unavailable')
def test_ordinary_uma_chunk_checkpoint_fullgraph(dtype):
    torch._dynamo.reset()
    _, model, _ = _pair(dtype, 'cuda', experts=0, checkpoint=True)
    data = _data(dtype, 'cuda')
    x = data['pos'].detach().requires_grad_(True)
    compiled = torch.compile(model, fullgraph=True, dynamic=False)
    compiled(_native(data, x))
    a = model(_native(data, x))['node_embedding']
    b = compiled(_native(data, x))['node_embedding']
    _compare(a, b, 'compiled ordinary UMA chunks', representation_axes=(-2,))
    probe = torch.randn_like(a)
    params = tuple(p for p in model.parameters() if p.requires_grad)
    ga = torch.autograd.grad((a * probe).sum(), (x, *params))
    gb = torch.autograd.grad((b * probe).sum(), (x, *params))
    for i, (left, right) in enumerate(zip(ga, gb)):
        _compare(left, right, f'compiled UMA chunk gradient {i}',
                 representation_axes=(-1,) if i == 0 else tuple(range(left.ndim)))
