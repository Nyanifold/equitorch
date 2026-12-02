"""Prepared graph domains and compiled, differentiable full UMA MoLE routing.

Graph ids/counts and expert parameters are invariant. Features transform on m;
positions and their gradients/HVPs carry Cartesian vector actions. Charge/spin
conditions are invariant scalars. L2 comparisons retain coefficient/parameter
axes and worst samples. Eval local-Z rolls may differ between eager/compiler,
but spectral SO(2) operations cancel that gauge; RNG identity is not assumed.
"""

import io
import pytest
import torch

from equitorch.data import GraphPartition, prepare_graph_partition
from equitorch.tests.utils.uma_expert_backbone_helpers import _pair, _data
from equitorch.tests.utils.uma_chunk_routing_helpers import _native, _second
from equitorch.tests.utils.metrics import _compare, _record_metrics, _METRICS  # noqa: F401
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.model
@pytest.mark.parity
def test_graph_partition_empty_systems_and_export(device):
    batch = torch.tensor([0, 0, 2, 2], device=device)
    edges = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]], device=device)
    plan = prepare_graph_partition(batch, edges, 4)
    assert plan.node_sizes == (2, 0, 2, 0)
    assert plan.edge_sizes == (2, 0, 2, 0)
    plan.validate(batch, edges)
    moved = plan.to(device)
    assert moved.node_sizes == plan.node_sizes

    class Call(torch.nn.Module):
        def forward(self, values, batch, edges, partition):
            partition.validate(batch, edges)
            return values.square()

    x = torch.randn(4, 3, dtype=torch.float64, device=device)
    exported = torch.export.export(Call(), (x, batch, edges, plan))
    stream = io.BytesIO()
    torch.export.save(exported, stream)
    stream.seek(0)
    with torch.serialization.safe_globals([GraphPartition]):
        restored = torch.export.load(stream)
    _compare(x.square(), restored.module()(x, batch, edges, plan),
             'exported graph partition', representation_axes=())


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize('problem', ['node_order', 'edge_order', 'cross_graph', 'range'])
def test_graph_partition_rejects_invalid_domains(problem):
    batch = torch.tensor([0, 0, 1, 1])
    edge = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]])
    if problem == 'node_order':
        batch = torch.tensor([0, 1, 0, 1])
    elif problem == 'edge_order':
        edge = edge[:, [2, 0, 3, 1]]
    elif problem == 'cross_graph':
        edge[0, 0] = 2
    else:
        edge[0, 0] = 9
    with pytest.raises(ValueError):
        prepare_graph_partition(batch, edge, 2)


@pytest.mark.model
@pytest.mark.parity
def test_converter_prepares_only_explicit_contiguous_domain():
    from equitorch.convert.models.fairchem import convert_atomic_data

    source = _data(torch.float64, 'cpu')
    source.pop('graph_partition')
    result = convert_atomic_data(source, 5., prepare_partition=True)
    assert result['graph_partition'].node_sizes == (3, 3)
    assert result['graph_partition'].edge_sizes == (6, 6)
    # Ordinary graph conversion retains arbitrary node permutations. A MoLE
    # contiguous-domain declaration is requested explicitly, never inferred.
    order = torch.tensor([0, 3, 1, 4, 2, 5])
    inverse = order.argsort()
    source['pos'] = source['pos'][order]
    source['atomic_numbers'] = source['atomic_numbers'][order]
    source['batch'] = source['batch'][order]
    source['edge_index'] = inverse[source['edge_index']]
    assert 'graph_partition' not in convert_atomic_data(source, 5.)
    with pytest.raises(ValueError, match='contiguous'):
        convert_atomic_data(source, 5., prepare_partition=True)


@pytest.mark.model
@pytest.mark.parity
def test_graph_partition_runtime_rejects_stale_ownership():
    batch = torch.tensor([0, 0, 1, 1])
    edges = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]])
    plan = prepare_graph_partition(batch, edges, 2)
    with pytest.raises(RuntimeError, match='Node graph partition changed'):
        plan.validate(1-batch, edges)
    changed = edges.clone()
    changed[0, 0] = 2
    with pytest.raises(RuntimeError, match='Source graph partition changed'):
        plan.validate(batch, changed)


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is unavailable')
@pytest.mark.parametrize('config', [
    {},
    dict(checkpoint=True, composition=True),
    dict(checkpoint=True, projections='all', shared=True, node_partition='edges'),
])
def test_full_mole_fullgraph_eval_and_live_conditions(config, dtype):
    torch._dynamo.reset()
    torch.manual_seed(391)
    _, model, _ = _pair(dtype, 'cuda', **config)
    data = _data(dtype, 'cuda')
    x = data['pos'].detach().requires_grad_(True)
    charge = data['charge'].detach().requires_grad_(True)
    compiled = torch.compile(model, fullgraph=True, dynamic=False)
    current = dict(data, charge=charge)
    compiled(_native(current, x))
    params = tuple(p for p in model.parameters() if p.requires_grad)
    for offset in (0., 0.7):
        condition = charge + offset
        current = dict(data, charge=condition)
        a = model(_native(current, x))['node_embedding']
        b = compiled(_native(current, x))['node_embedding']
        _compare(a, b, 'compiled full MoLE features', representation_axes=(-2,))
        probe = torch.randn_like(a)
        ga = torch.autograd.grad((a * probe).sum(), (x, charge, *params))
        gb = torch.autograd.grad((b * probe).sum(), (x, charge, *params))
        for i, (left, right) in enumerate(zip(ga, gb)):
            _compare(left, right, f'compiled full MoLE gradient {i}',
                     representation_axes=(-1,) if i == 0 else tuple(range(left.ndim)))
    assert model.global_mole_tensors.ac_start_idx == 0


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is unavailable')
def test_full_mole_training_fullgraph_independent_derivatives():
    torch._dynamo.reset()
    torch.manual_seed(392)
    _, model, _ = _pair(torch.float64, 'cuda', composition=True, dropout=0.3,
                         checkpoint=True)
    model.train()
    data = _data(torch.float64, 'cuda')
    x = data['pos'].detach().requires_grad_(True)
    compiled = torch.compile(model, fullgraph=True, dynamic=False)
    compiled(_native(data, x))
    probe = torch.randn(6, 9, 4, device='cuda', dtype=torch.float64)
    params = tuple(p for p in model.parameters() if p.requires_grad)
    saved = tuple(p.detach().clone() for p in params)

    def loss(pos):
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(mask_seed)
            y = compiled(_native(data, pos))['node_embedding']
        return ((y * probe).sum() / 20).sin() + 0.01 * y.square().sum()

    for mask_seed in (393, 394, 395):
        baseline = loss(x)
        _compare(baseline, loss(x), 'compiled MoLE RNG replay', representation_axes=())
        gradients = torch.autograd.grad(baseline, (x, *params))
        assert gradients[0].norm() > 1e-5
        h = 1e-3
        for _ in range(3):
            direction = torch.randn_like(x)
            direction = direction / direction.norm()
            high = (loss(x+h*direction) - loss(x-h*direction)) / (2*h)
            low = (loss(x+h/2*direction) - loss(x-h/2*direction)) / h
            _compare((gradients[0]*direction).sum(), (4*low-high)/3,
                     'compiled MoLE input Richardson', second=True, representation_axes=())
            directions = tuple(torch.randn_like(p) for p in params)
            norm = sum(d.square().sum() for d in directions).sqrt()
            directions = tuple(d / norm for d in directions)

            def shifted(amount):
                with torch.no_grad():
                    for p, v, d in zip(params, saved, directions):
                        p.copy_(v + amount*d)
                return loss(x)

            try:
                high = (shifted(h) - shifted(-h)) / (2*h)
                low = (shifted(h/2) - shifted(-h/2)) / h
            finally:
                with torch.no_grad():
                    for p, value in zip(params, saved):
                        p.copy_(value)
            expected = sum((g*d).sum() for g,d in zip(gradients[1:], directions))
            _compare(expected, (4*low-high)/3, 'compiled MoLE parameter Richardson',
                     second=True, representation_axes=())


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is unavailable')
def test_compiled_mole_multiple_forward_keeps_both_partitions():
    torch._dynamo.reset()
    torch.manual_seed(396)
    _, model, _ = _pair(torch.float64, 'cuda', checkpoint=True)
    first = _data(torch.float64, 'cuda')
    second = _second(first)
    x = torch.cat((first['pos'], second['pos'])).detach().requires_grad_(True)
    params = tuple(p for p in model.parameters() if p.requires_grad)
    compiled = torch.compile(model, fullgraph=True, dynamic=False)
    compiled(_native(first, x[:6]))
    compiled(_native(second, x[6:]))
    a = (model(_native(first, x[:6]))['node_embedding'],
         model(_native(second, x[6:]))['node_embedding'])
    b = (compiled(_native(first, x[:6]))['node_embedding'],
         compiled(_native(second, x[6:]))['node_embedding'])
    probes = tuple(torch.randn_like(v) for v in a)
    ga = torch.autograd.grad(sum((v*p).sum() for v,p in zip(a,probes)), (x,*params))
    gb = torch.autograd.grad(sum((v*p).sum() for v,p in zip(b,probes)), (x,*params))
    for i, (left,right) in enumerate(zip(ga,gb)):
        _compare(left,right,f'compiled multiple-forward MoLE gradient {i}',
                 representation_axes=(-1,) if i == 0 else tuple(range(left.ndim)))
    assert model.global_mole_tensors.ac_start_idx == 0
