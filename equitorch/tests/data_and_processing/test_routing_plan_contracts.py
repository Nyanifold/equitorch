"""Count ownership and immutable expert row plans.

Graph ids/counts/partitions and dense features/router logits are invariant
scalars. Features have independent sample/channel axes. Input gradients/HVPs
and parameter coordinates are scalar duals; all parameter errors retain full
Frobenius norms. Native plans contain no differentiable geometry. Source
comparisons call actual UMA MOLE and its original coefficient normalization.
"""

import copy
import pickle
from dataclasses import FrozenInstanceError

import pytest
import torch

from equitorch.data import GraphPartition, prepare_node_partition
from equitorch.nn import SegmentPartition, ExpertCoefficientNorm
from equitorch.convert.modules.experts import from_reference
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.tests.utils.expert_unification_helpers import _source
from equitorch.tests.utils.metrics import _compare, _record_metrics, _METRICS  # noqa: F401
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.contract
@pytest.mark.parametrize(
    "systems,rows,segments",
    [
        (True, 4, ((0, 0, 4),)),
        (2.0, 4, ((0, 0, 2), (1, 2, 4))),
        (2, 4.0, ((0, 0, 2), (1, 2, 4))),
        (2, True, ((0, 0, 1),)),
        (2, 4, [[0, 0, 2], [1, 2, 4]]),
        (2, 4, ([0, 0, 2], [1, 2, 4])),
        (2, 4, ((False, 0, 2), (1, 2, 4))),
        (2, 4, ((0, 0.0, 2), (1, 2, 4))),
        (2, 4, ((0, 0, 2.0), (1, 2, 4))),
        (2, 4, ((0, 0, 2, 3), (1, 2, 4))),
        (2, 4, ((0, 0, 3), (1, 2, 4))),
        (2, 4, ((1, 0, 2), (0, 2, 4))),
    ],
)
def test_segment_plan_rejects_mutable_noninteger_or_incomplete_metadata(
    systems, rows, segments
):
    with pytest.raises(ValueError):
        SegmentPartition(systems, rows, segments)


@pytest.mark.contract
@pytest.mark.parametrize("field", ["node_sizes", "edge_sizes"])
def test_graph_counts_require_immutable_tuple(field):
    batch = torch.tensor([0, 0, 1, 1])
    values = dict(
        node_sizes=(2, 2), edge_sizes=(2, 2), node_graph=batch, edge_graph=batch
    )
    values[field] = [2, 2]
    with pytest.raises(ValueError):
        GraphPartition(**values)


@pytest.mark.contract
@pytest.mark.parametrize(
    "domain", ["nodes", "edges", "empty_graph_nodes", "aliased_nodes"]
)
def test_equal_total_counts_cannot_override_actual_graph_ownership(domain):
    batch = torch.tensor([0, 0, 1, 1])
    edge = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]])
    node_sizes, edge_sizes = (2, 2), (2, 2)
    if domain == "nodes":
        node_sizes = (3, 1)
    elif domain == "edges":
        edge_sizes = (1, 3)
    elif domain == "empty_graph_nodes":
        batch = torch.tensor([0, 0, 2, 2])
        node_sizes, edge_sizes = (1, 1, 2, 0), (2, 0, 2, 0)
    plan = GraphPartition(node_sizes, edge_sizes, batch, batch.clone())
    if domain == "aliased_nodes":
        batch[1] = 1  # The cached tensor aliases this input; counts remain fixed.
    with pytest.raises(RuntimeError, match="counts differ from graph ownership"):
        plan.validate(batch, edge)


@pytest.mark.contract
def test_valid_segment_plan_has_stable_identity_and_roundtrip():
    plan = SegmentPartition.from_sizes((2, 0, 3, 0), start=1, rows=3)
    assert plan.segments == ((0, 0, 1), (1, 1, 1), (2, 1, 3))
    for clone in (copy.deepcopy(plan), pickle.loads(pickle.dumps(plan))):
        assert clone == plan and hash(clone) == hash(plan)
    with pytest.raises(FrozenInstanceError):
        plan.num_rows = 4
    with pytest.raises(TypeError):
        plan.segments[0][2] = 2


@pytest.mark.contract
@pytest.mark.parametrize("domain", ["nodes", "edges"])
def test_backbone_rejects_bad_counts_before_publishing_expert_context(domain):
    from equitorch.tests.utils.uma_expert_backbone_helpers import _pair as models, _data
    from equitorch.tests.utils.uma_chunk_routing_helpers import _native

    _, model, _ = models(torch.float64, "cpu")
    data = _data(torch.float64, "cpu")
    plan = data["graph_partition"]
    data["graph_partition"] = GraphPartition(
        (2, 4) if domain == "nodes" else plan.node_sizes,
        (5, 7) if domain == "edges" else plan.edge_sizes,
        plan.node_graph,
        plan.edge_graph,
    )
    context = model.global_mole_tensors
    previous = context.expert_mixing_coefficients, context.mole_sizes
    with pytest.raises(RuntimeError, match="counts differ from graph ownership"):
        model(_native(data, data["pos"]))
    assert context.expert_mixing_coefficients is previous[0]
    assert context.mole_sizes is previous[1]


@pytest.mark.contract
def test_dataset_head_rejects_bad_counts_before_publishing_expert_context():
    from equitorch.tests.utils.dataset_expert_head_helpers import _heads, _inputs

    _, model, _ = _heads(torch.float64, "cpu")
    data = _inputs(torch.float64, "cpu")
    plan = data["graph_partition"]
    data["graph_partition"] = GraphPartition(
        (2, 4),
        plan.edge_sizes,
        plan.node_graph,
        plan.edge_graph,
    )
    emb = dict(
        node_embedding=torch.randn(6, 9, 4, dtype=torch.float64), batch=data["batch"]
    )
    context = model.global_mole_tensors
    previous = context.expert_mixing_coefficients, context.mole_sizes
    with pytest.raises(RuntimeError, match="counts differ from graph ownership"):
        model(data, emb)
    assert context.expert_mixing_coefficients is previous[0]
    assert context.mole_sizes is previous[1]


def _pair(mode, chunk, dtype, device):
    original = _source()
    sizes = (2, 0, 3, 0)
    batch = torch.tensor([0, 0, 2, 2, 2], device=device)
    graph = prepare_node_partition(batch, 4)
    rows, start = (3, 1) if chunk else (5, 0)
    segment = SegmentPartition.from_sizes(graph.node_sizes, start=start, rows=rows)
    context = original.MOLEGlobals(None, torch.tensor(sizes), start)
    source = original.MOLE(3, 4, 5, context, True).to(dtype=dtype, device=device)
    source.bias.requires_grad_(False)
    target, report = from_reference(source)
    source_norm = original.norm_str_to_fn(mode)
    native_norm = ExpertCoefficientNorm(
        "softmax_floor" if mode == "softmax" else "absolute_l1"
    )

    def reference(module, value, logits):
        context.expert_mixing_coefficients = source_norm(logits)
        return module(value)

    def native(module, value, logits):
        graph.validate_nodes(batch)
        return module(value, native_norm(logits), segment)

    return source, target, report, rows, reference, native


def _loss(output):
    norm2 = output.square().sum((-2, -1))
    return (output.new_tensor(0.1) * norm2).sin().sum() + output.new_tensor(
        0.2
    ) * norm2.sum()


@pytest.mark.contract
@pytest.mark.parametrize("mode", ["softmax", "pnorm"])
@pytest.mark.parametrize("chunk", [False, True])
def test_actual_empty_system_routing_joint_inputs_and_source_parameters(
    mode, chunk, dtype, device
):
    source, target, report, rows, reference, native = _pair(mode, chunk, dtype, device)
    x = torch.randn(rows, 2, 4, dtype=dtype, device=device, requires_grad=True)
    logits = torch.randn(4, 3, dtype=dtype, device=device, requires_grad=True)
    a, b = reference(source, x, logits), native(target, x, logits)
    _compare(a, b, "count-validated expert forward", representation_axes=())
    ga, gb = [
        torch.autograd.grad(_loss(value), (x, logits), create_graph=True)
        for value in (a, b)
    ]
    for index, (left, right) in enumerate(zip(ga, gb)):
        _compare(left, right, "count-validated joint gradient", representation_axes=())
        if index == 1:
            assert left[[1, 3]].norm() == right[[1, 3]].norm() == 0
    for _ in range(3):
        direction = (torch.randn_like(x), torch.randn_like(logits))
        ha, hb = [
            torch.autograd.grad(
                sum((g * d).sum() for g, d in zip(gradient, direction)),
                (x, logits),
                retain_graph=True,
            )
            for gradient in (ga, gb)
        ]
        for left, right in zip(ha, hb):
            _compare(
                left,
                right,
                "count-validated joint HVP",
                second=True,
                representation_axes=(),
            )
    metrics = parameter_gradient_check(
        report,
        source,
        target,
        variable=logits,
        parameter_hvp_projections=3,
        reference_objective=lambda m, v: _loss(reference(m, x, v)),
        target_objective=lambda m, v: _loss(native(m, x, v)),
    )()
    _METRICS.extend(
        dict(
            name=name,
            dtype=str(dtype),
            worst_l2=m.worst_l2,
            reference_norm=m.reference_norm,
        )
        for name, m in metrics.items()
    )


@pytest.mark.contract
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.parametrize("mode", ["softmax", "pnorm"])
def test_count_validated_routing_cuda_fullgraph_joint_hvps(mode, dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    source, target, _, rows, reference, native = _pair(mode, True, dtype, "cuda")
    x = torch.randn(rows, 2, 4, dtype=dtype, device="cuda", requires_grad=True)
    logits = torch.randn(4, 3, dtype=dtype, device="cuda", requires_grad=True)
    compiled = torch.compile(
        lambda value, router: native(target, value, router), fullgraph=True
    )
    a, b = reference(source, x, logits), compiled(x, logits)
    _compare(a, b, "compiled count-validated routing forward", representation_axes=())
    ga, gb = [torch.autograd.grad(_loss(value), (x, logits)) for value in (a, b)]
    for left, right in zip(ga, gb):
        _compare(
            left,
            right,
            "compiled count-validated routing gradient",
            representation_axes=(),
        )

    def materialized(value, router, value_direction, router_direction):
        return torch.func.jvp(
            torch.func.grad(lambda v, r: _loss(native(target, v, r)), argnums=(0, 1)),
            (value, router),
            (value_direction, router_direction),
        )[1]

    compiled_hvp = torch.compile(materialized, fullgraph=True)
    gradients = torch.autograd.grad(
        _loss(reference(source, x, logits)), (x, logits), create_graph=True
    )
    for _ in range(3):
        directions = (torch.randn_like(x), torch.randn_like(logits))
        expected = torch.autograd.grad(
            sum((g * d).sum() for g, d in zip(gradients, directions)),
            (x, logits),
            retain_graph=True,
        )
        actual = compiled_hvp(x, logits, *directions)
        for left, right in zip(expected, actual):
            _compare(
                left,
                right,
                "compiled count-validated joint HVP",
                second=True,
                representation_axes=(),
            )
