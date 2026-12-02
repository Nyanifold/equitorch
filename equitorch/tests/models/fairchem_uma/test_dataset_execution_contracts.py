"""Actual dataset expert readouts with prepared node partitions and full EFS.

Graph conditions/labels and expert coordinates are invariant. Embeddings carry
SO(3) on their coefficient axis; forces and position/cell-row gradients are
Cartesian vectors, stress has two Cartesian axes. Scalar-loss input HVPs carry
the dual input axes. Comparisons retain representation L2 or parameter Frobenius.
Partition metadata is prepared outside model execution and has no AD semantics.
"""

import copy

import pytest
import torch

from equitorch.data import prepare_graph_partition, prepare_node_partition
from equitorch.convert.models.fairchem import convert_dataset_model
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.nn.models.fairchem import DatasetExpertModel
from equitorch.tests.utils.dataset_expert_head_helpers import (
    _heads,
    _inputs,
    _compare_outputs,
    HeadData,
)
from equitorch.tests.utils.dataset_expert_model_helpers import (
    OriginalModel,
    _native_data,
    _source_basis,
)
from equitorch.tests.utils.metrics import _compare, _METRICS, _record_metrics  # noqa: F401
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


def _models(dtype, device, *, shared=False, experts=0):
    sh, nh, _, sb, nb = _heads(
        dtype,
        device,
        forces=True,
        stress=True,
        shared=shared,
        experts=experts,
        reduce="mean",
        with_backbones=True,
    )
    source, native = OriginalModel(sb, sh), DatasetExpertModel(nb, nh)
    return source, native, convert_dataset_model(source, native)


def _physical_data(dtype, device):
    data = _inputs(dtype, device)
    data["cell"] = data["cell"].clone() * 0.25
    data["cell"][1, 0] *= -1
    data["cell_offsets"][0, 0], data["cell_offsets"][2, 0] = 1, -1
    data["cell_offsets"][6, 1], data["cell_offsets"][8, 1] = 1, -1
    return data


def _loss(output):
    return sum(
        (0.01 if key.endswith("energy") else 1e4) * value.square().sum()
        for key, value in output.items()
        if not key.endswith("embeddings")
    )


def _metrics(values, dtype, prefix):
    _METRICS.extend(
        dict(
            name=prefix + name,
            dtype=str(dtype),
            worst_l2=value.worst_l2,
            reference_norm=value.reference_norm,
        )
        for name, value in values.items()
    )


@pytest.mark.model
@pytest.mark.parity
def test_actual_standalone_expert_head_node_only_plan_empty_group(dtype, device):
    source, native, report = _heads(dtype, device)
    data = _inputs(dtype, device)
    batch = torch.tensor([0, 0, 2, 2, 2], device=device)
    data.update(
        pos=data["pos"][:5],
        atomic_numbers=data["atomic_numbers"][:5],
        cell=data["cell"][:1].repeat(4, 1, 1),
        charge=data["pos"].new_zeros(4),
        spin=data["pos"].new_zeros(4),
        edge_index=batch.new_empty(2, 0),
        cell_offsets=batch.new_empty(0, 3),
        nedges=batch.new_zeros(4),
        batch=batch,
        batch_full=batch,
        natoms=torch.tensor([2, 0, 3, 0], device=device),
        dataset=["a_subset", "b", "a_subset", "a"],
        graph_partition=prepare_node_partition(batch, 4),
    )
    plan = data["graph_partition"]
    assert plan.node_sizes == (2, 0, 3, 0) and plan.edge_sizes == (0, 0, 0, 0)
    with pytest.raises(ValueError, match="dtype"):
        plan.validate_nodes(batch.to(device=device, dtype=torch.float32))
    assert plan.edge_graph.shape == (0,)
    x = torch.randn(5, 9, 4, dtype=dtype, device=device, requires_grad=True)

    def call(model, value):
        return model(HeadData(**dict(data)), dict(node_embedding=value, batch=batch))

    a, b = call(source, x), call(native, x)
    _compare_outputs(a, b, dtype)
    assert native.global_mole_tensors.mole_sizes == (2, 0, 3, 0)
    assert torch.count_nonzero(b["b_energy"]) == 0
    assert torch.count_nonzero(b["a_energy"]) == 0

    def loss(output):
        return sum(
            value.square().sum()
            for key, value in output.items()
            if key.endswith("energy")
        )

    ga, gb = [torch.autograd.grad(loss(out), x, create_graph=True)[0] for out in (a, b)]
    _compare(ga, gb, "prepared head input gradient", representation_axes=(1,))
    for _ in range(3):
        direction = torch.randn_like(x)
        ha, hb = [
            torch.autograd.grad((g * direction).sum(), x, retain_graph=True)[0]
            for g in (ga, gb)
        ]
        _compare(
            ha, hb, "prepared head input HVP", second=True, representation_axes=(1,)
        )
    _metrics(
        parameter_gradient_check(
            report,
            source,
            native,
            variable=x,
            parameter_hvp_projections=3,
            reference_objective=lambda m, v: loss(call(m, v)),
            target_objective=lambda m, v: loss(call(m, v)),
        )(),
        dtype,
        "node-only head ",
    )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("problem", ["missing", "shape", "ownership", "graph_count"])
def test_expert_head_rejects_missing_or_stale_node_plan(problem):
    _, head, _ = _heads(torch.float64, "cpu")
    data = _inputs(torch.float64, "cpu")
    embedding = dict(
        node_embedding=torch.randn(6, 9, 4, dtype=torch.float64), batch=data["batch"]
    )
    if problem == "missing":
        del data["graph_partition"]
        match, error = "prepared graph_partition", ValueError
    elif problem == "shape":
        data["graph_partition"] = prepare_node_partition(data["batch"][:-1], 2)
        match, error = "shape/device", ValueError
    elif problem == "ownership":
        data["graph_partition"] = prepare_node_partition(
            torch.tensor([0, 0, 1, 1, 1, 1]), 2
        )
        match, error = "Node graph partition changed", RuntimeError
    else:
        data["graph_partition"] = prepare_node_partition(data["batch"], 3)
        match, error = "partition and embedding rows", ValueError
    with pytest.raises(error, match=match):
        head(data, embedding)


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.parametrize("shared,experts", [(False, 0), (False, 3), (True, 3)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_actual_dataset_efs_cuda_fullgraph(shared, experts, dtype):
    source, native, report = _models(dtype, "cuda", shared=shared, experts=experts)
    source.train()
    native.train()
    data = _physical_data(dtype, "cuda")
    data["pos"].requires_grad_(True)
    data["cell"].requires_grad_(True)
    graph = _native_data(data)
    restored = copy.deepcopy(native)
    restored.load_state_dict(native.state_dict(), strict=True)
    assert report.complete
    original = source(HeadData(**dict(data)))
    expected = restored(dict(graph))
    compiled = torch.compile(restored, fullgraph=True)
    actual = compiled(dict(graph))
    _compare_outputs(original, _source_basis(actual, dtype, "cuda"), dtype)
    _compare_outputs(expected, actual, dtype)
    if not shared:
        assert (
            restored.head.global_mole_tensors.mole_sizes
            == graph["graph_partition"].node_sizes
        )
    variables = [
        data["pos"],
        data["cell"],
        *(p for p in restored.parameters() if p.requires_grad),
    ]
    gradients = [
        torch.autograd.grad(_loss(out), variables, allow_unused=True)
        for out in (expected, actual)
    ]
    assert all(torch.linalg.vector_norm(value) > 1e-3 for value in gradients[0][:2])
    for index, (a, b) in enumerate(zip(*gradients)):
        if a is None or b is None:
            assert a is None and b is None
        else:
            _compare(
                a,
                b,
                "compiled dataset EFS gradient",
                second=True,
                representation_axes=(-1,) if index < 2 else tuple(range(a.ndim)),
            )


def _second(data):
    other = {
        key: value.clone() if isinstance(value, torch.Tensor) else value
        for key, value in data.items()
    }
    batch = torch.tensor([0, 0, 1, 1, 1, 1], device=data["pos"].device)
    edges = [(1, 0), (0, 1)] + [
        (i, j) for j in range(2, 6) for i in range(2, 6) if i != j
    ]
    other.update(
        batch=batch,
        batch_full=batch,
        natoms=batch.new_tensor([2, 4]),
        edge_index=torch.tensor(edges, device=batch.device).T.contiguous(),
        nedges=batch.new_tensor([2, 12]),
        dataset=["b", "a"],
        cell_offsets=data["cell_offsets"].new_zeros(14, 3),
    )
    return other


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_compiled_dataset_changed_node_counts_and_labels_multiple_forward():
    dtype, device = torch.float64, "cuda"
    source, native, _ = _models(dtype, device)
    source.train()
    native.train()
    first = _physical_data(dtype, device)
    second = _second(first)
    positions = torch.cat((first["pos"], second["pos"])).detach().requires_grad_(True)
    samples = [dict(first, pos=positions[:6]), dict(second, pos=positions[6:])]
    graphs = [_native_data(sample) for sample in samples]
    for graph in graphs:
        graph["cell"].requires_grad_(True)
    compiled = torch.compile(native, fullgraph=True)
    expected = [native(dict(graph)) for graph in graphs]
    actual = [compiled(dict(graph)) for graph in graphs]
    reference = [source(HeadData(**dict(sample))) for sample in samples]
    for a, b, c in zip(reference, expected, actual):
        _compare_outputs(a, _source_basis(c, dtype, device), dtype)
        _compare_outputs(b, c, dtype)
    variables = [positions, *(p for p in native.parameters() if p.requires_grad)]
    gradients = [
        torch.autograd.grad(
            sum(_loss(out) for out in outputs), variables, allow_unused=True
        )
        for outputs in (expected, actual)
    ]
    for index, (a, b) in enumerate(zip(*gradients)):
        if a is None or b is None:
            assert a is None and b is None
        else:
            _compare(
                a,
                b,
                "compiled multi-forward dataset gradient",
                second=True,
                representation_axes=(-1,) if index == 0 else tuple(range(a.ndim)),
            )


@pytest.mark.model
@pytest.mark.parity
def test_node_only_plan_move_and_full_edge_domain_are_explicit(device):
    batch = torch.tensor([0, 0, 2, 2, 2], dtype=torch.long)
    plan = prepare_node_partition(batch, 4).to(device)
    plan.validate_nodes(batch.to(device))
    assert plan.node_sizes == (2, 0, 3, 0) and plan.edge_sizes == (0, 0, 0, 0)
    edges = torch.tensor([[0, 2], [1, 4]], device=device)
    with pytest.raises(ValueError, match="shape/device"):
        plan.validate(batch.to(device), edges)
    full = prepare_graph_partition(batch.to(device), edges, 4)
    full.validate(batch.to(device), edges)
    with pytest.raises(ValueError, match="dtype"):
        full.validate(batch.to(device), edges.float())
    assert full.edge_sizes == (1, 0, 1, 0)
