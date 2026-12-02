"""Shared readout reductions retain source physics and higher derivatives.

Edge displacements and forces are polar Cartesian vectors. Energy, element ids
and graph ids are invariant; stress transforms as R stress R^T. Input gradients
and Hessian-vector products of an invariant output norm transform like edges.
Empty graph groups have zero sums. L2 comparisons retain every vector component.
"""

import importlib
import pytest
import torch

from equitorch.nn.models.ggnn.atomic_reduce import AtomicReduce
from equitorch.nn.models.ggnn.force_output import ForceStressOutputFromEdge
from equitorch.core import ScatterSum
from equitorch.convert.base.verification import compare_tensor
from equitorch.tests.utils import symmetry

dtype = symmetry.dtype
device = symmetry.device


def _compare(a, b, name):
    return compare_tensor(
        a,
        b,
        representation_axes=(-1,),
        atol=1e-10 if a.dtype == torch.float64 else 1e-5,
        rtol=1e-8 if a.dtype == torch.float64 else 1e-4,
        name=name,
    )


@pytest.mark.parity
@pytest.mark.parametrize("empty", [False, True])
def test_ggnn_edge_force_stress_original_and_higher_derivatives(empty, dtype, device):
    from equitorch.tests.utils.ggnn import import_reference_equflash

    import_reference_equflash()
    original = importlib.import_module(
        "GGNN.model.EquFlash.nn.force_output"
    ).ForceStressOutputFromEdge()
    target = ForceStressOutputFromEdge()
    assert isinstance(target.node_sum, ScatterSum) and isinstance(
        target.graph_sum, ScatterSum
    )
    edge_index = torch.tensor(
        [[0, 1, 2, 0, 3, 4, 5, 6], [1, 2, 0, 2, 4, 5, 6, 3]], device=device
    )
    if empty:
        edge_index = edge_index[:, :0]
    node_batch = torch.tensor([0, 0, 0, 2, 2, 2, 2], device=device)
    edge_graph = node_batch[edge_index[0]]
    vector = torch.randn(edge_index.shape[1], 3, dtype=dtype, device=device) * 0.3
    tangent = torch.randn_like(vector)
    cell = torch.diag(torch.tensor([2.0, 3.0, 4.0], dtype=dtype, device=device)).expand(
        3, 3, 3
    )

    def call(model, value):
        radius2 = value.square().sum(-1)
        energy = torch.zeros(3, dtype=dtype, device=device).index_add(
            0, edge_graph, radius2.square()
        )
        return model(
            dict(
                edge_vec=value,
                total_energy=energy,
                edge_index=edge_index,
                batch=node_batch,
                natoms=torch.tensor([3, 0, 4], device=device),
                cell=cell,
            )
        )

    def derivatives(model, value, direction):
        value = value.detach().requires_grad_(True)
        force, stress = call(model, value)
        gradient = torch.autograd.grad(
            force.square().sum() + stress.square().sum(), value, create_graph=True
        )[0]
        hvp = torch.autograd.grad((gradient * direction).sum(), value)[0]
        return force, stress, gradient, hvp

    reference = derivatives(original, vector, tangent)
    actual = derivatives(target, vector, tangent)
    # Empty edge derivatives are well defined zero tensors, but are not required
    # model outputs accepted by VerificationReport's nonempty-output schema.
    for name, a, b in zip(("forces", "stress", "gradient", "hvp"), reference, actual):
        if a.numel():
            _compare(a, b, name)
        else:
            assert a.shape == b.shape and not b.numel()
    torch.testing.assert_close(actual[1][1], torch.zeros_like(actual[1][1]))
    if empty:
        return
    R = -symmetry.rotation_matrix(dtype, device)
    moved = derivatives(target, vector @ R.T, tangent @ R.T)
    _compare(moved[0], actual[0] @ R.T, "force O(3)")
    _compare(
        moved[1], (R @ actual[1].reshape(-1, 3, 3) @ R.T).flatten(-2), "stress O(3)"
    )
    _compare(moved[2], actual[2] @ R.T, "edge gradient O(3)")
    _compare(moved[3], actual[3] @ R.T, "edge HVP O(3)")


@pytest.mark.parity
@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("declare_counts", [False, True])
def test_atomic_reduce_graph_sums_and_empty_groups(
    empty, declare_counts, dtype, device
):
    target = AtomicReduce("4x0e+3x1o", 0.2, 0.7, {1: 0}, False).to(
        device=device, dtype=dtype
    )
    assert isinstance(target.graph_sum, ScatterSum)
    count = 0 if empty else 5
    features = torch.randn(count, 13, dtype=dtype, device=device, requires_grad=True)
    graph_ids = torch.tensor(
        [] if empty else [0, 0, 2, 2, 2], dtype=torch.long, device=device
    )
    data = dict(
        x=features,
        atom_types=torch.zeros(count, dtype=torch.long, device=device),
        batch=graph_ids,
    )
    if declare_counts:
        data["natoms"] = torch.tensor([0, 0, 0] if empty else [2, 0, 3], device=device)
    result = target(data)
    num_graphs = 3 if declare_counts or not empty else 0
    expected = (
        torch.stack(
            [result["atomic_energy"][graph_ids == i].sum() for i in range(num_graphs)]
        )
        if num_graphs
        else features.new_empty(0)
    )
    torch.testing.assert_close(result["total_energy"], expected)
    if count:
        gradient = torch.autograd.grad(result["total_energy"].sum(), features)[0]
        assert torch.isfinite(gradient).all()
