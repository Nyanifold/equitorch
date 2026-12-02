"""邻接与轨道组装为离散计划，晶格偏移为可微极向量。"""
import pytest

import torch

from equitorch.processing import (
    edge_periodic_shifts,
    match_edge_rows,
    pair_matrix_indices,
    prepare_edge_domain,
    reverse_edge_rows,
)


@pytest.mark.contract
def test_block_graph_and_dense_matrix_indices_are_independent():
    pos = torch.zeros(2, 3, requires_grad=True)
    pair = torch.tensor([[1, 0], [0, 1]])
    data = dict(
        pos=pos,
        atomic_numbers=torch.tensor([1, 8]),
        edge_index=pair,
        pair_index=pair,
    )
    graph = prepare_edge_domain(data, 3.0, shifts_key=None, contiguous=True)
    graph = prepare_edge_domain(
        graph, edge_index_key="pair_index", shifts_key=None,
        reverse_key="pair_reverse", complete=True, require_complete=True,
        contiguous=True,
    )
    assert graph["pos"] is pos and graph["pair_index"] is pair
    assert torch.equal(graph["pair_reverse"], torch.tensor([1, 0]))
    assert "matrix_index" not in graph and "matrix_shape" not in graph

    slots = [
        (0, 1, 3, 4, 5) if z <= 2 else tuple(range(14))
        for z in graph["atomic_numbers"].tolist()
    ]
    plan = pair_matrix_indices(pair, graph["ptr"], block_width=14, node_slots=slots, layout="stack")
    index, shape = plan["gather_index"], plan["matrix_shape"]
    assert shape == (1, 19, 19)
    matrix = index.reshape(shape)[0]
    assert matrix[0, 5] == 2 * 14**2
    assert matrix[5, 0] == 3 * 14**2
    assert matrix[4, 4] == 5 * 14 + 5


@pytest.mark.contract
def test_periodic_edge_identity_includes_the_image():
    edge = torch.tensor([[0, 0, 1, 1], [1, 1, 0, 0]])
    shifts = torch.tensor([[1, 0, 0], [2, 0, 0], [-2, 0, 0], [-1, 0, 0]])
    assert torch.equal(reverse_edge_rows(edge, shifts), torch.tensor([3, 2, 1, 0]))
    route = match_edge_rows(
        edge,
        edge[:, :2],
        reference_shifts=shifts,
        query_shifts=shifts[:2],
        reverse=True,
    )
    assert torch.equal(route, torch.tensor([3, 2]))
    cell = torch.eye(3, requires_grad=True)
    offsets = edge_periodic_shifts(edge, shifts, cell)
    assert torch.equal(offsets, shifts.float())
    (grad,) = torch.autograd.grad(offsets[0, 2], cell)
    assert grad[0, 2] == 1 and grad.count_nonzero() == 1
