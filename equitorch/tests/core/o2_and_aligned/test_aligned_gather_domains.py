"""Aligned graph gathers use one explicit nonnegative node domain.

Nodes carry global SO(3) coefficients, local outputs retained SO(2) coefficients.
Channels are invariant, matrix gradients carry both representation axes, and
edge permutations transport rows. Labels have no continuous derivatives.
Independent eager indexing is the AD definition. Actual framework/kernel
equivalence is exercised separately by the UMA/Triton source suites.
"""

import pytest
import torch

from equitorch import ChanneledIrreps, Irreps, SO3ToSO2Aligned
from equitorch.nn._aligned_execution import gather_aligned_pair, inverse_aligned_edges
from equitorch.tests.utils.harness import _joint
from equitorch.tests.utils.metrics import _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


def _inputs(dtype, device, M=2):
    plan = SO3ToSO2Aligned(ChanneledIrreps(Irreps("1x0+1x1+1x2"), 4), M).to(device)
    nodes = torch.randn(4, 9, 2, dtype=dtype, device=device) * 0.1
    edges = torch.tensor([[0, 1, 0, 2, 3, 0], [1, 2, 1, 0, 0, 1]], device=device)
    matrix = torch.randn(6, plan.dim_red_irrep, 9, dtype=dtype, device=device) * 0.1
    return plan, nodes, edges, matrix


@pytest.mark.contract
@pytest.mark.parametrize("M", [1, 2])
def test_joint_compiled_gather_matrix_three_hvps_and_empty(M, dtype, device):
    plan, nodes, edges, matrix = _inputs(dtype, device, M)

    def expected(x, w):
        return plan(torch.cat((x[edges[0]], x[edges[1]]), dim=-1), w)

    def actual(x, w):
        return gather_aligned_pair(plan, x, edges, w, execution="torch")

    _joint(
        actual,
        expected,
        (nodes, matrix),
        (-2,),
        ((-2,), (-2, -1)),
        "aligned graph gather",
    )
    assert gather_aligned_pair(
        plan, nodes[:0], edges[:, :0], matrix[:0], execution="torch"
    ).shape == (0, plan.dim_red, 4)
    permutation = torch.tensor([4, 1, 5, 0, 2, 3], device=device)
    assert torch.equal(
        gather_aligned_pair(
            plan, nodes, edges[:, permutation], matrix[permutation], execution="torch"
        ),
        actual(nodes, matrix)[permutation],
    )


@pytest.mark.contract
@pytest.mark.parametrize(
    "problem", ["negative", "large", "float", "bool", "rows", "mode"]
)
def test_torch_aligned_gather_rejects_invalid_discrete_domain(problem):
    plan, nodes, edges, matrix = _inputs(torch.float32, "cpu")
    mode = "torch"
    if problem == "negative":
        edges[0, 0] = -1
    elif problem == "large":
        edges[1, 0] = nodes.shape[0]
    elif problem == "float":
        edges = edges.float()
    elif problem == "bool":
        edges = edges.bool()
    elif problem == "rows":
        edges = edges[:1]
    else:
        mode = "unknown"
    with pytest.raises((ValueError, RuntimeError)):
        gather_aligned_pair(plan, nodes, edges, matrix, execution=mode)


@pytest.mark.contract
def test_unknown_inverse_execution_is_rejected_before_backend_dispatch():
    with pytest.raises(ValueError, match="aligned_execution"):
        inverse_aligned_edges(None, None, None, execution="unknown")


@pytest.mark.contract
@pytest.mark.parametrize("storage", [torch.float16, torch.bfloat16])
def test_low_precision_gather_keeps_input_accumulation_graph(storage):
    torch.manual_seed(839)
    plan, nodes, edges, matrix = _inputs(storage, "cpu")
    nodes.requires_grad_()
    matrix.requires_grad_()
    expected = plan(torch.cat((nodes[edges[0]], nodes[edges[1]]), dim=-1), matrix)
    actual = gather_aligned_pair(plan, nodes, edges, matrix, execution="torch")
    assert torch.equal(expected, actual)
    probe = torch.randn_like(expected)
    grads = [
        torch.autograd.grad((y * probe).sum().sin(), (nodes, matrix), create_graph=True)
        for y in (expected, actual)
    ]
    for x, y in zip(*grads):
        assert torch.equal(x, y)
    for _ in range(3):
        directions = (torch.randn_like(nodes), torch.randn_like(matrix))
        hvps = [
            torch.autograd.grad(
                sum((g * v).sum() for g, v in zip(grad, directions)),
                (nodes, matrix),
                retain_graph=True,
            )
            for grad in grads
        ]
        for x, y in zip(*hvps):
            assert torch.equal(x, y)
