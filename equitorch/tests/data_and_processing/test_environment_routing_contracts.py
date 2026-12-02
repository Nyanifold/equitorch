"""Environment type/edge labels are discrete invariants with explicit domains.

Vectors and their gradients/HVPs are Cartesian, radial/envelope/degree/source
weights are invariant scalars, and the environment Gram output is invariant.
Parameter errors use complete Frobenius coordinates. Actual-source equivalence
is separately exercised by test_dpa4_initialization and descriptor regressions.
"""

import copy

import pytest
import torch
from torch import nn

from equitorch.nn import EnvironmentSeed
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


def _model(dtype, device):
    return EnvironmentSeed(
        nn.Embedding(4, 2), nn.Linear(2, 3), nn.Linear(7, 3), nn.Linear(3, 4),
        embed_dim=3, axis_dim=1, dtype=dtype,
    ).to(dtype=dtype, device=device)


def _inputs(dtype, device):
    return (
        torch.randn(3, 3, dtype=dtype, device=device) + 1,
        torch.randn(3, 2, dtype=dtype, device=device),
        torch.rand(3, 1, dtype=dtype, device=device),
        torch.tensor([0, 1, 3], dtype=torch.int32, device=device),
        torch.tensor([[0, 1, 0], [1, 2, 1]], device=device),
        torch.ones(3, 1, 1, dtype=dtype, device=device),
    )


@pytest.mark.contract
@pytest.mark.parametrize("problem", [
    "negative_endpoint", "large_endpoint", "float_endpoint", "negative_type",
    "large_type", "float_type", "bool_type",
])
def test_bad_discrete_domains_are_rejected_before_table_lookup(problem):
    model = _model(torch.float32, "cpu")
    inputs = list(_inputs(torch.float32, "cpu"))
    if problem == "negative_endpoint":
        inputs[4][0, 0] = -1
    elif problem == "large_endpoint":
        inputs[4][1, 0] = 3
    elif problem == "float_endpoint":
        inputs[4] = inputs[4].float()
    elif problem == "negative_type":
        inputs[3][0] = -1
    elif problem == "large_type":
        inputs[3][0] = 4
    elif problem == "float_type":
        inputs[3] = inputs[3].float()
    else:
        inputs[3] = inputs[3].bool()
    with pytest.raises((RuntimeError, ValueError)):
        model(*inputs)


@pytest.mark.contract
@pytest.mark.compile
def test_padding_row_compiled_joint_ad_reload_and_empty(dtype, device):
    torch._dynamo.reset()
    try:
        model = _model(dtype, device)
        inputs = list(_inputs(dtype, device))
        for i in (0, 1, 2, 5):
            inputs[i].requires_grad_()
        weight = torch.rand(3, 1, dtype=dtype, device=device, requires_grad=True)
        expected = model(*inputs, source_weight=weight)
        compiled = torch.compile(model, fullgraph=True)
        exported = torch.export.export(model, tuple(inputs), dict(source_weight=weight)).module()
        restored = copy.deepcopy(model)
        restored.load_state_dict(model.state_dict())
        for candidate in (compiled, exported, restored):
            actual = candidate(*inputs, source_weight=weight)
            _compare(expected, actual, "environment route forward", representation_axes=())
            variables = [inputs[i] for i in (0, 1, 2, 5)] + [weight]
            ga = torch.autograd.grad(
                model(*inputs, source_weight=weight).sin().sum(),
                (*variables, *model.parameters()),
            )
            gb = torch.autograd.grad(actual.sin().sum(), (*variables, *candidate.parameters()))
            for a, b in zip(ga, gb):
                _compare(a, b, "environment route joint AD", representation_axes=tuple(range(a.ndim)))
        # Row 3 is a learned source pad row, and has a live gradient.
        gradient = torch.autograd.grad(model(*inputs).square().sum(), model.type_embedding.weight)[0]
        assert torch.linalg.vector_norm(gradient[3]) > 0
        empty = [value[:0] if i in (0, 1, 2) else value for i, value in enumerate(inputs)]
        empty[4] = inputs[4][:, :0]
        assert compiled(*empty).shape == (3, 4)
    finally:
        torch._dynamo.reset()
