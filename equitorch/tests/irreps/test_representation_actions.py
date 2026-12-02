"""Explicit representation action with independent batches and matrix inputs.

Features carry O(3); copies/channels and leading sample axes are invariant.
Each packed matrix block carries two component indices, shared across copies.
Input/matrix gradients carry the dual action and joint HVPs both dual indices.
Global matrices may broadcast across samples without changing feature storage.
"""

import pytest
import torch

from equitorch import ChanneledIrreps, Irreps, RepresentationAction
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


def _definition(x, matrix, irreps, channels):
    value = x.unsqueeze(-1) if channels is None else x
    parts, start, offset = [], 0, 0
    for mu, ir in irreps:
        block = value[..., start : start + mu * ir.dim, :].unflatten(-2, (ir.dim, mu))
        operator = matrix[..., offset : offset + ir.dim**2].unflatten(
            -1, (ir.dim, ir.dim)
        )
        parts.append(
            torch.einsum("...ij,...jkc->...ikc", operator, block).flatten(-3, -2)
        )
        start += mu * ir.dim
        offset += ir.dim**2
    result = torch.cat(parts, -2)
    return result.squeeze(-1) if channels is None else result


@pytest.mark.contract
@pytest.mark.parametrize("channels", [None, 1, 3])
@pytest.mark.parametrize(
    "prefix,matrix_prefix",
    [
        ((), ()),
        ((2, 3), ()),
        ((2, 3), (3,)),
        ((2, 3), (1, 3)),
        ((2, 3), (2, 3)),
        ((0, 2), ()),
    ],
)
def test_joint_action_definition_and_derivatives(
    channels, prefix, matrix_prefix, dtype, device
):
    torch.manual_seed(505)
    irreps = Irreps("2x0e+1x0o+2x1e+3x1o+1x2e")
    spec = irreps if channels is None else ChanneledIrreps(irreps, channels)
    action = RepresentationAction(spec)
    shape = (
        (*prefix, irreps.dim) if channels is None else (*prefix, irreps.dim, channels)
    )
    x = (torch.randn(shape, dtype=dtype, device=device) * 0.2).requires_grad_()
    matrix = (
        torch.randn(*matrix_prefix, action.matrix_dim, dtype=dtype, device=device) * 0.2
    ).requires_grad_()
    a, b = _definition(x, matrix, irreps, channels), action(x, matrix)
    axis = -1 if channels is None else -2

    def check(u, v, name, axes, second=False):
        if u.numel():
            _compare(u, v, name, representation_axes=axes, second=second)
        else:
            assert u.shape == v.shape and u.dtype == v.dtype
            assert v.numel() == 0

    check(a, b, "action declared output", (axis,))
    probe = torch.randn_like(a)

    def loss(y):
        return (y * probe).sum().sin() + 0.03 * y.square().sum()

    ga, gb = [
        torch.autograd.grad(loss(y), (x, matrix), create_graph=True) for y in (a, b)
    ]
    for i, (u, v) in enumerate(zip(ga, gb)):
        check(u, v, "action joint gradient", (axis,) if i == 0 else (-1,))
    for _ in range(3):
        tangent = (torch.randn_like(x) * 0.1, torch.randn_like(matrix) * 0.1)
        ha, hb = [
            torch.autograd.grad(
                sum((g * t).sum() for g, t in zip(grad, tangent)),
                (x, matrix),
                retain_graph=True,
            )
            for grad in (ga, gb)
        ]
        for i, (u, v) in enumerate(zip(ha, hb)):
            check(u, v, "action joint 3HVP", (axis,) if i == 0 else (-1,), True)
    wrong = x.unsqueeze(-1) if channels is None else x[..., 0]
    with pytest.raises(ValueError, match="trailing shape"):
        action(wrong, matrix)
    with pytest.raises(ValueError, match="Representation"):
        action(x, matrix[..., :-1])


@pytest.mark.contract
def test_action_rejects_added_matrix_batch_axes():
    action = RepresentationAction("1x0+1x1")
    with pytest.raises(ValueError, match="batch axes"):
        action(torch.randn(4), torch.randn(2, action.matrix_dim))


@pytest.mark.contract
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.parametrize("channels", [None, 1, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_action_default_cuda_fullgraph(channels, dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    irreps = Irreps("2x0e+2x1o+1x2e")
    spec = irreps if channels is None else ChanneledIrreps(irreps, channels)
    action = RepresentationAction(spec)
    shape = (2, 3, irreps.dim) if channels is None else (2, 3, irreps.dim, channels)
    x = torch.randn(shape, dtype=dtype, device="cuda", requires_grad=True)
    matrix = torch.randn(
        3, action.matrix_dim, dtype=dtype, device="cuda", requires_grad=True
    )
    a, b = action(x, matrix), torch.compile(action, fullgraph=True)(x, matrix)
    axis = -1 if channels is None else -2
    _compare(a, b, "action compiled output", representation_axes=(axis,))
    probe = torch.randn_like(a)
    ga, gb = [torch.autograd.grad((y * probe).sum().sin(), (x, matrix)) for y in (a, b)]
    for i, (u, v) in enumerate(zip(ga, gb)):
        _compare(
            u,
            v,
            "action compiled gradient",
            representation_axes=(axis,) if i == 0 else (-1,),
        )
