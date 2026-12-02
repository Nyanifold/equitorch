"""Storage views must preserve the declared fused L2 action and derivatives.

Node/edge features carry the spherical coefficient axis, channels are invariant,
and Wigner matrices carry two coefficient axes. Edge indices are integer node
labels and never differentiable. Transposes/slices change physical storage only,
including empty edge axes; they must preserve the same operator. Joint VJPs,
three HVPs and single-input JVPs compare full L2/Frobenius coordinates.
"""

import pytest
import torch

from equitorch import Irreps, ChanneledIrreps, SO3ToSO2Aligned, SO2AlignedToSO3
from equitorch.nn._aligned_execution import (
    gather_aligned_pair,
    inverse_aligned_edges,
    validate_aligned_execution,
)
from equitorch.tests.utils.triton_aligned_execution_helpers import _inputs
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry

dtype = symmetry.dtype


def _storage_compare(reference, actual, name, **kwargs):
    if reference.numel() == 0:
        # Empty edge tensors are explicitly required by this boundary test;
        # they are not a successful numeric conversion of a required output.
        assert actual.shape == reference.shape
        assert actual.dtype == reference.dtype
        assert actual.device == reference.device
        assert actual.numel() == 0
    else:
        _compare(reference, actual, name, **kwargs)


def _strided(value):
    """Keep values in every second column of an independent leaf allocation."""
    storage = value.new_zeros((*value.shape[:-1], value.shape[-1] * 2))
    storage[..., ::2] = value.detach()
    return storage.requires_grad_(value.requires_grad)[..., ::2]


def _case(dtype, inverse, empty):
    nodes, edges, matrix = _inputs(dtype, 4, 0 if empty else 7)
    # Typical (E,2) table transpose, whose edge stride is 2 rather than 1.
    edges = edges.t().contiguous().t()
    matrix = _strided(matrix)
    value = _strided(
        torch.randn(
            0 if empty else 7, 9, 4, dtype=dtype, device="cuda", requires_grad=True
        )
        if inverse
        else nodes
    )
    spec = ChanneledIrreps(Irreps("1x0+1x1+1x2"), 4 if inverse else 8)
    plan = (SO2AlignedToSO3(spec, 2) if inverse else SO3ToSO2Aligned(spec, 2)).cuda()
    validate_aligned_execution(plan, "triton_l2")

    def run(x, w, execution):
        return (
            inverse_aligned_edges(plan, x, w, execution=execution)
            if inverse
            else gather_aligned_pair(plan, x, edges, w, execution=execution)
        )

    return value, matrix, run


@pytest.mark.backend
@pytest.mark.triton
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_strided_storage_joint_vjp_three_hvps_and_single_input_jvp(
    dtype, inverse, empty
):
    x, w, run = _case(dtype, inverse, empty)
    outputs = [run(x, w, mode) for mode in ("torch", "triton_l2")]
    _storage_compare(*outputs, "strided fused forward", representation_axes=(1,))
    gradients = [
        torch.autograd.grad(out.square().sum(), (x, w), create_graph=True)
        for out in outputs
    ]
    for index, (a, b) in enumerate(zip(*gradients)):
        _storage_compare(
            a,
            b,
            "strided fused joint VJP",
            representation_axes=(1,) if index == 0 else (1, 2),
        )
    for _ in range(3):
        tangent = (torch.randn_like(x), torch.randn_like(w))
        hvps = [
            torch.autograd.grad(
                sum((g * v).sum() for g, v in zip(group, tangent)),
                (x, w),
                retain_graph=True,
            )
            for group in gradients
        ]
        for index, (a, b) in enumerate(zip(*hvps)):
            _storage_compare(
                a,
                b,
                "strided fused joint HVP",
                second=True,
                representation_axes=(1,) if index == 0 else (1, 2),
            )
    for index in (0, 1):
        primal = (x, w)[index].detach()
        tangent = torch.randn_like(primal)

        def call(value, mode):
            return (
                run(value, w.detach(), mode)
                if index == 0
                else run(x.detach(), value, mode)
            )

        results = [
            torch.func.jvp(lambda v: call(v, mode), (primal,), (tangent,))[1]
            for mode in ("torch", "triton_l2")
        ]
        _storage_compare(
            *results, "strided fused single-input JVP", representation_axes=(1,)
        )


@pytest.mark.backend
@pytest.mark.compile
@pytest.mark.triton
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("inverse", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_strided_storage_fullgraph_forward_and_backward(dtype, inverse, empty):
    x, w, run = _case(dtype, inverse, empty)
    compiled = torch.compile(
        lambda a, b: run(a, b, "triton_l2"), fullgraph=True, dynamic=False
    )
    expected, actual = run(x, w, "torch"), compiled(x, w)
    _storage_compare(
        expected, actual, "compiled strided fused forward", representation_axes=(1,)
    )
    gradients = [
        torch.autograd.grad(out.square().sum(), (x, w)) for out in (expected, actual)
    ]
    for index, (a, b) in enumerate(zip(*gradients)):
        _storage_compare(
            a,
            b,
            "compiled strided fused VJP",
            representation_axes=(1,) if index == 0 else (1, 2),
        )


@pytest.mark.backend
@pytest.mark.compile
@pytest.mark.triton
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("inverse", [False, True])
def test_empty_edges_compiled_forward_over_reverse(dtype, inverse):
    x, w, run = _case(dtype, inverse, True)
    x, w = x.detach(), w.detach()

    def bundle(a, b, va, vb, mode):
        gradient = torch.func.grad(
            lambda u, v: run(u, v, mode).square().sum(), argnums=(0, 1)
        )
        return torch.func.jvp(gradient, (a, b), (va, vb))

    compiled = torch.compile(
        lambda a, b, va, vb: bundle(a, b, va, vb, "triton_l2"),
        fullgraph=True,
        dynamic=False,
    )
    args = (x, w, torch.randn_like(x), torch.randn_like(w))
    expected, actual = bundle(*args, "torch"), compiled(*args)
    for group_a, group_b in zip(expected, actual):
        for index, (a, b) in enumerate(zip(group_a, group_b)):
            _storage_compare(
                a,
                b,
                "empty fused compiled forward over reverse",
                representation_axes=(1,) if index == 0 else (1, 2),
            )
