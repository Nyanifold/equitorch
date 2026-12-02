"""Fused TP storage preparation preserves all logical operand gradients.

Representation components carry O(3); base copies, channels and weight paths
are invariant. Strides are storage metadata. An invariant polynomial loss gives
covariant input gradients/HVPs and invariant parameter gradients. Native naive
execution supplies the same mathematical descriptor with ordinary PyTorch AD.
"""

import copy

import pytest
import torch

from equitorch import Irreps, ChanneledIrreps, TensorProduct, FullTensorProduct
from equitorch.core import configure_execution
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.backend
@pytest.mark.parametrize(
    "kind,mode,channels",
    [
        (FullTensorProduct, "u1u", 1),
        (FullTensorProduct, "u1u", 3),
        (FullTensorProduct, "uuu", 1),
        (FullTensorProduct, "uuu", 3),
        (FullTensorProduct, "uu1", 3),
        (TensorProduct, "u1u", 1),
        (TensorProduct, "uu1", 1),
    ],
)
def test_column_major_tp_operands_joint_gradients_and_three_hvps(
    kind, mode, channels, dtype, device
):
    base = Irreps("1x0e+1x2e")
    first = ChanneledIrreps(base, channels)
    second = base if mode == "u1u" else first
    with torch.random.fork_rng():
        torch.manual_seed(137)
        module = (
            kind(first, second, mode=mode)
            if kind is FullTensorProduct
            else kind(first, second, base if mode == "uu1" else first, mode=mode)
        ).to(dtype=dtype, device=device)
    reference = copy.deepcopy(module)
    configure_execution(reference, policy="autograd")
    x = torch.randn(base.dim, channels, 5, dtype=dtype, device=device).permute(2, 0, 1)
    y = (
        torch.randn(base.dim, 5, dtype=dtype, device=device).T
        if mode == "u1u"
        else torch.randn(base.dim, channels, 5, dtype=dtype, device=device).permute(
            2, 0, 1
        )
    )
    assert not x.is_contiguous() and not y.is_contiguous()
    inputs = [
        tuple(value.detach().clone().requires_grad_(True) for value in (x, y))
        for _ in range(2)
    ]
    outputs = [model(*values) for model, values in zip((reference, module), inputs)]
    output_axis = -1 if outputs[0].ndim == 2 else -2
    _compare(*outputs, "strided TP primal", representation_axes=(output_axis,))
    gradients = [
        torch.autograd.grad(
            out.square().sum(), (*values, *model.parameters()), create_graph=True
        )
        for model, values, out in zip((reference, module), inputs, outputs)
    ]
    gradient_axes = ((-2,), (-1,) if mode == "u1u" else (-2,), (-2, -1))
    for axes, (a, b) in zip(gradient_axes, zip(*gradients)):
        _compare(a, b, "strided TP gradient", representation_axes=axes)
    for _ in range(3):
        directions = (torch.randn_like(x), torch.randn_like(y))
        hvps = [
            torch.autograd.grad(
                sum((g * d).sum() for g, d in zip(gradient[:2], directions)),
                values,
                retain_graph=True,
            )
            for values, gradient in zip(inputs, gradients)
        ]
        for index, (a, b) in enumerate(zip(*hvps)):
            axes = (-1,) if index == 1 and mode == "u1u" else (-2,)
            _compare(
                a, b, "strided TP three HVP", second=True, representation_axes=axes
            )
