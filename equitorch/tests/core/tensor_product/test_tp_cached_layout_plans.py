"""TP backend transposes are constructor plans with separate base copies/C.

Features and their covectors carry declared SO(3)/O(3) component axes. Base
copies/channels and weight coordinates are invariant. These layout tests use
independent indexed-coordinate definitions, while TP source equivalence and
high-order derivatives are exercised by the actual e3nn/cuEq suites.
"""

import copy

import pytest
import torch

from equitorch import ChanneledIrreps, Irreps, TensorProduct, FullTensorProduct
from equitorch.irreps import TransposeIrrepsLayout
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.contract
@pytest.mark.parametrize(
    "kind,mode",
    [
        (TensorProduct, "uuu"),
        (TensorProduct, "u1u"),
        (TensorProduct, "uu1"),
        (FullTensorProduct, "uuu"),
        (FullTensorProduct, "u1u"),
    ],
)
def test_cached_tp_axis_plans_coordinates_lifecycle_and_noncontiguous(
    kind, mode, dtype, device
):
    base1, base2, output = [
        Irreps(s) for s in ("2x0e+3x1o+1x2e", "2x0e+1x1o", "1x0e+2x1o+1x2e")
    ]
    C = 2
    one = ChanneledIrreps(base1, C)
    two = base2 if mode == "u1u" else ChanneledIrreps(base2, C)
    module = (
        kind(
            one, two, output if mode == "uu1" else ChanneledIrreps(output, C), mode=mode
        )
        if kind is TensorProduct
        else kind(one, two, mode=mode)
    ).to(dtype=dtype, device=device)
    assert all(
        isinstance(plan, TransposeIrrepsLayout) for plan in module.input_transposes
    )
    # Mark component, base copy and C independently with unique coordinates.
    x = torch.arange(3 * base1.dim * C, dtype=dtype, device=device).reshape(
        3, base1.dim, C
    )
    expected = []
    offset = 0
    for mu, ir in base1:
        for copy_index in range(mu):
            if mode == "uuu" and kind is TensorProduct:
                expected.extend(
                    x[:, offset + m * mu + copy_index, c]
                    for c in range(C)
                    for m in range(ir.dim)
                )
            else:
                expected.extend(
                    x[:, offset + m * mu + copy_index, c]
                    for m in range(ir.dim)
                    for c in range(C)
                )
        offset += mu * ir.dim
    reference = torch.stack(expected, dim=-1)
    plan = module.input_transposes[0]
    actual = (
        plan(x.flatten(1))
        if mode == "uuu" and kind is TensorProduct
        else plan(x.transpose(1, 2)).transpose(1, 2).flatten(1)
    )
    assert torch.equal(actual, reference)
    pointers = {
        name: value.data_ptr()
        for name, value in module.named_buffers()
        if "input_transposes" in name or "output_transpose" in name
    }
    assert pointers and not any("transpose" in name for name in module.state_dict())
    a = torch.randn(3, C, base1.dim, dtype=dtype, device=device).transpose(1, 2)
    b = (
        torch.randn(3, base2.dim, dtype=dtype, device=device)
        if mode == "u1u"
        else torch.randn(3, C, base2.dim, dtype=dtype, device=device).transpose(1, 2)
    )
    expected = module(a, b)
    for _ in range(2):
        assert torch.equal(module(a, b), expected)
        assert pointers == {
            name: value.data_ptr()
            for name, value in module.named_buffers()
            if "input_transposes" in name or "output_transpose" in name
        }
    moved = copy.deepcopy(module).to(dtype=torch.float32).to(dtype=dtype)
    moved.load_state_dict(module.state_dict())
    assert torch.equal(moved(a, b), expected)
    empty = module(a[:0], b[:0])
    assert empty.shape == expected[:0].shape
