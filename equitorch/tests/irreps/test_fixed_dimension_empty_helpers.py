"""Model helpers preserve declared coefficient/copy axes for empty batches.

Norm features transform as O(3) irreps. Their per-copy biases and invariant
losses are scalars. Radial weights and MACE scalar readouts are invariant.
Input gradients/HVPs carry dual feature axes, with parameter comparisons using
full Frobenius coordinates. Original e3nn supplies the norm activation oracle.
"""

import pytest
import torch
from torch.func import functional_call

from equitorch.nn.models.nequip.convnetlayer import _NormActivation
from equitorch.nn.models.mace.blocks import LinearReadoutBlock, NonLinearReadoutBlock
from equitorch.nn.models.equiformer_v3.radial_function import RadialFunction
from equitorch.tests.utils.harness import _joint
from equitorch.tests.utils.metrics import _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.contract
@pytest.mark.compile
def test_norm_activation_per_copy_bias_and_empty_compiled_ad(dtype, device):
    from e3nn.nn import NormActivation

    from e3nn import o3

    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        target = _NormActivation("2x0e+3x1o", torch.sigmoid, bias=True).to(device)
        source = NormActivation(o3.Irreps("2x0e+3x1o"), torch.sigmoid, bias=True).to(
            device
        )
    finally:
        torch.set_default_dtype(previous_dtype)
    bias = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5], dtype=dtype, device=device)

    def reorder(x):
        return torch.cat(
            (
                x[..., :2],
                x[..., 2:].unflatten(-1, (3, 3)).transpose(-1, -2).flatten(-2),
            ),
            -1,
        )

    def actual(x, values):
        return functional_call(target, {"biases": values}, (x,))

    def definition(x, values):
        return reorder(functional_call(source, {"biases": values}, (reorder(x),)))

    x = torch.randn(3, 11, dtype=dtype, device=device)
    _joint(actual, definition, (x, bias), (-1,), ((-1,), (-1,)), "norm copy biases")
    empty_x = x[:0]

    def empty_bundle(value, offsets):
        result = actual(value, offsets)
        gradients = torch.func.grad(
            lambda a, b: actual(a, b).square().sum(), argnums=(0, 1)
        )(value, offsets)
        return result, gradients

    output, (gx, gb) = torch.compile(empty_bundle, fullgraph=True)(empty_x, bias)
    assert output.shape == gx.shape == (0, 11)
    assert torch.equal(gb, torch.zeros_like(bias))
    assert definition(empty_x, bias).shape == output.shape
    empty = _NormActivation([], torch.sigmoid).to(device)
    assert empty(torch.empty(2, 0, dtype=dtype, device=device)).shape == (2, 0)


@pytest.mark.contract
@pytest.mark.compile
@pytest.mark.parametrize("degree_parameters", [False, True])
def test_radial_declared_expansion_empty_compiled_grad(
    degree_parameters, dtype, device
):
    torch._dynamo.reset()
    model = RadialFunction(
        [3, 8, 6],
        lmax=2,
        mmax=2,
        use_rad_l_parametrization=degree_parameters,
    ).to(device=device, dtype=dtype)
    expected_components = 9
    for rows in (3, 0):
        x = torch.randn(rows, 3, dtype=dtype, device=device)

        def loss(value):
            return model(value).square().sum()

        eager = torch.func.grad(loss)(x)
        compiled = torch.compile(torch.func.grad(loss), fullgraph=True)(x)
        torch.testing.assert_close(compiled, eager)
        assert model(x).shape == (
            rows,
            expected_components,
            2 if degree_parameters else 1,
        )


@pytest.mark.contract
@pytest.mark.compile
def test_mace_multihead_empty_readout_compiled_grad(dtype, device):
    torch._dynamo.reset()
    model = NonLinearReadoutBlock(
        "2x0e", "4x0e", torch.nn.functional.silu, "2x0e", num_heads=2
    ).to(device=device, dtype=dtype)
    for rows in (3, 0):
        x = torch.randn(rows, 2, dtype=dtype, device=device)
        heads = torch.arange(rows, device=device) % 2

        def loss(value):
            return model(value, heads).square().sum()

        eager = torch.func.grad(loss)(x)
        compiled = torch.compile(torch.func.grad(loss), fullgraph=True)(x)
        torch.testing.assert_close(compiled, eager)
        assert model(x, heads).shape == (rows, 2)


@pytest.mark.contract
@pytest.mark.parametrize("heads", [0, -1, True, 1.5])
def test_mace_readout_invalid_heads_reject_before_rng(heads):
    before = torch.get_rng_state()
    with pytest.raises(ValueError, match="num_heads"):
        NonLinearReadoutBlock("2x0e", "4x0e", torch.sigmoid, num_heads=heads)
    assert torch.equal(before, torch.get_rng_state())


@pytest.mark.contract
def test_mace_unmasked_readout_does_not_require_head_divisibility():
    model = NonLinearReadoutBlock("2x0e", "4x0e", torch.sigmoid, num_heads=3)
    assert model(torch.randn(2, 2)).shape == (2, 1)
    assert model(torch.empty(0, 2)).shape == (0, 1)
    linear = LinearReadoutBlock("2x0e")
    assert linear(torch.randn(2, 2)).shape == (2, 1)
    assert linear(torch.empty(0, 2)).shape == (0, 1)
