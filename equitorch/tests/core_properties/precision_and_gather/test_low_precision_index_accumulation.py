"""Low-precision routing preserves the declared transpose-sum arithmetic.

Selected rows/copies are invariant indices. The last feature axis can carry a
Cartesian vector, so input tangents/gradients carry its same representation.
Gate coordinates are independent invariants. Numerical errors retain complete
feature/Frobenius axes. Tests compare actual index_select AD without changing
its implementation or compiler configuration.
"""

import pytest
import torch

from equitorch import ChanneledIrreps, Gate, SO2RealGate, SO2RealIrreps
from equitorch.core._indexing import gather_axis


@pytest.mark.higher_ad
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_input_accumulation_primal_vjp_and_empty(dtype, device, axis):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(1)
    x = torch.randn(3, 3, 3, dtype=dtype, device=device, requires_grad=True)
    indices = torch.tensor([0, 1, 0, 1, 0, 1], device=device)
    actual = gather_axis(x, indices, dim=axis, accumulation="input")
    expected = x.index_select(axis, indices)
    assert torch.equal(actual, expected)
    probe = torch.randn_like(actual)
    gradients = [
        torch.autograd.grad((v * probe).sum(), x)[0] for v in (expected, actual)
    ]
    assert torch.equal(*gradients)
    empty = indices[:0]
    assert gather_axis(x, empty, dim=axis, accumulation="input").shape[axis] == 0


@pytest.mark.higher_ad
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.parametrize(
    "dtype,device",
    [(torch.float16, "cpu"), (torch.bfloat16, "cpu"), (torch.float16, "cuda")],
)
def test_low_precision_compiled_jvp_hvp_vmap(dtype, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(1)
    torch._dynamo.reset()
    x = torch.randn(4, 2, 3, device=device, dtype=dtype)
    direction = torch.randn_like(x)
    indices = torch.tensor([0, 1, 0, 1, 0, 1], device=device)

    def loss(v):
        y = gather_axis(v, indices, dim=1, accumulation="input")
        return y.float().sin().square().sum()

    def bundle(v, d):
        return torch.func.jvp(torch.func.grad(loss), (v,), (d,))

    expected = bundle(x, direction)
    observed = torch.compile(bundle, fullgraph=True)(x, direction)
    assert all(torch.equal(a, b) for a, b in zip(expected, observed))
    batch = torch.stack((x, x))
    gradients = torch.vmap(torch.func.grad(loss))(batch)
    assert torch.equal(gradients[0], expected[0])


@pytest.mark.higher_ad
@pytest.mark.parametrize("so2", [False, True])
def test_gate_input_accumulation_matches_source_repeat(so2):
    torch.manual_seed(1)
    dtype = torch.bfloat16
    irreps = SO2RealIrreps("3x1") if so2 else "3x1o"
    model = (SO2RealGate if so2 else Gate)(
        None,
        ChanneledIrreps(irreps, 3),
        gate_groups=(0, 1, 0),
        accumulation="input",
    )
    x = torch.randn(4, model.layout.dim, 3, dtype=dtype)
    gates = torch.randn(4, 2, 3, dtype=dtype, requires_grad=True)
    expected = x * gates.index_select(1, model.gate_indices)
    actual = model(x, gates)
    probe = torch.randn_like(actual)
    grads = [
        torch.autograd.grad((v * probe).sum(), gates)[0] for v in (expected, actual)
    ]
    assert torch.equal(expected, actual) and torch.equal(*grads)


@pytest.mark.higher_ad
def test_invalid_accumulation_policy_rejected():
    with pytest.raises(ValueError, match="accumulation"):
        Gate(None, "1x1o", accumulation="unknown")
    with pytest.raises(ValueError, match="accumulation"):
        gather_axis(torch.ones(2, 3), torch.tensor([0]), dim=0, accumulation=None)
