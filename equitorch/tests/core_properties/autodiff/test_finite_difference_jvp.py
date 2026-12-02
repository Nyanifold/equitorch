"""Directional FD uses fixed samples, explicit coordinates and Frobenius errors.

The polynomial observer takes Cartesian vectors and emits invariant row
scalars. Input directions transform with their vectors. The LayerNorm observer
uses invariant scalar channels, whose gradient coordinates retain their full
Frobenius axes. No source forward or derivative implementation is replaced.
"""

import pytest
import torch
from torch import nn

from equitorch.convert import finite_difference_jvp, VerificationError
from equitorch.nn import ScalarLayerNorm
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.higher_ad
@pytest.mark.cuda
def test_joint_observer_jvp_rng_and_grad_policy(dtype, device):
    a = torch.randn(4, 3, dtype=dtype, device=device)
    b = torch.randn_like(a)
    directions = (torch.randn_like(a), torch.randn_like(b))
    devices = [a.device.index or 0] if a.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(37)
        for index in devices:
            torch.cuda.default_generators[index].manual_seed(37)
        noise = torch.rand(4, dtype=dtype, device=device)

    def observer(x, y):
        random = torch.rand(4, dtype=dtype, device=device)
        return random * (x * y).sum(-1) * x.square().sum(-1)

    def definition(x, y):
        return noise * (x * y).sum(-1) * x.square().sum(-1)

    _, expected = torch.func.jvp(definition, (a, b), directions)
    before = torch.random.get_rng_state().clone()
    cuda_before = torch.cuda.get_rng_state(a.device) if a.is_cuda else None
    with torch.no_grad():
        observed = finite_difference_jvp(
            observer,
            (a, b),
            directions,
            seed=37,
            step=0.04 if dtype == torch.float32 else 0.004,
            atol=1e-4 if dtype == torch.float32 else 1e-8,
            rtol=1e-3 if dtype == torch.float32 else 1e-6,
        )
        assert not torch.is_grad_enabled()
    assert not observed.requires_grad
    assert torch.equal(before, torch.random.get_rng_state())
    if a.is_cuda:
        assert torch.equal(cuda_before, torch.cuda.get_rng_state(a.device))
    _compare(
        expected,
        observed,
        "joint invariant observable FD JVP",
        second=True,
        representation_axes=(0,),
    )


@pytest.mark.higher_ad
def test_actual_layer_norm_valid_second_derivative_observer(device):
    torch.manual_seed(37)
    source = nn.Sequential(nn.Linear(3, 4), nn.LayerNorm(4)).to(
        device=device, dtype=torch.float64
    )
    target = nn.Sequential(nn.Linear(3, 4), ScalarLayerNorm(4)).to(
        device=device, dtype=torch.float64
    )
    target.load_state_dict(source.state_dict())
    x = torch.randn(4, 3, device=device, dtype=torch.float64, requires_grad=True)
    probe = torch.randn(4, 4, device=device, dtype=torch.float64)
    first_direction, second_direction = torch.randn_like(x), torch.randn_like(x)

    def second(module, point, create_graph):
        loss = (module(point) * probe).sum().sin()
        gradient = torch.autograd.grad(loss, point, create_graph=True)[0]
        return torch.autograd.grad(
            (gradient * first_direction).sum(), point, create_graph=create_graph
        )[0]

    observed = finite_difference_jvp(
        lambda point: second(source, point, False), (x,), (second_direction,)
    )
    expected = torch.autograd.grad(
        (second(target, x, True) * second_direction).sum(), x
    )[0]
    _compare(
        expected,
        observed,
        "actual LayerNorm second-AD FD JVP",
        second=True,
        representation_axes=(0, 1),
    )


@pytest.mark.higher_ad
@pytest.mark.parametrize(
    "options",
    [
        dict(step=0),
        dict(step=True),
        dict(step=float("nan")),
        dict(max_refinements=0),
        dict(max_refinements=True),
    ],
)
def test_invalid_fd_controls_rejected(options):
    x = torch.ones(2, 3, dtype=torch.float64)
    with pytest.raises(ValueError):
        finite_difference_jvp(lambda a: a, (x,), (x,), **options)


@pytest.mark.higher_ad
def test_invalid_observer_and_direction_storage_rejected():
    x = torch.ones(2, 3, dtype=torch.float64)
    with pytest.raises(ValueError):
        finite_difference_jvp(lambda a: a, (x,), (x.float(),))
    with pytest.raises(ValueError):
        finite_difference_jvp(lambda a: a, (1,), (x,))
    with pytest.raises(VerificationError, match="finite"):
        finite_difference_jvp(lambda a: a * float("nan"), (x,), (x,))
