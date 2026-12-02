"""Force-FD Hessians preserve higher parameter AD without defective Source AD.

Positions/forces and their gradients carry Cartesian indices. Hessians carry
two Cartesian indices. Parameters are invariant scalar coordinates and their
errors keep full Frobenius axes. Source force calls are real Torch models;
the FD observation is explicitly a verification oracle, not a fake backend.
"""

import pytest
import torch

from equitorch.convert import finite_difference_hessian
from equitorch.convert.base.session import ConversionSession
from equitorch.convert.base.verification import parameter_gradient_check, VerificationError
from equitorch.nn import ScalarLayerNorm
from equitorch.tests.utils.metrics import _compare, _record_metrics, _METRICS  # noqa: F401
from equitorch.tests.utils import symmetry

device, dtype = symmetry.device, symmetry.dtype


def _force(module, positions):
    coefficients = positions.new_tensor([[0.3, -0.2, 0.5, 0.7]])
    energy = (module(positions).sin() * coefficients).sum()
    return -torch.autograd.grad(energy, positions, create_graph=True)[0]


def _analytic_hessian(module, positions):
    force = _force(module, positions).reshape(-1)
    return torch.stack(
        [
            torch.autograd.grad(
                -value, positions, create_graph=True, retain_graph=True
            )[0].reshape(-1)
            for value in force
        ]
    ).unsqueeze(0)


@pytest.mark.higher_ad
def test_actual_force_fd_hessian_and_live_parameter_gradient(device):
    torch.manual_seed(820)
    source = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.LayerNorm(4)).to(
        device=device, dtype=torch.float64
    )
    target = torch.nn.Sequential(torch.nn.Linear(3, 4), ScalarLayerNorm(4)).to(
        device=device, dtype=torch.float64
    )
    session = ConversionSession(source, target)
    session.common()
    report = session.finish(
        source_constant=lambda _: None, target_constant=lambda _: None
    )
    x = torch.randn(2, 3, dtype=torch.float64, device=device).requires_grad_()
    expected = _analytic_hessian(source, x)
    observed = finite_difference_hessian(lambda point: _force(source, point), x)
    _compare(
        expected,
        observed,
        "source analytic/force FD Hessian",
        second=True,
        representation_axes=(-2, -1),
    )
    metrics = parameter_gradient_check(
        report,
        source,
        target,
        variable=x,
        reference_objective=lambda m, p: (
            finite_difference_hessian(lambda q: _force(m, q), p).square().sum()
        ),
        target_objective=lambda m, p: _analytic_hessian(m, p).square().sum(),
        reference_second_order="finite_difference",
        reference_fd_dtype=torch.float64,
        reference_dtype=torch.float64,
        parameter_hvp_projections=3,
    )()
    _METRICS.extend(
        dict(
            name=name,
            dtype=str(x.dtype),
            worst_l2=m.worst_l2,
            reference_norm=m.reference_norm,
        )
        for name, m in metrics.items()
    )
    assert all(
        m.reference_norm > 0
        for name, m in metrics.items()
        if name.startswith("parameter_gradient/")
    )


@pytest.mark.higher_ad
@pytest.mark.cuda
def test_hessian_fd_force_sign_orientation_and_rng(device):
    x = torch.tensor(
        [[0.2, -0.4, 0.7]], dtype=torch.float64, device=device, requires_grad=True
    )
    matrix = x.new_tensor([[2.0, 0.2, -0.1], [0.7, 3.0, 0.3], [0.4, -0.2, 4.0]])
    state = torch.cuda.get_rng_state() if device == "cuda" else torch.get_rng_state()

    def force(point):
        torch.rand(3, device=device)
        return -(point @ matrix)

    observed = finite_difference_hessian(force, x)
    _compare(
        matrix.T.unsqueeze(0),
        observed,
        "force Hessian sign/axes",
        second=True,
        representation_axes=(-2, -1),
    )
    after = torch.cuda.get_rng_state() if device == "cuda" else torch.get_rng_state()
    assert torch.equal(state, after)


@pytest.mark.higher_ad
def test_reference_objective_precision_retains_original_parameter_coordinates(
    dtype, device
):
    torch.manual_seed(822)
    source = torch.nn.Linear(3, 4, dtype=dtype, device=device)
    target = torch.nn.Linear(3, 4, dtype=dtype, device=device)
    source.alias = source.weight
    target.alias = target.weight
    session = ConversionSession(source, target)
    session.common()
    report = session.finish(
        source_constant=lambda _: None, target_constant=lambda _: None
    )
    x = torch.randn(2, 3, dtype=dtype, device=device)
    seen = []

    def reference_objective(module, point):
        seen.append((point.dtype, module.weight.dtype))
        return module(point).sin().square().sum()

    original = {
        name: value.detach().clone() for name, value in source.state_dict().items()
    }
    metrics = parameter_gradient_check(
        report,
        source,
        target,
        variable=x,
        reference_dtype=torch.float64,
        reference_objective=reference_objective,
        target_objective=lambda m, p: m(p).sin().square().sum(),
        parameter_hvp_projections=3,
    )()
    assert metrics and all(p == w == torch.float64 for p, w in seen)
    assert source.alias is source.weight and source.weight.dtype == dtype
    assert all(torch.equal(v, source.state_dict()[k]) for k, v in original.items())


@pytest.mark.higher_ad
def test_hessian_fd_rejects_invalid_source_values():
    x = torch.ones(1, 3, dtype=torch.float64, requires_grad=True)
    with pytest.raises(VerificationError, match="source forces"):
        finite_difference_hessian(lambda p: p[:, :2], x)
    with pytest.raises(ValueError, match="step"):
        finite_difference_hessian(lambda p: -p, x, step=0)
    with pytest.raises(VerificationError, match="did not converge"):
        finite_difference_hessian(lambda p: p.sign(), torch.zeros_like(x))
