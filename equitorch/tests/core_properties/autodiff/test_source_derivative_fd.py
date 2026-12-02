"""Validate Source finite differences where fused LayerNorm loses third terms.

Inputs, parameters and all derivative coordinates are invariant scalars. The
force-like objective differentiates a scalar once w.r.t. its input; its Hessian
therefore needs native LayerNorm third/fourth terms. The untouched source's
first loss derivatives are valid; converged FD of those is an independent
oracle for higher loss derivatives, with complete parameter Frobenius axes.
"""

import pytest
import torch

from equitorch.nn import ScalarLayerNorm
from equitorch.convert.base.session import ConversionSession
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.tests.utils.metrics import _record_metrics, _METRICS  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.higher_ad
@pytest.mark.parametrize("fd_dtype", [None, torch.float64])
def test_force_loss_source_first_gradient_fd_checks_full_native_mixed_and_three_hvps(
    dtype, device, fd_dtype
):
    torch.manual_seed(813)
    source = torch.nn.Sequential(
        torch.nn.Linear(4, 5, dtype=dtype, device=device),
        torch.nn.LayerNorm(5, dtype=dtype, device=device),
    )
    target = torch.nn.Sequential(
        torch.nn.Linear(4, 5, dtype=dtype, device=device),
        ScalarLayerNorm(5, dtype=dtype, device=device),
    )
    source.alias = source[0].weight
    target.alias = target[0].weight
    for module in (source, target):
        module.register_parameter(
            "frozen",
            torch.nn.Parameter(
                torch.ones(5, dtype=dtype, device=device), requires_grad=False
            ),
        )
    session = ConversionSession(source, target)
    session.common()
    report = session.finish(
        source_constant=lambda _: None, target_constant=lambda _: None
    )
    x = torch.randn(2, 4, dtype=dtype, device=device)
    probe = torch.randn(2, 5, dtype=dtype, device=device)

    def objective(module, value):
        y = module(value)
        energy = ((y * probe).sum() * y.new_tensor(0.1)).sin()
        force = torch.autograd.grad(energy, value, create_graph=True)[0]
        return force.square().sum() + y.new_tensor(0.01) * energy.square()

    before = {
        name: value.detach().clone() for name, value in source.state_dict().items()
    }
    checker = parameter_gradient_check(
        report,
        source,
        target,
        variable=x,
        reference_objective=objective,
        target_objective=objective,
        parameter_hvp_projections=3,
        reference_second_order="finite_difference",
        reference_fd_dtype=fd_dtype,
    )
    results = checker()
    assert "finite differences" in checker.objective_description
    assert len(results) == 5 * len([p for p in source.parameters() if p.requires_grad])
    assert source.alias is source[0].weight and target.alias is target[0].weight
    assert all(
        torch.equal(value, source.state_dict()[name]) for name, value in before.items()
    )
    _METRICS.extend(
        dict(
            name=name,
            dtype=str(dtype),
            worst_l2=m.worst_l2,
            reference_norm=m.reference_norm,
        )
        for name, m in results.items()
    )
