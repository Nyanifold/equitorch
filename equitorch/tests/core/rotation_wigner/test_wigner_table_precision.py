"""Analytic Wigner tables retain their mathematical precision across moves.

Quaternion coordinates parameterize rotations. Output matrix entries carry both
representation indices. Table constants have no learned coordinates. Input
gradient/HVP comparisons retain the full quaternion-coordinate Frobenius axes.
Fresh high-precision construction is the dtype-move regression oracle. Actual
Source frame/parameter comparisons are independently tested by EV3 integration.
"""

import copy

import pytest
import torch

from equitorch.core.wigner_d import WignerD
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.contract
@pytest.mark.parametrize("degree", [2, 4])
@pytest.mark.parametrize("evaluation", ["cartesian", "polar"])
def test_analytic_tables_move_reload_and_three_input_hvps(
    degree, evaluation, dtype, device
):
    reference = WignerD(degree, polynomial_evaluation=evaluation).to(
        device=device, dtype=dtype
    )
    moved = copy.deepcopy(reference).float().to(dtype=dtype)
    restored = copy.deepcopy(moved)
    restored.load_state_dict(reference.state_dict())
    q = torch.tensor(
        [[0.8, 0.2, -0.3, 0.4], [0.6, -0.4, 0.5, 0.3]], dtype=dtype, device=device
    ).requires_grad_(True)
    expected = reference(q)
    for module in (moved, restored):
        observed = module(q)
        _compare(
            expected,
            observed,
            "Wigner mathematical table move",
            representation_axes=(-1,),
        )
        probe = torch.arange(expected.shape[-1], dtype=dtype, device=device).sin()
        ga, gb = [
            torch.autograd.grad((value * probe).sum().sin(), q, create_graph=True)[0]
            for value in (expected, observed)
        ]
        _compare(ga, gb, "Wigner table input gradient", representation_axes=(-1,))
        for _ in range(3):
            direction = torch.randn_like(q)
            ha, hb = [
                torch.autograd.grad((gradient * direction).sum(), q, retain_graph=True)[
                    0
                ]
                for gradient in (ga, gb)
            ]
            _compare(
                ha, hb, "Wigner table input HVP", second=True, representation_axes=(-1,)
            )
