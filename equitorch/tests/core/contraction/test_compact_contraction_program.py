"""Dense-basis execution versus the scalar-expanded mathematical descriptor.

Features/outputs and input derivatives carry the declared O(3) representations;
weight coordinates are invariant. Covectors are transported by the dual action
when discussing physical invariance. These AD comparisons hold the same scalar
objective in identical coordinates, using representation L2, not componentwise
absolute errors. Leading batch/focus axes and channels are independent.
"""

from unittest.mock import patch
import pytest
import torch

from equitorch import Irreps, SymmetricContraction
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.contract
@pytest.mark.parametrize("mode", ["per_irrep", "joint", "recursive"])
def test_compact_execution_mixed_degrees_copies_and_input_order(mode, dtype, device):
    import cuequivariance_torch as cuet
    from equitorch.tests.utils.mace import default_dtype

    torch.manual_seed(372)
    first = Irreps("2x0e+1x1o+1x2e")
    last = Irreps("2x0e+1x0o+2x1o+1x2e")
    with default_dtype(dtype):
        core = SymmetricContraction(
            (first, 2),
            last,
            {"0e": 0, "0o": 3, "1o": 2, "2e": 3},
            internal_weights=False,
            basis_order=[(2, 1), (0, 1), (1, -1)],
            basis_mode=mode,
        ).to(device)
    scalar = cuet.SegmentedPolynomial(
        core.plan.build_polynomial(), method="naive", math_dtype=dtype
    ).to(device)
    x = (
        torch.randn(2, 3, first.dim, 2, dtype=dtype, device=device) * 0.3
    ).requires_grad_(True)
    weight = (
        torch.randn(2, 1, core.weight_numel, dtype=dtype, device=device) * 0.2
    ).requires_grad_(True)
    a = core(x, weight)
    b = (
        scalar(
            [
                weight.expand(2, 3, core.weight_numel).reshape(6, core.weight_numel),
                x.index_select(-2, core.input_permutation).reshape(6, first.dim * 2),
            ]
        )[0]
        .reshape(2, 3, last.dim, 2)
        .index_select(-2, core.output_permutation)
    )
    _compare(b, a, "compact mixed-degree output", representation_axes=(-2,))
    probe = torch.randn_like(a)

    def loss(value):
        return 0.2 * (value * probe).sum().sin() + value.square().sum()

    ga = torch.autograd.grad(loss(a), (x, weight), create_graph=True)
    gb = torch.autograd.grad(loss(b), (x, weight), create_graph=True)
    for label, left, right, axes in zip(("feature", "weight"), ga, gb, ((-2,), (-1,))):
        _compare(
            right, left, "compact " + label + " gradient", representation_axes=axes
        )
    for _ in range(3):
        dx, dw = torch.randn_like(x), torch.randn_like(weight)
        ha = torch.autograd.grad(
            (ga[0] * dx).sum() + (ga[1] * dw).sum(), (x, weight), retain_graph=True
        )
        hb = torch.autograd.grad(
            (gb[0] * dx).sum() + (gb[1] * dw).sum(), (x, weight), retain_graph=True
        )
        assert ha[0].norm() > 0.01 and ha[1].norm() > 0.01
        for label, left, right, axes in zip(
            ("feature", "weight"), ha, hb, ((-2,), (-1,))
        ):
            _compare(
                right,
                left,
                "compact " + label + " HVP",
                second=True,
                representation_axes=axes,
            )


@pytest.mark.contract
def test_compact_program_graph_size_rng_and_construction_boundary():
    torch.manual_seed(51)
    state = torch.get_rng_state().clone()
    core = SymmetricContraction(
        (Irreps("1x0e+1x1o+1x2e"), 32),
        Irreps("1x0e+1x1o+1x2e"),
        3,
        internal_weights=False,
    )
    assert torch.equal(state, torch.get_rng_state())
    count = sum(
        len(list(program.graph.nodes)) for program in core.execution.operation.programs
    )
    # This formerly produced >30k FX nodes before differentiation for this
    # actual MACE profile. Budget the public regression, not an exact graph form.
    assert count < 128
    x = torch.randn(3, 9, 32)
    w = torch.randn(3, core.weight_numel)
    with (
        patch(
            "equitorch.core._contraction_program._program",
            side_effect=AssertionError("forward path planning"),
        ),
        patch.object(
            core.plan, "basis", side_effect=AssertionError("forward basis construction")
        ),
    ):
        assert core(x, w).shape == (3, 9, 32)


@pytest.mark.contract
def test_degree_zero_and_linear_weight_hessian_have_materialized_zeros(dtype, device):
    from equitorch.tests.utils.mace import default_dtype

    with default_dtype(dtype):
        core = SymmetricContraction(
            (Irreps("1x0e+1x1o"), 2),
            Irreps("1x0e+1x1o"),
            {"0e": 0, "1o": 3},
            internal_weights=False,
        ).to(device)
    x = torch.randn(3, 4, 2, dtype=dtype, device=device, requires_grad=True)
    weight = torch.randn(
        3, core.weight_numel, dtype=dtype, device=device, requires_grad=True
    )
    covector = torch.randn(3, 4, 2, dtype=dtype, device=device)
    value = (core(x, weight) * covector).sum()
    g = torch.autograd.grad(value, weight, create_graph=True)[0]
    h = torch.autograd.grad((g * torch.randn_like(g)).sum(), weight)[0]
    assert torch.equal(h, torch.zeros_like(h))
    assert torch.isfinite(h).all()
