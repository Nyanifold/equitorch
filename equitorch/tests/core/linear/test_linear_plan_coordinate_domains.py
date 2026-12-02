"""Dense conversion plans preserve independent parameter coordinates.

Weights are invariant coordinates. Feature blocks carry their declared O(3)
actions, while scalar attributes are even invariants. Duplicate/zero paths
have null parameter directions and cannot parameterize a fully independent
dense target. Rejection precedes state mutation for learned and frozen inputs.
"""

import pytest
import torch
from e3nn import o3

from equitorch import PerIrrepLinear, PerIrrepsBilinear
from equitorch.convert import ConversionError
from equitorch.convert.modules.linear import LinearConversionPlan, ScalarBilinearConversionPlan
from equitorch.convert.base.session import ConversionSession
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.contract
@pytest.mark.parametrize(
    "kind",
    [
        "linear_duplicate",
        "bilinear_duplicate",
        "bilinear_zero",
        "bilinear_multiplicity",
    ],
)
@pytest.mark.parametrize("frozen", [False, True])
def test_actual_equal_size_nonbijective_source_paths_rejected_atomically(
    kind, frozen, dtype, device
):
    if kind == "linear_duplicate":
        source = o3.Linear("1x0e+1x1o", "1x0e+1x1o", instructions=[(0, 0), (0, 0)])
        target = PerIrrepLinear("1x0e+1x1o", "1x0e+1x1o", bias=False)
        plan_type = LinearConversionPlan
    elif kind == "bilinear_duplicate":
        source = o3.TensorProduct(
            "1x0e+1x1o",
            "1x0e",
            "1x0e+1x1o",
            [(0, 0, 0, "uvw", True), (0, 0, 0, "uvw", True)],
        )
        target = PerIrrepsBilinear("1x0e+1x1o", "1x0e", "1x0e+1x1o", bias=False)
        plan_type = ScalarBilinearConversionPlan
    elif kind == "bilinear_zero":
        source = o3.TensorProduct("1x0e", "1x0e", "1x0e", [(0, 0, 0, "uvw", True, 0.0)])
        target = PerIrrepsBilinear("1x0e", "1x0e", "1x0e", bias=False)
        plan_type = ScalarBilinearConversionPlan
    else:
        source = o3.FullyConnectedTensorProduct("2x0e", "1x0e", "1x0e")
        target = PerIrrepsBilinear("1x0e", "2x0e", "1x0e", bias=False)
        plan_type = ScalarBilinearConversionPlan
    source = source.to(dtype=dtype, device=device).requires_grad_(not frozen)
    target = target.to(dtype=dtype, device=device).requires_grad_(not frozen)
    assert source.weight.numel() == target.weight_numel
    source_before = {name: value.clone() for name, value in source.state_dict().items()}
    target_before = {name: value.clone() for name, value in target.state_dict().items()}
    session = ConversionSession(source, target)
    with pytest.raises(
        ConversionError, match="independent coordinate|multiplicity"
    ) as caught:
        with session.planning():
            plan_type(source, target)
    assert caught.value.report is session.report
    assert session.report.unsupported
    for name, value in source.state_dict().items():
        assert torch.equal(value, source_before[name])
    for name, value in target.state_dict().items():
        assert torch.equal(value, target_before[name])
