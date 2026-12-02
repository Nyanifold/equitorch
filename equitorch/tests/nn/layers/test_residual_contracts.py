"""Residual presence is mathematical configuration, independent of weight shape.

Energy and parameter coordinates are invariant; Cartesian forces, position
gradients and HVPs transform as vectors. Source/native verification uses the
common required-output protocol and exact source parameter pullback. No source
forward is replaced, and a state-only match cannot prove the residual branch.
"""

import copy

import pytest
import torch

from equitorch.convert import ConversionError
from equitorch.convert.models.nequip import convert_weights, verify_conversion
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.tests.utils.metrics import _record_metrics, _METRICS  # noqa: F401
from equitorch.tests.utils import symmetry, nequip as utils

dtype, device = symmetry.dtype, symmetry.device


def _cfg(residual, self_connection=True):
    cfg = utils.default_cfg(
        type_names=["H", "C", "O"],
        num_features=2,
        num_layers=3,
        num_bessels=3,
        radial_mlp_width=3,
        convnet_sc=self_connection,
    )
    cfg.update(
        convnet_resnet=residual,
        feature_irreps_hidden=["2x0e+2x1o", "2x0e+2x1o", "2x0e"],
    )
    return cfg


@pytest.mark.contract
@pytest.mark.parametrize("residual", [False, True])
@pytest.mark.parametrize("self_connection", [False, True])
def test_actual_nequip_residual_and_self_connection_network(
    residual, self_connection, dtype, device
):
    torch.manual_seed(374)
    cfg = _cfg(residual, self_connection)
    with utils.default_dtype(dtype):
        source = utils.build_reference_model(cfg).to(device)
        target = utils.build_eqt_model(cfg).to(device)
    source_flags = [
        (name, m.resnet) for name, m in source.named_modules() if hasattr(m, "resnet")
    ]
    target_flags = [
        (name, m.resnet) for name, m in target.named_modules() if hasattr(m, "resnet")
    ]
    assert source_flags == target_flags
    assert [v for _, v in target_flags] == [False, residual, False]
    report = convert_weights(source, target)
    frame = dict(
        pos=torch.tensor(
            [[0.1, -0.2, 0.3], [0.8, 0.2, -0.1], [-0.3, 0.9, 0.4]],
            dtype=dtype,
            device=device,
        ),
        atomic_numbers=torch.tensor([1, 6, 8], device=device),
    )
    data = utils.fixture_data(frame, cfg, dtype)

    def objective(model, position):
        inputs = dict(data, pos=position)
        inputs.pop("edge_vectors", None)
        inputs.pop("edge_lengths", None)
        energy = model.model.func(inputs)["total_energy"]
        return energy.sum().sin() + 0.03 * energy.square().sum()

    parameter_check = parameter_gradient_check(
        report,
        source,
        target,
        variable=data["pos"],
        reference_objective=objective,
        target_objective=objective,
        parameter_hvp_projections=3,
    )
    with utils.default_dtype(dtype):
        verified = verify_conversion(
            source, target, data, parameter_check=parameter_check
        )
    assert verified.fully_verified and not verified.not_checked
    _METRICS.extend(
        dict(
            name=k,
            dtype=str(dtype),
            worst_l2=v.worst_l2,
            reference_norm=v.reference_norm,
        )
        for k, v in verified.comparisons.items()
    )


@pytest.mark.contract
@pytest.mark.parametrize("source_residual", [False, True])
def test_residual_state_only_match_rejected_before_mutation(source_residual):
    with utils.default_dtype(torch.float64):
        source = utils.build_reference_model(_cfg(source_residual))
        target = utils.build_eqt_model(_cfg(not source_residual))
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ConversionError, match="residual branch") as caught:
        convert_weights(source, target)
    assert caught.value.report.unsupported
    assert all(torch.equal(v, target.state_dict()[k]) for k, v in before.items())
