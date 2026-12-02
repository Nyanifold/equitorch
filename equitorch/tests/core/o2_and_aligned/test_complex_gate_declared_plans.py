"""Complex SO(2) gates keep declared copy/channel axes through helper calls.

Scalar pairs are invariant complex coefficients. Nonzero-frequency feature
pairs carry their SO(2) action. Copies, channels and leading sample/focus axes
remain independent. Invariant objectives give dual input gradients/HVPs.
The oracle uses native complex multiplication and explicit component ranges.
"""

import copy

import pytest
import torch

from equitorch import SO2RealGate, SO2RealIrreps, ChanneledIrreps
from equitorch.tests.utils.harness import _joint
from equitorch.tests.utils.metrics import _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.contract
@pytest.mark.parametrize("channels", [None, 1, 3])
def test_complex_gate_independent_complex_definition_joint_hvps(
    channels, dtype, device
):
    base = SO2RealIrreps("4x0+3x1+2x2")
    spec = base if channels is None else ChanneledIrreps(base, channels)
    module = SO2RealGate(torch.sigmoid, spec, mode="complex").to(device)
    shape = (2, 3, 14) if channels is None else (2, 3, 14, channels)
    x = torch.randn(shape, dtype=dtype, device=device).transpose(0, 1)
    gate = torch.randn_like(x)

    def definition(values, coefficients):
        values = values.unsqueeze(-1) if channels is None else values
        coefficients = coefficients.unsqueeze(-1) if channels is None else coefficients
        coefficients = torch.sigmoid(coefficients)
        scalar_x = values[..., :4, :].unflatten(-2, (2, 2))
        scalar_g = coefficients[..., :4, :].unflatten(-2, (2, 2))
        scalar = torch.complex(
            scalar_x.select(-2, 0), scalar_x.select(-2, 1)
        ) * torch.complex(scalar_g.select(-2, 0), scalar_g.select(-2, 1))
        first = torch.complex(
            values[..., 4:7, :], values[..., 7:10, :]
        ) * torch.complex(coefficients[..., 4:7, :], coefficients[..., 7:10, :])
        second = torch.complex(
            values[..., 10:12, :], values[..., 12:14, :]
        ) * torch.complex(coefficients[..., 10:12, :], coefficients[..., 12:14, :])
        result = torch.cat(
            (
                torch.stack((scalar.real, scalar.imag), -2).flatten(-3, -2),
                torch.cat((first.real, first.imag), -2),
                torch.cat((second.real, second.imag), -2),
            ),
            -2,
        )
        return result.squeeze(-1) if channels is None else result

    feature_axis = (-1,) if channels is None else (-2,)
    _joint(
        module,
        definition,
        (x, gate),
        feature_axis,
        (feature_axis, tuple(range(gate.ndim))),
        "complex gate constructor plan",
    )
    clone = copy.deepcopy(module)
    clone.load_state_dict(module.state_dict())
    assert torch.equal(clone(x, gate), module(x, gate))
    assert module(x[:0], gate[:0]).shape == x[:0].shape
