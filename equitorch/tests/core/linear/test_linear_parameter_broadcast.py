"""External linear parameters broadcast on independent sample/focus axes.

SO(3) features carry real magnetic components and SO(2) features carry
cos/sin components. Copies, channels, weights and trivial scalar biases are
invariant. Joint input/parameter gradients and three HVPs use representation
L2 for features and full Frobenius coordinates for all parameters. Independent
matrix and native complex definitions supply the mathematical oracle.
"""

import pytest
import torch

from equitorch import ChanneledIrreps, Irreps, PerIrrepLinear, SO2Linear, SO2RealIrreps
from equitorch.tests.utils.harness import _joint
from equitorch.tests.utils.metrics import _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.contract
@pytest.mark.parametrize("so2", [False, True])
@pytest.mark.parametrize("channeled", [False, True])
def test_external_bias_broadcasts_all_blocks_compiled_joint_hvps(
    so2, channeled, dtype, device
):
    group, cls = (SO2RealIrreps, SO2Linear) if so2 else (Irreps, PerIrrepLinear)
    first, last = group("2x0+2x1"), group("3x0+1x1")
    c_in, c_out = (2, 3) if channeled else (1, 1)
    declaration_in = ChanneledIrreps(first, c_in) if channeled else first
    declaration_out = ChanneledIrreps(last, c_out) if channeled else last
    module = cls(declaration_in, declaration_out, internal_weights=False).to(device)
    explicit = channeled
    shape = (1, 4, first.dim, c_in) if explicit else (1, 4, first.dim * c_in)
    x = torch.randn(shape, dtype=dtype, device=device)
    weights = torch.randn(
        4, 1, module.weight_numel, dtype=dtype, device=device
    ).transpose(0, 1)
    bias = torch.randn(3, 1, module.bias_numel, dtype=dtype, device=device)
    scalar_size = 3 * c_out * 2 * c_in

    def actual(values, parameters, offsets):
        storage = values.flatten(-2) if channeled and not so2 else values
        output = module(storage, parameters, offsets)
        return (
            output.unflatten(-1, (last.dim, c_out)) if channeled and not so2 else output
        )

    def definition(values, parameters, offsets):
        flat = values.flatten(-2) if explicit else values
        scalar_weight = parameters[..., :scalar_size].unflatten(
            -1, (3 * c_out, 2 * c_in)
        )
        scalar = (
            torch.einsum("...i,...oi->...o", flat[..., : 2 * c_in], scalar_weight)
            + offsets
        )
        vector_weight = parameters[..., scalar_size:].unflatten(
            -1, ((2 if so2 else 1) * c_out, 2 * c_in)
        )
        if so2:
            features = flat[..., 2 * c_in :].unflatten(-1, (2, 2 * c_in))
            complex_x = torch.complex(features[..., 0, :], features[..., 1, :])
            complex_weight = torch.complex(
                vector_weight[..., :c_out, :], vector_weight[..., c_out:, :]
            )
            vector = torch.einsum("...i,...oi->...o", complex_x, complex_weight)
            vector = torch.cat((vector.real, vector.imag), -1)
        else:
            features = flat[..., 2 * c_in :].unflatten(-1, (3, 2 * c_in))
            vector = torch.einsum(
                "...mi,...oi->...mo", features, vector_weight
            ).flatten(-2)
        batch_shape = torch.broadcast_shapes(scalar.shape[:-1], vector.shape[:-1])
        output = torch.cat(
            (
                scalar.expand(*batch_shape, scalar.shape[-1]),
                vector.expand(*batch_shape, vector.shape[-1]),
            ),
            -1,
        )
        return output.unflatten(-1, (last.dim, c_out)) if explicit else output

    feature_axes = (-2,) if explicit else (-1,)
    _joint(
        actual,
        definition,
        (x, weights, bias),
        feature_axes,
        (feature_axes, tuple(range(weights.ndim)), tuple(range(bias.ndim))),
        "linear independent parameter batch axes",
    )
    assert actual(x, weights, bias).shape[:2] == (3, 4)
    assert actual(x[:, :0], weights[:, :0], bias).shape[:2] == (3, 0)


@pytest.mark.contract
@pytest.mark.parametrize("so2", [False, True])
def test_empty_output_keeps_external_weight_batch_axes(so2, dtype, device):
    group, cls = (SO2RealIrreps, SO2Linear) if so2 else (Irreps, PerIrrepLinear)
    model = cls(group("2x0"), group([]), internal_weights=False).to(device)
    x = torch.randn(1, 4, 2, dtype=dtype, device=device)
    weight = torch.empty(3, 1, 0, dtype=dtype, device=device)
    assert model(x, weight).shape == (3, 4, 0)
    assert model(x[:, :0], weight).shape == (3, 0, 0)


@pytest.mark.contract
@pytest.mark.parametrize("so2", [False, True])
def test_parameter_batch_axes_must_broadcast(so2):
    group, cls = (SO2RealIrreps, SO2Linear) if so2 else (Irreps, PerIrrepLinear)
    model = cls(group("2x0+1x1"), group("2x0+1x1"))
    with pytest.raises(RuntimeError):
        model(torch.randn(2, model.input_layout.dim), bias=torch.randn(3, 2))
