"""Shared selection/reduction must retain compiled tangent and mixed terms.

Routing acts on spherical components, with copies/channels/focus independent.
Wigner outputs carry two coefficient axes; quaternion derivatives are geometry
chart coordinates rather than Cartesian polar vectors. Integer routing plans
are invariant and fixed. Errors retain full component or quaternion L2 axes.
Dense route definitions and eager index_select are mathematical test oracles;
actual framework/SH comparisons are in the separate rotation/routing suites.
"""

import pytest
import torch

from equitorch import Irrep, Irreps, ChanneledIrreps
from equitorch.irreps.routing import CopyRoute
from equitorch.nn.routing import IrrepsRoute
from equitorch.core._indexing import gather_axis
from equitorch.core.wigner_d import WignerD
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


def _check_bundle(actual, expected, x, axis, name):
    # Each case has a different fixed layout/function. Do not consume the
    # shared helper code object's eight-entry Dynamo specialization budget.
    torch._dynamo.reset()
    probe = torch.randn_like(expected(x))

    def loss(value):
        return (
            (value * probe).sum() * value.new_tensor(0.01)
        ).sin() + value.new_tensor(0.001) * value.square().sum()

    def bundle(value, tangent, function):
        gradient = torch.func.grad(lambda u: loss(function(u)))
        y, dy = torch.func.jvp(function, (value,), (tangent,))
        g, h = torch.func.jvp(gradient, (value,), (tangent,))
        return y, dy, g, h

    compiled = torch.compile(
        lambda value, tangent: bundle(value, tangent, actual),
        fullgraph=True,
        dynamic=False,
    )
    for _ in range(3):
        tangent = torch.randn_like(x)
        reference, observed = bundle(x, tangent, expected), compiled(x, tangent)
        for index, (a, b) in enumerate(zip(reference, observed)):
            if a.numel():
                _compare(
                    a,
                    b,
                    name + (" forward", " JVP", " gradient", " HVP")[index],
                    second=index == 3,
                    representation_axes=axis(index),
                )
            else:
                assert a.shape == b.shape and a.dtype == b.dtype
                assert a.device == b.device and b.numel() == 0


@pytest.mark.higher_ad
@pytest.mark.parametrize("dim", [0, 1, -1])
def test_shared_axis_gather_compiled_forward_ad(dim, dtype, device):
    x = torch.randn(3, 4, 5, dtype=dtype, device=device)
    for empty in (False, True):
        index = torch.tensor(
            [] if empty else [2, 0, 2], dtype=torch.int32, device=device
        )
        _check_bundle(
            lambda value: gather_axis(value, index, dim=dim),
            lambda value: value.index_select(dim, index),
            x,
            lambda _: (dim,),
            "shared gather",
        )


@pytest.mark.higher_ad
@pytest.mark.parametrize("channels", [None, 1, 3])
def test_copy_route_compiled_forward_ad_with_repeated_destinations(
    channels, dtype, device
):
    inputs, outputs = Irreps("2x0e+3x1o+1x2e"), Irreps("3x0e+2x1o+2x2e")
    routes = [
        CopyRoute(Irrep(0, 1), 0, 0, 0.5),
        CopyRoute(Irrep(0, 1), 1, 0, -1.3),
        CopyRoute(Irrep(1, -1), 2, 0, 2.0),
        CopyRoute(Irrep(1, -1), 0, 1),
        CopyRoute(Irrep(2, 1), 0, 1, -0.2),
    ]

    def spec(ir):
        return ir if channels is None else ChanneledIrreps(ir, channels)

    model = IrrepsRoute(spec(inputs), spec(outputs), routes).to(device)
    matrix = torch.zeros(outputs.dim, inputs.dim, dtype=dtype, device=device)
    for source, destination, scale in zip(
        model.plan.source_indices, model.plan.destination_indices, model.plan.scales
    ):
        matrix[destination, source] += scale
    shape = (2, 3, inputs.dim) if channels is None else (2, 3, inputs.dim, channels)
    x = torch.randn(shape, dtype=dtype, device=device)

    def definition(value):
        if channels is None:
            return torch.einsum("ij,...j->...i", matrix, value)
        return torch.einsum("ij,...jc->...ic", matrix, value)

    _check_bundle(
        model,
        definition,
        x,
        lambda _: (-1,) if channels is None else (-2,),
        "copy route",
    )


@pytest.mark.higher_ad
def test_cartesian_wigner_compiled_jvp_and_three_forward_over_reverse_hvps(
    dtype, device
):
    torch.manual_seed(808)
    model = WignerD(3).to(device)
    assert model.analytic_slices == {2: (0, 5), 3: (5, 12)}
    q = torch.tensor(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.3, -0.4, 0.5, 0.6]],
        dtype=dtype,
        device=device,
    )
    _check_bundle(model, model, q, lambda _: (-1,), "Cartesian Wigner")


@pytest.mark.higher_ad
@pytest.mark.parametrize("dim", [True, 3, -4, 0.5])
def test_axis_gather_rejects_invalid_axis(dim):
    with pytest.raises(ValueError, match="axis"):
        gather_axis(torch.randn(3, 4, 5), torch.tensor([0]), dim=dim)


@pytest.mark.higher_ad
@pytest.mark.parametrize("index", [torch.tensor([0.0]), torch.tensor([[0]])])
def test_axis_gather_rejects_invalid_index(index):
    with pytest.raises(ValueError, match="integer vector"):
        gather_axis(torch.randn(3, 4, 5), index, dim=0)
