"""Spherical messages use declared global/local, focus and channel axes.

Nodes carry full SO(3) components, local coefficients carry SO(2), and radial
features are invariant. Focus, channels and parameters do not transform.
Input covectors/HVPs follow the dual component action for invariant losses.
Comparisons retain representation L2 and full parameter Frobenius. Existing
actual SeZM module/descriptor tests supply source and group-action evidence.
"""

import copy

import pytest
import torch
from torch import nn

from equitorch import ChanneledIrreps, SphericalLayout
from equitorch.nn import (
    DegreeChannelLinear,
    FocusSO2Linear,
    RadialDegreeMixing,
    SphericalMessagePassing,
)
from equitorch.convert.base.verification import compare_tensor
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


def _message(*, shared_projection=False, invalid=None, output_channels=3):
    local = SphericalLayout(2, 1, order="m_negative")
    full = SphericalLayout(2, 2)
    focus = None if shared_projection else 1
    incoming = DegreeChannelLinear(full, 3, 4, num_focus=focus)
    outgoing = DegreeChannelLinear(full, 4, output_channels, num_focus=focus)
    if invalid == "input_channels":
        incoming = DegreeChannelLinear(full, 3, 6, num_focus=focus)
    elif invalid == "output_channels":
        outgoing = DegreeChannelLinear(full, 6, output_channels, num_focus=focus)
    elif invalid == "focus":
        incoming = DegreeChannelLinear(full, 3, 4, num_focus=2)
    elif invalid == "order":
        incoming = DegreeChannelLinear(
            SphericalLayout(2, 2, order="m_negative"), 3, 4, num_focus=focus
        )
    elif invalid == "truncation":
        outgoing = DegreeChannelLinear(local, 4, 3, num_focus=focus)
    elif invalid == "copies":
        local = SphericalLayout(2, 1, order="m_negative", multiplicities=(2, 1, 1))
    spec = ChanneledIrreps(local.so2_irreps, 2)
    return SphericalMessagePassing(
        local,
        incoming,
        outgoing,
        [FocusSO2Linear(spec, spec, 2)],
        [nn.Identity()],
        [nn.Identity()],
        radial_projection=nn.Linear(3, 4, bias=False),
    )


@pytest.mark.contract
@pytest.mark.parametrize(
    "invalid",
    ["input_channels", "output_channels", "focus", "order", "truncation", "copies"],
)
def test_message_rejects_incompatible_projection_plans(invalid):
    with pytest.raises(ValueError, match="projection layouts"):
        _message(invalid=invalid)


@pytest.mark.contract
@pytest.mark.compile
@pytest.mark.parametrize("shared_projection", [False, True])
def test_message_fixed_node_axes_empty_reload_and_compiled_ad(
    shared_projection, dtype, device
):
    torch.manual_seed(130)
    model = _message(shared_projection=shared_projection).to(device=device, dtype=dtype)
    assert (model.node_dim, model.node_channels) == (9, 3)
    index = torch.tensor([[0, 1, 2, 1], [1, 2, 0, 0]], device=device)
    rotation = torch.eye(9, device=device, dtype=dtype).expand(4, 9, 9)
    options = dict(
        envelope=torch.ones(4, 1, device=device, dtype=dtype),
        inverse_degree=torch.ones(3, 1, 1, device=device, dtype=dtype),
    )
    x = torch.randn(3, 9, 3, device=device, dtype=dtype, requires_grad=True)
    radial = torch.randn(4, 3, 3, device=device, dtype=dtype, requires_grad=True)
    expected = model(x, radial, index, rotation, **options)
    actual = torch.compile(model, fullgraph=True)(x, radial, index, rotation, **options)
    budget = (
        dict(atol=1e-9, rtol=1e-8)
        if dtype == torch.float64
        else dict(atol=3e-5, rtol=3e-4)
    )
    compare_tensor(actual, expected, representation_axes=(-2,), **budget)
    params = tuple(model.parameters())
    ga = torch.autograd.grad(actual.square().sum(), (x, radial, *params))
    gb = torch.autograd.grad(expected.square().sum(), (x, radial, *params))
    compare_tensor(ga[0], gb[0], representation_axes=(-2,), **budget)
    for a, b in zip(ga[1:], gb[1:]):
        compare_tensor(a.flatten(), b.flatten(), representation_axes=(-1,), **budget)
    clone = copy.deepcopy(model)
    clone.load_state_dict(model.state_dict())
    assert torch.equal(clone(x, radial, index, rotation, **options), expected)
    empty = model(
        x,
        radial[:0],
        index[:, :0],
        rotation[:0],
        envelope=options["envelope"][:0],
        inverse_degree=options["inverse_degree"],
    )
    assert empty.shape == x.shape and torch.count_nonzero(empty) == 0
    with pytest.raises(ValueError, match="node coefficient/channel"):
        model(x[..., :2], radial, index, rotation, **options)
    with pytest.raises(ValueError, match="node coefficient/channel"):
        model(x.unsqueeze(0), radial, index, rotation, **options)
    with pytest.raises(ValueError, match="geometry/layout"):
        model(x, radial, index, rotation, rotation_inverse=rotation[:1], **options)


@pytest.mark.contract
@pytest.mark.parametrize("channels", [True, 0, -1, 1.5])
def test_radial_channels_rejected_before_rng_initialization(channels):
    state = torch.random.get_rng_state().clone()
    with pytest.raises(ValueError, match="positive integer"):
        RadialDegreeMixing(SphericalLayout(3, 2, order="m_negative"), channels)
    assert torch.equal(state, torch.random.get_rng_state())


@pytest.mark.contract
def test_message_output_channels_are_declared_independently(dtype, device):
    model = _message(output_channels=2).to(device=device, dtype=dtype)
    x = torch.randn(3, 9, 3, device=device, dtype=dtype)
    radial = torch.randn(2, 3, 3, device=device, dtype=dtype)
    index = torch.tensor([[0, 1], [1, 2]], device=device)
    rotation = torch.eye(9, device=device, dtype=dtype).expand(2, 9, 9)
    output = model(
        x,
        radial,
        index,
        rotation,
        envelope=torch.ones(2, 1, device=device, dtype=dtype),
        inverse_degree=torch.ones(3, 1, 1, device=device, dtype=dtype),
    )
    assert output.shape == (3, 9, 2)


@pytest.mark.contract
@pytest.mark.parametrize("degree,order", [(0, 0), (3, 0), (3, 2), (3, 3)])
def test_radial_kernel_slices_reuse_linear_weight_plan(degree, order):
    model = RadialDegreeMixing(SphericalLayout(degree, order, order="m_negative"), 3)
    assert model.kernel_blocks == tuple(
        (*model.linear.weight_offsets[m], *shape)
        for m, shape in model.linear.weight_shapes.items()
    )
    assert model.kernel_blocks[0][0] == 0
    assert model.kernel_blocks[-1][1] == model.kernel_size == model.linear.weight_numel
    assert all(
        first[1] == second[0]
        for first, second in zip(model.kernel_blocks, model.kernel_blocks[1:])
    )
