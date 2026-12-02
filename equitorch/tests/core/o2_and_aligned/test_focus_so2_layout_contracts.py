"""Focus SO(2) storage is explicitly coefficient/focus/channel ordered.

SO(2) acts on the real pair axis, independently of focus and channels. Matrix
parameters are intertwiner coordinates. C1 keeps its declared final axis.
Invalid plain representations are rejected before parameter initialization.
"""

import pytest
import torch

from equitorch import ChanneledIrreps, SO2RealIrreps
from equitorch.nn import FocusSO2Linear
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.contract
@pytest.mark.parametrize("plain_input", [False, True])
def test_focus_rejects_plain_storage_before_random_initialization(plain_input):
    irreps = SO2RealIrreps("1x0+2x1")
    explicit = ChanneledIrreps(irreps, 1)
    first, second = (irreps, explicit) if plain_input else (explicit, irreps)
    before = torch.random.get_rng_state().clone()
    with pytest.raises(TypeError, match="explicit channel"):
        FocusSO2Linear(first, second, 2)
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.contract
@pytest.mark.parametrize("channels", [1, 3])
def test_focus_keeps_declared_c_one_and_general_channels(channels, dtype, device):
    irreps = SO2RealIrreps("1x0+2x1")
    model = FocusSO2Linear(
        ChanneledIrreps(irreps, channels),
        ChanneledIrreps(irreps, 2),
        2,
        dtype=dtype,
    ).to(device)
    x = torch.randn(
        4, irreps.dim, 2, channels, dtype=dtype, device=device, requires_grad=True
    )
    output = model(x)
    assert output.shape == (4, irreps.dim, 2, 2)
    gradients = torch.autograd.grad(
        output.square().sum(), (x, *model.parameters()), create_graph=True
    )
    assert all(torch.isfinite(value).all() for value in gradients)
    direction = torch.randn_like(x)
    hvp = torch.autograd.grad((gradients[0] * direction).sum(), x)[0]
    assert hvp.shape == x.shape and torch.isfinite(hvp).all()


@pytest.mark.contract
@pytest.mark.parametrize("empty_input", [False, True])
def test_focus_empty_output_has_declared_axes_and_zero_hvp(empty_input, dtype, device):
    incoming = SO2RealIrreps([]) if empty_input else SO2RealIrreps("1x0+2x1")
    model = FocusSO2Linear(
        ChanneledIrreps(incoming, 1),
        ChanneledIrreps(SO2RealIrreps([]), 3),
        2,
        dtype=dtype,
    ).to(device)
    for rows in (0, 4):
        x = torch.full(
            (rows, incoming.dim, 2, 1),
            1e20,
            dtype=dtype,
            device=device,
            requires_grad=True,
        )
        output = model(x)
        assert output.shape == (rows, 0, 2, 3)
        gradient = torch.autograd.grad(output.sum(), x, create_graph=True)[0]
        hvp = torch.autograd.grad((gradient * torch.ones_like(x)).sum(), x)[0]
        assert gradient.shape == hvp.shape == x.shape
        assert torch.equal(gradient, torch.zeros_like(x))
        assert torch.equal(hvp, torch.zeros_like(x))
    assert tuple(model.parameters()) == ()


@pytest.mark.contract
@pytest.mark.compile
def test_focus_empty_output_compiled_joint_ad(dtype, device):
    incoming = SO2RealIrreps("1x0+2x1")
    model = FocusSO2Linear(
        ChanneledIrreps(incoming, 1), ChanneledIrreps(SO2RealIrreps([]), 3), 2
    ).to(dtype=dtype, device=device)
    x = torch.randn(4, incoming.dim, 2, 1, dtype=dtype, device=device)

    def bundle(value, direction):
        return torch.func.jvp(
            torch.func.grad(lambda a: model(a).sum()), (value,), (direction,)
        )

    observed = torch.compile(bundle, fullgraph=True)(x, torch.ones_like(x))
    assert all(
        value.shape == x.shape and torch.count_nonzero(value) == 0 for value in observed
    )
