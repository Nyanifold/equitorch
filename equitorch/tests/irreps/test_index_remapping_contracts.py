"""Declared storage for fixed SO(3)/SO(2)/Cartesian coefficient maps.

The group acts on representation components; base copies, channels and leading
axes are invariant. Cartesian conversion conjugates the l=1 action to xyz.
Restriction intertwines only the local SO(2) subgroup. Gradients and Hessians
carry the corresponding dual component indices. Numeric checks use component
L2 and worst-vector L2, including empty and independent leading batches.
"""

import copy

import pytest
import torch

from equitorch import ChanneledIrreps, FromEuc, Irreps, SO2ToSO3, SO3ToSO2, ToEuc
from equitorch.irreps import IrrepsLayout, SO2RealIrreps
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


def _definition(value, irreps):
    """Form SO(2) pairs and xyz blocks from named m/copy components."""
    prefix, channels = value.shape[:-2], value.shape[-1]
    blocks, start = [], 0
    cartesian = []
    for mu, ir in irreps:
        block = value[..., start : start + mu * ir.dim, :].reshape(
            *prefix, ir.dim, mu, channels
        )
        blocks.append((ir.l, block))
        cartesian.append(
            torch.stack(
                (block[..., 2, :, :], block[..., 0, :, :], block[..., 1, :, :]), -3
            ).flatten(-3, -2)
            if ir.l == 1
            else block.flatten(-3, -2)
        )
        start += mu * ir.dim
    pairs = []
    for m in range(irreps.lmax + 1):
        for signed_m in (0,) if m == 0 else (m, -m):
            pairs.append(
                torch.cat(
                    [
                        b[..., degree + signed_m, :, :]
                        for degree, b in blocks
                        if degree >= m
                    ],
                    -2,
                )
            )
    return torch.cat(pairs, -2), torch.cat(cartesian, -2)


def _assert_values(a, b, name, axis, *, second=False):
    if a.numel():
        _compare(a, b, name, representation_axes=(axis,), second=second)
    else:
        # Empty batches have a structural contract, no numerical error metric.
        assert a.shape == b.shape and a.dtype == b.dtype
        assert b.numel() == 0


@pytest.mark.contract
@pytest.mark.parametrize("group", ["so3", "o3"])
@pytest.mark.parametrize("channels", [None, 1, 3])
@pytest.mark.parametrize("prefix", [(), (2, 3), (0, 2)])
def test_declared_maps_definition_derivatives_and_state(
    group, channels, prefix, dtype, device
):
    torch.manual_seed(499)
    irreps = Irreps("2x0+2x1+1x2" if group == "so3" else "2x0e+2x1o+1x1e+1x2e")
    spec = irreps if channels is None else ChanneledIrreps(irreps, channels)
    restriction = SO3ToSO2(spec, mmax=2).to(device)
    spec2 = (
        restriction.so2_irreps
        if channels is None
        else ChanneledIrreps(restriction.so2_irreps, channels)
    )
    restoration = SO2ToSO3(spec2, spec).to(device)
    cart, spherical = ToEuc(spec).to(device), FromEuc(spec).to(device)
    shape = (
        (*prefix, irreps.dim) if channels is None else (*prefix, irreps.dim, channels)
    )
    x = torch.randn(shape, dtype=dtype, device=device, requires_grad=True)
    y, c = restriction(x), cart(x)
    expected_y, expected_c = _definition(
        x.unsqueeze(-1) if channels is None else x, irreps
    )
    if channels is None:
        expected_y, expected_c = expected_y.squeeze(-1), expected_c.squeeze(-1)
    axis = -1 if channels is None else -2
    for a, b in (
        (y, expected_y),
        (c, expected_c),
        (restoration(y), x),
        (spherical(c), x),
    ):
        _assert_values(a, b, "declared index definition", axis)
    probes = (torch.randn_like(y), torch.randn_like(c))

    def loss(a, b):
        return ((a * probes[0]).sum() + (b * probes[1]).sum()).sin() + 0.1 * (
            a.square().sum() + b.square().sum()
        )

    ga = torch.autograd.grad(loss(y, c), x, create_graph=True)[0]
    gb = torch.autograd.grad(loss(expected_y, expected_c), x, create_graph=True)[0]
    _assert_values(ga, gb, "declared index gradient", axis)
    for _ in range(3):
        direction = torch.randn_like(x)
        ha = torch.autograd.grad((ga * direction).sum(), x, retain_graph=True)[0]
        hb = torch.autograd.grad((gb * direction).sum(), x, retain_graph=True)[0]
        _assert_values(ha, hb, "declared index 3HVP", axis, second=True)
    for op in (restriction, restoration, cart, spherical):
        value = y if op is restoration else c if op is spherical else x
        clone = copy.deepcopy(op)
        clone.load_state_dict(op.state_dict())
        assert torch.equal(clone(value), op(value))
        assert not list(op.parameters())
        if channels is not None:
            with pytest.raises(ValueError, match="trailing shape"):
                op(value[..., 0])
            with pytest.raises(ValueError, match="trailing shape"):
                op(value[..., :0])
        else:
            with pytest.raises(ValueError, match="trailing shape"):
                op(value.unsqueeze(-1))


@pytest.mark.contract
def test_constructor_storage_and_group_contracts():
    ir3, ir2 = Irreps("2x0+1x1"), SO2RealIrreps("3x0+1x1")
    # A tuple string is parsed using the explicitly requested group, also for SO2.
    assert IrrepsLayout(("3x0+1x1", 2), group=SO2RealIrreps).irreps == ir2
    for constructor, a, b in ((SO3ToSO2, ir3, ir2), (SO2ToSO3, ir2, ir3)):
        with pytest.raises(ValueError, match="storage"):
            constructor(a, ChanneledIrreps(b, 1))
        with pytest.raises(ValueError, match="storage"):
            constructor(ChanneledIrreps(a, 1), b)
        for invalid in (True, 1.5, -1):
            with pytest.raises(ValueError, match="nonnegative integer"):
                constructor(a, b, mmax=invalid)
    for op in (ToEuc, FromEuc):
        with pytest.raises(TypeError, match="Irreps"):
            op(ir2)
    with pytest.raises(TypeError, match="expected ChanneledIrreps"):
        IrrepsLayout((ir3, 1, 2))


@pytest.mark.contract
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.parametrize("channels", [None, 1, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_index_maps_default_cuda_fullgraph(channels, dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    irreps = Irreps("2x0e+2x1o+1x2e")
    spec = irreps if channels is None else ChanneledIrreps(irreps, channels)
    restriction = SO3ToSO2(spec, mmax=2).cuda()
    spec2 = (
        restriction.so2_irreps
        if channels is None
        else ChanneledIrreps(restriction.so2_irreps, channels)
    )
    restoration = SO2ToSO3(spec2, spec).cuda()
    cart, spherical = ToEuc(spec).cuda(), FromEuc(spec).cuda()

    def run(x):
        y, c = restriction(x), cart(x)
        return y, c, restoration(y), spherical(c)

    shape = (2, 3, irreps.dim) if channels is None else (2, 3, irreps.dim, channels)
    x = torch.randn(shape, dtype=dtype, device="cuda", requires_grad=True)
    a, b = run(x), torch.compile(run, fullgraph=True)(x)
    probes = tuple(torch.randn_like(v) for v in a)
    axis = -1 if channels is None else -2
    for u, v in zip(a, b):
        _compare(u, v, "index compiled output", representation_axes=(axis,))
    ga, gb = [
        torch.autograd.grad(sum((v * p).sum().sin() for v, p in zip(out, probes)), x)[0]
        for out in (a, b)
    ]
    _compare(ga, gb, "index compiled gradient", representation_axes=(axis,))
