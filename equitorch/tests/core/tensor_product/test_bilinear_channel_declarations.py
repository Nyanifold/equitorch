"""Actual bilinear gates and declared C/base-copy factorization contracts.

O(3) acts on m; scalar gates/copy/channel/focus/parameters are invariant.
Feature gradients/HVPs use that action for invariant losses; fixed covectors
in actual-source comparisons share the same basis. Source storage and gate
copy permutations are explicit. Errors retain representation L2/Frobenius.
"""

import importlib
import pytest
import torch

from equitorch import Irreps, ChanneledIrreps, SO2RealIrreps
from equitorch.irreps import IrrepsOrderPlan
from equitorch.nn import BilinearGatedProduct
from equitorch.convert.models.ggnn_v2 import _nonlinear
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils.ggnn import import_reference_equflash_v2
from equitorch.tests.utils.allegro import default_dtype
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


def _indices(source, target, overrides, device):
    lookup = {
        coord: i
        for i, coord in enumerate(
            IrrepsOrderPlan(source, storage="ir_mul").source_coordinates
        )
    }
    coords = IrrepsOrderPlan(list(target), storage="ir_mul").source_coordinates
    return torch.tensor(
        [
            lookup[(degree, p, m, overrides.get(str(ir), tuple(range(mu)))[c])]
            for mu, ir in target
            for degree, p, m, c in coords
            if (degree, p) == (ir.l, ir.p)
        ],
        device=device,
    )


@pytest.mark.contract
@pytest.mark.parametrize("C", [1, 3, 6])
def test_actual_bilinear_alternative_declarations(C, dtype, device):
    import_reference_equflash_v2()
    torch.manual_seed(512)
    with default_dtype(dtype):
        source = (
            importlib.import_module("GGNN.model.EquFlashV2.nn.nonlinears")
            .BiLinearGate("6x0e+6x1o+6x2e")
            .to(device)
        )
        target = BilinearGatedProduct(
            ChanneledIrreps(
                Irreps([(6 // C, ir) for _, ir in Irreps("1x0e+1x1o+1x2e")]), C
            ),
            storage="flat",
        ).to(device)
    assert target.C == C
    start = target.num_gates + 6
    assert target.scalar_slice == (target.num_gates, start)
    assert target.feature_slices == ((start, start + 36, 3, 6), (start + 36, start + 96, 5, 6))
    before, after = _nonlinear(source, target)
    i = _indices(list(source.irreps_in), target.irreps_in, before, device)
    o = _indices(list(source.irreps_out), target.irreps_out, after, device)
    x = (
        torch.randn(4, source.irreps_in.dim, dtype=dtype, device=device) * 0.2
    ).requires_grad_()
    a, b = source(x).index_select(-1, o), target(x.index_select(-1, i))

    def compare(u, v, name, second=False):
        _compare(
            u.reshape(4, -1, C),
            v.reshape(4, -1, C),
            name,
            second=second,
            representation_axes=(-2,),
        )

    compare(a, b, "actual bilinear declared C")
    probe = torch.randn_like(a)

    def loss(y):
        return ((y * probe).sum() / 10).sin() + 0.03 * y.square().sum()

    ga = torch.autograd.grad(loss(a), x, create_graph=True)[0]
    gb = torch.autograd.grad(loss(b), x, create_graph=True)[0]
    compare(ga, gb, "actual bilinear declaration gradient")
    for _ in range(3):
        tangent = torch.randn_like(x) * 0.1
        ha = torch.autograd.grad((ga * tangent).sum(), x, retain_graph=True)[0]
        hb = torch.autograd.grad((gb * tangent).sum(), x, retain_graph=True)[0]
        compare(ha, hb, "actual bilinear declaration 3HVP", True)


@pytest.mark.contract
def test_bilinear_declared_flat_and_focus_contract(dtype, device):
    torch.manual_seed(501)
    spec = ChanneledIrreps(Irreps("2x0e+2x1o+2x2e"), 3)
    a = BilinearGatedProduct(spec).to(dtype=dtype, device=device)
    b = BilinearGatedProduct(spec, storage="flat").to(dtype=dtype, device=device)
    x = torch.randn(4, 2, a.input_view.layout.dim, 3, dtype=dtype, device=device) * 0.1
    _compare(
        a(x),
        b(x.flatten(-2)).reshape_as(a(x)),
        "bilinear declared/flat",
        representation_axes=(-2,),
    )
    changed = x.clone()
    changed[:, 1] += 0.2
    _compare(
        a(x)[:, 0],
        a(changed)[:, 0],
        "bilinear independent focus",
        representation_axes=(-2,),
    )
    with pytest.raises(ValueError):
        a(x.flatten(-2))
    with pytest.raises(ValueError):
        b(x)


@pytest.mark.contract
@pytest.mark.parametrize("kind", [Irreps, SO2RealIrreps])
def test_actual_multiplicity_view_declares_channels(kind):
    actual = kind("6x0+3x1")
    result = ChanneledIrreps.from_actual(actual, 3)
    assert result.irreps == kind("2x0+1x1") and result.num_channels == 3
    for C in [True, 0, -1, 2, 2.0]:
        with pytest.raises(ValueError):
            ChanneledIrreps.from_actual(actual, C)


@pytest.mark.contract
def test_bilinear_plain_has_one_channel_and_rejects_guessed_storage():
    plain = BilinearGatedProduct(Irreps("2x0e+2x1o"))
    assert plain.C == 1 and plain.target_irreps == Irreps("2x0e+2x1o")
    with pytest.raises(ValueError, match="storage"):
        BilinearGatedProduct(Irreps("1x0e"), storage="auto")
