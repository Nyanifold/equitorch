"""Independent base copies/channels and actual repeated source irrep blocks.

O(3) acts on coefficient m, while copies, channels, focus and weights remain
invariant. Gradients/HVPs retain that action. Source layouts are explicit
mul_ir/projected or ir_mul/joint, including repeated and unsorted blocks.
Parameter derivatives use the actual coordinate pullback and Frobenius;
feature errors retain coefficient L2 after averaging batch/channel.
"""

import copy
import importlib

import pytest
import torch
from e3nn.o3 import Irreps as SourceIrreps

from equitorch import Irreps, ChanneledIrreps
from equitorch.irreps import IrrepsOrderPlan
from equitorch.nn import SymmetricPolynomial
from equitorch.convert import convert_symmetric_polynomial, ConversionError
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.tests.utils.metrics import _compare, _METRICS, _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry
from equitorch.tests.utils.allegro import default_dtype
from equitorch.tests.utils.ggnn import import_reference_equflash, import_reference_equflash_v2

dtype, device = symmetry.dtype, symmetry.device
_PROFILES = ["2x0e+2x0e+2x1o", "3x1o+3x0o+3x0e+3x0o", "2x0e+2x2e+2x2e"]


def _source(spec, degree, family, dtype):
    import_reference_equflash()
    import_reference_equflash_v2()
    path = (
        "GGNN.model.EquFlash.nn.symmetric_contraction"
        if family == "projected"
        else "GGNN.model.EquFlashV2.nn.nonlinears"
    )
    with default_dtype(dtype):
        result = (
            importlib.import_module(path)
            .SymmetricContraction(SourceIrreps(spec), contraction_degree=degree)
            .cuda()
        )
    return result


def _declaration(spec):
    blocks = SourceIrreps(spec)
    channels = {mu for mu, _ in blocks}
    assert len(channels) == 1
    return ChanneledIrreps(
        Irreps([(1, (ir.l, ir.p)) for _, ir in blocks]), channels.pop()
    )


@pytest.mark.contract
@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Actual projected source needs CUDA"
)
@pytest.mark.parametrize("spec", _PROFILES)
@pytest.mark.parametrize("family", ["projected", "joint"])
@pytest.mark.parametrize("degree", [2, 3])
def test_actual_repeated_copy_polynomial_all_derivatives(
    spec, family, degree, dtype, device
):
    torch.manual_seed(415)
    source = _source(spec, degree, family, dtype)
    declaration = _declaration(spec)
    with default_dtype(dtype):
        native = SymmetricPolynomial(
            declaration,
            degree,
            basis_mode="recursive" if family == "projected" else "joint",
        ).to(device)
    with torch.no_grad():
        source.sym_contraction.weight.uniform_(-0.3, 0.7)
        if family == "projected":
            source.sym_contraction.projection.mul_(1.17)
    report = convert_symmetric_polynomial(source, native)
    assert report.complete
    order = IrrepsOrderPlan(
        SourceIrreps(spec), storage="mul_ir" if family == "projected" else "ir_mul"
    )
    src = torch.tensor(order.from_canonical, device="cuda")
    dst = torch.tensor(order.to_canonical, device="cuda")
    D, C = declaration.irreps.dim, declaration.num_channels
    x = (torch.randn(4, D, C, dtype=dtype, device="cuda") * 0.17).requires_grad_()

    def rc(module, value):
        out = module(value.flatten(-2).index_select(-1, src))
        return out.index_select(-1, dst).reshape_as(value)

    def tc(module, value):
        return module(value.to(device)).cuda()

    a, b = rc(source, x), tc(native, x)
    _compare(a, b, "actual repeated copies", representation_axes=(-2,))
    probe = torch.randn_like(a)

    def loss(out):
        return ((out * probe).sum() / 10).sin() + 0.03 * out.square().sum()

    ga = torch.autograd.grad(loss(a), x, create_graph=True)[0]
    gb = torch.autograd.grad(loss(b), x, create_graph=True)[0]
    _compare(ga, gb, "copy/channel input gradient", representation_axes=(-2,))
    for _ in range(3):
        t = torch.randn_like(x) * 0.1
        ha = torch.autograd.grad((ga * t).sum(), x, retain_graph=True)[0]
        hb = torch.autograd.grad((gb * t).sum(), x, retain_graph=True)[0]
        _compare(
            ha, hb, "copy/channel input 3HVP", second=True, representation_axes=(-2,)
        )
    metrics = parameter_gradient_check(
        report,
        source,
        native,
        variable=x,
        reference_objective=lambda m, v: loss(rc(m, v)),
        target_objective=lambda m, v: loss(tc(m, v)),
        parameter_hvp_projections=3,
    )()
    _METRICS.extend(
        dict(
            name=k,
            dtype=str(dtype),
            worst_l2=v.worst_l2,
            reference_norm=v.reference_norm,
        )
        for k, v in metrics.items()
    )
    restored = copy.deepcopy(native)
    restored.load_state_dict(native.state_dict(), strict=True)
    _compare(tc(restored, x), b, "copy/channel fresh state", representation_axes=(-2,))


@pytest.mark.contract
@pytest.mark.parametrize("basis_mode", ["joint", "recursive"])
def test_declared_vs_flat_storage_focus_and_group_hessians(basis_mode, dtype, device):
    torch.manual_seed(563)
    base = Irreps("2x0e+1x1o+2x2e")
    declaration = ChanneledIrreps(base, 3)
    with default_dtype(dtype):
        model = SymmetricPolynomial(declaration, 2, basis_mode=basis_mode).to(device)
        flat = SymmetricPolynomial(
            declaration, 2, basis_mode=basis_mode, storage="flat"
        ).to(device)
    flat.load_state_dict(model.state_dict())
    x = torch.randn(4, 2, base.dim, 3, dtype=dtype, device=device) * 0.1
    _compare(
        model(x),
        flat(x.flatten(-2)).reshape_as(x),
        "declared/flat polynomial",
        representation_axes=(-2,),
    )
    changed = x.clone()
    changed[:, 1] += 0.7
    _compare(
        model(x)[:, 0],
        model(changed)[:, 0],
        "polynomial focus independence",
        representation_axes=(-2,),
    )

    def rotate(value):
        return symmetry.rotate_features(
            value.flatten(0, 1), base, improper=True
        ).unflatten(0, (4, 2))

    tangent = torch.randn_like(x) * 0.1

    def run(value, direction):
        value = value.detach().requires_grad_()
        y = model(value)
        g = torch.autograd.grad(y.square().sum(), value, create_graph=True)[0]
        h = torch.autograd.grad((g * direction).sum(), value)[0]
        return y, g, h

    for i, (a, b) in enumerate(zip(run(x, tangent), run(rotate(x), rotate(tangent)))):
        _compare(
            rotate(a),
            b,
            "polynomial copies O3 output/gradient/HVP",
            second=i == 2,
            representation_axes=(-2,),
        )
    with pytest.raises(ValueError):
        model(x.flatten(-2))
    with pytest.raises(ValueError):
        flat(x)


@pytest.mark.contract
def test_plain_declaration_is_c_one_not_implicit_uniform_channels():
    model = SymmetricPolynomial(Irreps("2x0e+2x1o"), 2)
    assert model.C == 1 and model.contraction.irreps_in == Irreps("2x0e+2x1o")
    explicit = SymmetricPolynomial(ChanneledIrreps(Irreps("1x0e+1x1o"), 2), 2)
    assert model.contraction.weight_numel != explicit.contraction.weight_numel
    assert model.storage == "flat" and explicit.storage == "channeled"
    with pytest.raises(ValueError, match="storage"):
        SymmetricPolynomial(Irreps("1x0e"), storage="auto")


@pytest.mark.contract
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("family", ["projected", "joint"])
def test_channel_decomposition_mismatch_rejected_before_state_commit(family):
    source = _source("2x0e+2x1o", 2, family, torch.float64)
    native = SymmetricPolynomial(
        Irreps("2x0e+2x1o"),
        2,
        basis_mode="recursive" if family == "projected" else "joint",
    ).double()
    before = copy.deepcopy(native.state_dict())
    with pytest.raises(ConversionError, match="channel"):
        convert_symmetric_polynomial(source, native)
    assert all(torch.equal(v, native.state_dict()[k]) for k, v in before.items())
