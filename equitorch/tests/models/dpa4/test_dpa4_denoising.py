"""Actual DeNS heads and force angular evaluation, including derivative limits.

Forces transform as Cartesian vectors; the angular seed uses the SeZM real
Condon--Shortley basis, with invariant focus/channel axes. Scalar descriptors,
energy and auxiliary parameters are invariant; clean/denoising outputs are
Cartesian vectors. Joint losses are invariant squared norms. Packed derivative
coordinates use the full direct-sum norm, never componentwise absolute error.
Zero-force and polar singularities of the actual angular source are explicitly
checked separately from finite first/second derivative comparisons.
"""

from functools import partial
import copy
import pytest
import torch

from equitorch.convert.models.dpa4 import from_reference, convert_weights, _map_module, _constants
from equitorch.convert.modules.denoising import build_denoising, map_denoising, SEZM_CARTESIAN_SIGNS
from equitorch.convert.base.session import ConversionSession
from equitorch.convert.base.report import ConversionError
from equitorch.core.spherical_harmonics import SphericalHarmonics
from equitorch.tests.utils.metrics import (
    _source,
    _check as _module_check,
    _compare,
    _record_metrics,  # noqa: F401
)
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device
_check = partial(_module_check, input_hvp_projections=3)


def _kwargs(dtype):
    return dict(precision="float64" if dtype == torch.float64 else "float32")


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "degree,masked", [(0, False), (1, False), (2, True), (4, True), (11, True)]
)
def test_actual_force_embedding(degree, masked, dtype, device):
    reference = (
        _source("dens")
        .ForceEmbedding(lmax=degree, channels=3, **_kwargs(dtype))
        .to(device)
    )
    reference.proj.bias.requires_grad_(False)
    with torch.no_grad():
        reference.proj.bias.fill_(0.37)
    target, report = from_reference(reference)
    mask = torch.tensor([True, False, True, True], device=device) if masked else None
    forces = torch.randn(4, 3, dtype=dtype, device=device) + 0.3
    # The source's in-place Legendre table cannot differentiate force inputs.
    # An independent invariant amplitude still exercises all parameter/mixed
    # derivative maps without silently replacing the source implementation.
    amplitude = torch.randn(4, 1, 1, 1, dtype=dtype, device=device)
    _check(
        reference,
        target,
        report,
        amplitude,
        reference_call=lambda m, x: m(forces, noise_mask=mask) * x,
        target_call=lambda m, x: m(forces, mask) * x,
        input_representation_axes=(),
    )
    assert report.complete and not target.projection.bias.requires_grad
    if masked:
        assert torch.count_nonzero(target(forces, mask)[1]) == 0


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("degree", [0, 1, 2, 4, 11])
def test_aligned_force_embedding_backbone_action(degree, dtype, device):
    reference = _source("dens").ForceEmbedding(
        lmax=degree, channels=2, **_kwargs(dtype)
    ).to(device)
    target = build_denoising(
        reference, build=lambda module: from_reference(module)[0],
        cartesian_signs=SEZM_CARTESIAN_SIGNS,
    ).to(device)
    session = ConversionSession(reference, target)
    map_denoising(
        session, reference, target,
        map_module=_map_module,
        cartesian_signs=SEZM_CARTESIAN_SIGNS,
    )
    report = session.finish(source_constant=_constants, target_constant=_constants)
    assert report.complete
    R = symmetry.rotation_matrix(dtype, device)
    axis = torch.tensor([2.0, -3.0, 5.0], dtype=dtype, device=device)
    axis = axis / torch.linalg.vector_norm(axis)
    angle = axis.new_tensor(0.731 / 2)
    quaternion = torch.cat((angle.cos()[None], angle.sin() * axis))
    action = _source("wignerd").WignerDCalculator(degree, dtype=dtype).to(device)(
        quaternion[None]
    )[0][0]
    forces = torch.randn(4, 3, dtype=dtype, device=device) + 0.3
    _compare(
        target(forces @ R.T),
        torch.einsum("ij,njfc->nifc", action, target(forces)),
        "aligned force seed backbone rotation",
        representation_axes=(-3,),
    )
    # The invariant seed norm gives Cartesian gradients and Hessian actions.
    value = forces.detach().requires_grad_(True)
    rotated = (forces @ R.T).detach().requires_grad_(True)
    gradient = torch.autograd.grad(
        target(value).square().sum(), value, create_graph=True
    )[0]
    rotated_gradient = torch.autograd.grad(
        target(rotated).square().sum(), rotated, create_graph=True
    )[0]
    _compare(
        gradient @ R.T, rotated_gradient, "aligned seed force gradient rotation",
        representation_axes=(-1,),
    )
    for _ in range(3):
        direction = torch.randn_like(value)
        hessian_action = torch.autograd.grad(
            (gradient * direction).sum(), value, retain_graph=True
        )[0]
        rotated_action = torch.autograd.grad(
            (rotated_gradient * (direction @ R.T)).sum(), rotated, retain_graph=True
        )[0]
        _compare(
            hessian_action @ R.T, rotated_action, "aligned seed force HVP rotation",
            second=True, representation_axes=(-1,),
        )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "kind,degree,bias",
    [
        ("SeZMDirectForceHead", 1, False),
        ("SeZMDenoisingHead", 3, True),
    ],
)
def test_actual_vector_heads(kind, degree, bias, dtype, device):
    reference = getattr(_source("dens"), kind)(
        lmax=degree, channels=3, mlp_bias=bias, **_kwargs(dtype)
    ).to(device)
    target, report = from_reference(reference)
    x = torch.randn(4, (degree + 1) ** 2, 1, 3, device=device, dtype=dtype)
    _check(
        reference,
        target,
        report,
        x,
        reference_call=lambda m, x: m(x)[:, :, None, None],
        target_call=lambda m, x: m(x)[:, :, None, None],
    )
    R = symmetry.rotation_matrix(dtype, device)
    # Transport l=1 through Cartesian coordinates; higher l have no readout.
    transformed = x.clone()
    xyz = torch.stack((-x[:, 3, 0], -x[:, 1, 0], x[:, 2, 0]), dim=1)
    xyz = torch.einsum("ij,njc->nic", R, xyz)
    transformed[:, 1:4, 0] = torch.stack((-xyz[:, 1], xyz[:, 2], -xyz[:, 0]), 1)
    _compare(
        target(transformed),
        target(x) @ R.T,
        "Cartesian vector action",
        representation_axes=(-1,),
    )
    assert report.complete


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "config,masked",
    [
        ({}, False),
        ({"mixed_types": False, "exclude_types": [1]}, True),
        (
            {
                "dim_case_embd": 3,
                "case_film_embd": True,
                "numb_fparam": 2,
                "numb_aparam": 1,
            },
            True,
        ),
    ],
)
def test_actual_parallel_denoising_fitting(config, masked, dtype, device):
    reference = (
        _source("dens")
        .SeZMDeNSFittingNet(
            ntypes=2,
            dim_descrpt=3,
            condition_lmax=2,
            latent_lmax=2,
            channels=3,
            neuron=[4, 4],
            **_kwargs(dtype),
            **config,
        )
        .to(device)
    )
    with torch.no_grad():
        reference.energy_head.bias_atom_e.normal_(std=0.2)
        for name, value in reference.named_parameters():
            if "projectors" in name:
                value.normal_(std=0.1)
    reference.force_embedding.proj.weight.requires_grad_(False)
    target, report = from_reference(reference)
    types = torch.tensor([[0, 1, 0], [1, 0, 1]], device=device)
    batch = torch.arange(2, device=device).repeat_interleave(3)
    mask = (
        torch.tensor([[True, False, True], [False, True, False]], device=device)
        if masked
        else None
    )

    def unpack(x):
        x = x[:, 0, 0]
        return (
            x[:, :3],
            x[:, 3:30].reshape(6, 9, 1, 3),
            x[:, 30:33],
            x[:2, 33:35],
            x[:, 35:36],
        )

    def packed(ret):
        assert ret["clean_dforce"].dtype == dtype
        assert ret["denoising_dforce"].dtype == dtype
        return torch.cat(
            [
                ret[key].reshape(6, -1)
                for key in ("energy", "dforce", "clean_dforce", "denoising_dforce")
            ],
            -1,
        ).to(dtype)[:, :, None, None]

    def rc(module, x):
        descriptor, latent, forces, frame, atomic = unpack(x)
        seed = module.build_force_embedding(forces.detach(), noise_mask=mask)
        ret = module(
            descriptor.reshape(2, 3, 3),
            latent + seed,
            types,
            noise_mask=mask,
            fparam=frame,
            aparam=atomic.reshape(2, 3, 1),
            return_components=True,
        )
        return packed(ret)

    def tc(module, x):
        descriptor, latent, forces, frame, atomic = unpack(x)
        seed = module.build_force_embedding(
            forces.detach(), None if mask is None else mask.flatten()
        )
        return packed(
            module(
                descriptor,
                latent + seed,
                types.flatten(),
                batch,
                2,
                mask=None if mask is None else mask.flatten(),
                frame=frame,
                atomic=atomic,
            )
        )

    x = torch.randn(6, 1, 1, 36, device=device, dtype=dtype)
    _check(
        reference,
        target,
        report,
        x,
        reference_call=rc,
        target_call=tc,
        input_representation_axes=(-3, -2, -1),
        objective=lambda y: y.square().sum() / 6,
    )
    assert report.complete


@pytest.mark.model
@pytest.mark.parity
def test_angular_boundary_values_and_source_derivative_singularities(dtype, device):
    source = (
        _source("dens").ForceEmbedding(lmax=2, channels=2, **_kwargs(dtype)).to(device)
    )
    target, _ = from_reference(source)
    forces = torch.tensor(
        [[0, 0, 0], [0, 0, 1], [0, 0, -1], [2e-9, 3e-9, -4e-9]],
        dtype=dtype,
        device=device,
    )
    _compare(source(forces), target(forces), "zero/poles/sub-epsilon values")
    x = forces.detach().requires_grad_(True)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        torch.autograd.grad(source(x).square().sum(), x)
    grad = torch.autograd.grad(target(x).square().sum(), x)[0]
    assert not torch.isfinite(grad[:3]).all()
    assert torch.isfinite(grad[3]).all()


@pytest.mark.model
@pytest.mark.parity
def test_native_force_input_first_and_second_derivatives(device):
    source = (
        _source("dens")
        .ForceEmbedding(lmax=3, channels=2, precision="float64")
        .to(device)
    )
    native, _ = from_reference(source)
    x = torch.tensor(
        [[0.5, -0.3, 0.8], [-0.7, 0.9, 0.2]],
        dtype=torch.float64,
        device=device,
        requires_grad=True,
    )
    assert torch.autograd.gradcheck(native, (x,), fast_mode=True)
    assert torch.autograd.gradgradcheck(native, (x,), fast_mode=True)
    polynomial = copy.deepcopy(native)
    polynomial.harmonics = SphericalHarmonics(
        3,
        normalization="integral",
        normalize_input=False,
        phase="condon_shortley",
    ).to(device=device, dtype=torch.float64)
    a, b = native(x), polynomial(x)
    _compare(a, b, "independent polynomial force embedding")
    ga = torch.autograd.grad(a.square().sum(), x, create_graph=True)[0]
    gb = torch.autograd.grad(b.square().sum(), x, create_graph=True)[0]
    _compare(ga, gb, "polynomial force-input gradient", representation_axes=(-1,))
    for _ in range(3):
        v = torch.randn_like(x)
        ha = torch.autograd.grad((ga * v).sum(), x, retain_graph=True)[0]
        hb = torch.autograd.grad((gb * v).sum(), x, retain_graph=True)[0]
        _compare(
            ha, hb, "polynomial force-input HVP", second=True, representation_axes=(-1,)
        )


@pytest.mark.model
@pytest.mark.parity
def test_force_embedding_group_action_and_small_norm_limit(dtype, device):
    source = (
        _source("dens").ForceEmbedding(lmax=3, channels=2, **_kwargs(dtype)).to(device)
    )
    native, _ = from_reference(source)
    x = torch.randn(5, 3, dtype=dtype, device=device)
    R = symmetry.rotation_matrix(dtype, device)
    # Remove/add the declared Condon--Shortley phase around the independent action.
    phase = x.new_tensor([(-1) ** abs(m) for l in range(4) for m in range(-l, l + 1)])

    def rotate(value):
        canonical = value[:, :, 0] * phase[None, :, None]
        return (
            symmetry.rotate_features(canonical, "1x0 + 1x1 + 1x2 + 1x3")
            * phase[None, :, None]
        )[:, :, None]

    _compare(native(x @ R.T), rotate(native(x)), "force seed SO(3) action")
    # Below epsilon the source's angular extension is not an SO(3) polynomial.
    # Check that actual limitation; never claim full-domain equivariance.
    tiny = x * 1e-9
    error = torch.linalg.vector_norm(native(tiny @ R.T) - rotate(native(tiny)))
    assert error > 1e-12


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("entry,latent", [(0, 2), (2, 0)])
def test_scalar_only_denoising_branches_are_explicit(entry, latent, dtype, device):
    source = (
        _source("dens")
        .SeZMDeNSFittingNet(
            ntypes=2,
            dim_descrpt=3,
            condition_lmax=entry,
            latent_lmax=latent,
            channels=3,
            neuron=[4],
            **_kwargs(dtype),
        )
        .to(device)
    )
    native, report = from_reference(source)
    assert report.complete
    if entry == 0:
        with pytest.raises(RuntimeError, match="entry l_max"):
            native.build_force_embedding(torch.ones(2, 3, device=device, dtype=dtype))
    else:
        with pytest.raises(RuntimeError, match="latent l_max"):
            native(torch.ones(2, 3, device=device, dtype=dtype), None, None, None, 1)


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.cuda
def test_force_embedding_native_inductor(dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    source = (
        _source("dens").ForceEmbedding(lmax=2, channels=2, **_kwargs(dtype)).to("cuda")
    )
    native, _ = from_reference(source)
    x = torch.tensor(
        [[0.5, -0.3, 0.8], [-0.7, 0.9, 0.2]],
        dtype=dtype,
        device="cuda",
        requires_grad=True,
    )

    def compute(value):
        output = native(value)
        gradient = torch.func.grad(lambda force: native(force).square().sum())(value)
        return output, gradient

    torch._dynamo.reset()
    from torch._dynamo.utils import counters

    before = counters["stats"]["unique_graphs"]
    compiled = torch.compile(compute, fullgraph=True)
    a, ga = compute(x)
    b, gb = compiled(x)
    assert counters["stats"]["unique_graphs"] > before
    _compare(a, b, "compiled force embedding")
    _compare(
        ga, gb, "compiled materialized force-input gradient", representation_axes=(-1,)
    )
    parameters = tuple(native.parameters())
    pa = torch.autograd.grad(a.square().sum() + ga.square().sum(), parameters)
    pb = torch.autograd.grad(b.square().sum() + gb.square().sum(), parameters)
    for left, right in zip(pa, pb):
        _compare(
            left,
            right,
            "compiled mixed parameter derivative",
            second=True,
            representation_axes=tuple(range(left.ndim)),
        )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.xfail(
    strict=True,
    raises=RuntimeError,
    reason="Actual source in-place Legendre table invalidates force-input autograd",
)
def test_source_force_input_autograd_pending():
    source = (
        _source("dens")
        .ForceEmbedding(lmax=2, channels=2, precision="float64")
        .to("cpu")
    )
    x = torch.tensor([[0.5, -0.3, 0.8]], dtype=torch.float64, requires_grad=True)
    torch.autograd.grad(source(x).square().sum(), x)


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("phase", ["real", "condon_shortley"])
@pytest.mark.parametrize("normalization", ["integral", "component", "norm"])
def test_shared_legendre_matches_polynomial_on_unit_sphere(
    phase, normalization, dtype, device
):
    r = torch.randn(7, 3, dtype=dtype, device=device)
    a = SphericalHarmonics(4, normalization, evaluation="legendre", phase=phase).to(
        device=device, dtype=dtype
    )
    b = SphericalHarmonics(4, normalization, phase=phase).to(device=device, dtype=dtype)
    _compare(a(r), b(r), "shared angular evaluators", representation_axes=(-1,))


@pytest.mark.model
@pytest.mark.parity
def test_denoising_conversion_rejects_changed_angular_policy(dtype, device):
    source = (
        _source("dens").ForceEmbedding(lmax=2, channels=2, **_kwargs(dtype)).to(device)
    )
    target, _ = from_reference(source)
    before = {key: value.clone() for key, value in target.state_dict().items()}
    target.harmonics.phase = "real"
    with pytest.raises(ConversionError, match="angular"):
        convert_weights(source, target)
    for key, value in target.state_dict().items():
        assert torch.equal(value, before[key])
