"""Geometry, reductions and derivative transformation contracts.

Positions/forces transform as polar vectors, cells by rotating their row
vectors, and stress/Hessians on both indices. Scalar logits/radial weights,
species and gates are invariant. Restricted m spaces are tested under SO(2),
not incorrectly assumed to form a full SO(3) representation.
"""

import math

import pytest
import torch
from torch import nn

from equitorch.irreps import ChanneledIrreps, Irrep, Irreps, SO2RealIrreps
from equitorch.nn.readouts.gradient import GradientOutput, ForceStressOutput
from equitorch.nn.normalization import IrrepsScaleShift
from equitorch.core.irreps_product import IrrepsProduct, IrrepsFactorize
from equitorch.core.linears import PerIrrepLinear
from equitorch.core.activations import Gate
from equitorch.core.normalization import EquivariantNorm
from equitorch.core.others import SplitIrreps, Separable
from equitorch.core.rotation import (
    RepresentationAction, RepresentationMatrix, representation_from_matrix,
)
from equitorch.core.scatter import ScatterSum, ScatterSoftmax
from equitorch.core.o2.fourier import FourierBasis, ZRotation
from equitorch.core.o2_o3 import (
    SO3ToSO2, SO2ToSO3, SO3ToSO2Aligned, SO2AlignedToSO3, ToEuc, FromEuc,
)
from equitorch.core.spherical_grid import ToSphericalGrid, FromSphericalGrid
from equitorch.core.spherical_harmonics import SphericalHarmonics
from equitorch.core.symmetric_contraction import SymmetricContraction
from equitorch.core.tensor_dot import TensorNorm
from equitorch.core.tensor_product import TensorProduct
from equitorch.tests.utils.symmetry import (
    assert_equivariant, device as device, dtype as dtype, irreps as irreps,
    rotation_matrix, rotate_features,
    rotate_so2,
)


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(8821)


def _apply_matrix(x, ir, matrix):
    """Explicit block action; independent of RepresentationAction.forward."""
    flat = representation_from_matrix(ir, matrix)
    output, offset, rep_offset = [], 0, 0
    for mul, block in ir:
        d = block.dim
        value = x[:, offset:offset + mul * d].reshape(x.shape[0], d, mul, x.shape[-1])
        rep = flat[..., rep_offset:rep_offset + d*d].reshape(*flat.shape[:-1], d, d)
        output.append(torch.einsum("...ij,...jkc->...ikc", rep, value).reshape(
            x.shape[0], mul * d, x.shape[-1]
        ))
        offset += mul * d
        rep_offset += d*d
    return torch.cat(output, dim=1)


@pytest.mark.equivariance
@pytest.mark.parametrize("normalization", ["component", "norm", "integral"])
@pytest.mark.parametrize("normalize_input", [False, True])
@pytest.mark.parametrize("lmax", [2, 4])
def test_spherical_harmonics_options(dtype, device, normalization, normalize_input, lmax):
    sh = SphericalHarmonics(lmax, normalization, normalize_input).to(device=device, dtype=dtype)
    # Independent vectors per channel, with non-unit and unequal lengths.
    vectors = torch.randn(5, 3, 3, dtype=dtype, device=device)
    vectors *= torch.linspace(0.7, 1.3, 3, dtype=dtype, device=device)[None, :, None]
    def call(value):
        return sh(value.reshape(-1, 3)).reshape(5, 3, -1).transpose(1, 2)
    y = call(vectors)
    for improper in (False, True):
        matrix = rotation_matrix(dtype, device) * (-1 if improper else 1)
        assert_equivariant(call(vectors @ matrix.T),
                           rotate_features(y, sh.o3_irreps, improper=improper))


@pytest.mark.equivariance
@pytest.mark.parametrize("layout", ["flat", "channeled"])
@pytest.mark.parametrize("batched", [False, True])
def test_representation_action_real_object(irreps, dtype, device, layout, batched):
    rotations = torch.stack([rotation_matrix(dtype, device, 0.2 + i * 0.31,
                                             axis=(2.0 + i, 1.0 - i, 3.0))
                             for i in range(5)])
    if irreps.has_parity:
        rotations[::2] *= -1
    matrix = rotations if batched else rotations[0]
    x = torch.randn(5, irreps.dim, 3, dtype=dtype, device=device)
    spec = (Irreps([(mul * 3, ir) for mul, ir in irreps])
            if layout == "flat" else irreps)
    builder = RepresentationMatrix(spec).to(device)
    rep = builder.from_matrix(matrix)
    action = RepresentationAction(spec if layout == "flat" else ChanneledIrreps(spec, 3))
    actual = action(x.flatten(1) if layout == "flat" else x, rep).reshape_as(x)
    assert_equivariant(actual, _apply_matrix(x, irreps, matrix))
    first = rotation_matrix(dtype, device, 1.213, axis=(-3.0, 2.0, 1.0))
    second_rep = builder.from_matrix(first)
    twice = action(actual.flatten(1) if layout == "flat" else actual, second_rep)
    combined = builder.from_matrix(first @ matrix)
    once = action(x.flatten(1) if layout == "flat" else x, combined)
    assert_equivariant(twice.reshape_as(x), once.reshape_as(x))


@pytest.mark.equivariance
@pytest.mark.parametrize("with_one", [False, True])
@pytest.mark.parametrize("mmax", [2, 4])
def test_fourier_group_law_options(dtype, device, with_one, mmax):
    phase = torch.randn(5, 3, dtype=dtype, device=device)
    shift = torch.randn(5, 3, dtype=dtype, device=device)
    basis, rotation = FourierBasis(mmax, with_one), ZRotation(mmax, with_one)
    original, expected = basis(phase), basis(phase + shift)
    compact = rotation(shift)
    composed, offset, matrix_offset = [], 0, 0
    if with_one:
        composed.append(original[..., :1])
        offset, matrix_offset = 1, 1
    for m in range(1, mmax + 1):
        block = compact[..., matrix_offset:matrix_offset + 4].reshape(5, 3, 2, 2)
        composed.append(torch.einsum("ncij,ncj->nci", block,
                                     original[..., offset:offset + 2]))
        left = rotation(phase)[..., matrix_offset:matrix_offset + 4].reshape(5, 3, 2, 2)
        result = rotation(phase + shift)[..., matrix_offset:matrix_offset + 4].reshape(5, 3, 2, 2)
        assert_equivariant((left @ block).flatten(-2).transpose(1, 2),
                           result.flatten(-2).transpose(1, 2))
        offset += 2
        matrix_offset += 4
    assert_equivariant(torch.cat(composed, -1).transpose(1, 2), expected.transpose(1, 2))


@pytest.mark.equivariance
@pytest.mark.parametrize("mmax", [1, 2])
@pytest.mark.parametrize("explicit", [False, True])
def test_so3_so2_both_directions(irreps, dtype, device, mmax, explicit):
    counts = [(sum(mul for mul, ir in irreps if ir.l >= m), m)
              for m in range(mmax + 1)]
    ir2 = SO2RealIrreps(counts)
    spec3 = ChanneledIrreps(irreps, 3) if explicit else irreps
    spec2 = ChanneledIrreps(ir2, 3) if explicit else ir2
    forward, inverse = SO3ToSO2(spec3, spec2), SO2ToSO3(spec2, spec3, mmax=mmax)
    angle = 0.731
    c, s = math.cos(angle), math.sin(angle)
    matrix = torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=dtype, device=device)
    x = torch.randn(5, irreps.dim, 3, dtype=dtype, device=device)
    z = torch.randn(5, ir2.dim, 3, dtype=dtype, device=device)
    forward_op, inverse_op = forward.to(device), inverse.to(device)
    if not explicit:
        x, z = x[..., :1], z[..., :1]

    def forward(value):
        return forward_op(value) if explicit else forward_op(value[..., 0]).unsqueeze(-1)

    def inverse(value):
        return inverse_op(value) if explicit else inverse_op(value[..., 0]).unsqueeze(-1)

    assert_equivariant(forward(_apply_matrix(x, irreps, matrix)),
                       rotate_so2(forward(x), ir2, angle))
    # The inverse returns retained l-primary rows, without the omitted m rows.
    indices, start = [], 0
    for mul, block in irreps:
        for m in range(-min(block.l, mmax), min(block.l, mmax) + 1):
            indices.extend(range(start + (block.l + m) * mul,
                                 start + (block.l + m + 1) * mul))
        start += mul * block.dim
    embedded = x.new_zeros(x.shape)
    embedded[:, indices] = inverse(z)
    assert_equivariant(inverse(rotate_so2(z, ir2, angle)),
                       _apply_matrix(embedded, irreps, matrix)[:, indices])


@pytest.mark.equivariance
@pytest.mark.parametrize("mmax", [1, 2])
@pytest.mark.parametrize("flat_rep", [False, True])
def test_aligned_change_of_global_frame(irreps, dtype, device, mmax, flat_rep):
    """The supplied global-to-local frame co-transforms as A' = A Q^-1."""
    x = torch.randn(5, irreps.dim, 3, dtype=dtype, device=device)
    frames = torch.stack([rotation_matrix(dtype, device, 0.2 + i * 0.21,
                                         axis=(1.0 + i, 3.0, 2.0 - i))
                          for i in range(5)])
    global_rotation = rotation_matrix(dtype, device, 1.32, axis=(-3.0, 2.0, 1.0))
    forward = SO3ToSO2Aligned(ChanneledIrreps(irreps, 3), mmax, matrix_format="packed" if flat_rep else "dense").to(device)
    inverse = SO2AlignedToSO3(ChanneledIrreps(irreps, 3), mmax, matrix_format="packed" if flat_rep else "dense").to(device)
    def rep(value, backward=False):
        return representation_from_matrix(irreps, value, mmax=mmax,
                                          inverse=backward, flat=flat_rep)
    local = forward(x, rep(frames))
    moved_frames = frames @ global_rotation.T
    moved_local = forward(_apply_matrix(x, irreps, global_rotation), rep(moved_frames))
    assert_equivariant(moved_local, local)
    assert_equivariant(inverse(local, rep(moved_frames, True)),
                       _apply_matrix(inverse(local, rep(frames, True)),
                                     irreps, global_rotation))


@pytest.mark.equivariance
@pytest.mark.parametrize("improper", [False, True])
def test_euclidean_basis_intertwiner(dtype, device, improper):
    ir = Irreps("2x1e+3x1o")
    x = torch.randn(5, ir.dim, 3, dtype=dtype, device=device)
    matrix = rotation_matrix(dtype, device) * (-1 if improper else 1)
    cart = ToEuc(ChanneledIrreps(ir, 3)).to(device)(x)
    parts, offset = [], 0
    for mul, block in ir:
        value = cart[:, offset:offset + 3 * mul].reshape(5, 3, mul, 3)
        # Axial l=1e acquires an extra determinant under improper rotations.
        physical = matrix * (-1 if improper and block.p == 1 else 1)
        parts.append(torch.einsum("ij,njkc->nikc", physical, value).reshape(5, 3*mul, 3))
        offset += 3 * mul
    expected = torch.cat(parts, dim=1)
    actual = ToEuc(ChanneledIrreps(ir, 3)).to(device)(_apply_matrix(x, ir, matrix))
    assert_equivariant(actual, expected)
    assert_equivariant(FromEuc(ChanneledIrreps(ir, 3)).to(device)(expected), _apply_matrix(x, ir, matrix))


@pytest.mark.equivariance
@pytest.mark.parametrize("grid", ["lebedev", "equiangular"])
@pytest.mark.parametrize("normalization", ["component", "norm", "integral"])
@pytest.mark.parametrize("scale", [1, 2])
@pytest.mark.parametrize("mmax", [None, 1])
@pytest.mark.parametrize("default_resolution", [False, True])
def test_grid_projection_options(dtype, device, grid, normalization, scale, mmax,
                                  default_resolution):
    ir = Irreps("1x0+1x1+1x2")
    # Enough points to integrate products of the declared bandlimit. Use a
    # concrete resolution rather than testing aliasing as an exact symmetry.
    precision = (None if default_resolution else
                 11 if grid == "lebedev" else (12 * scale, 13 * scale))
    options = dict(grid=grid, normalization=normalization, grid_precision=precision,
                   mmax=mmax, grid_scale=scale)
    to = ToSphericalGrid(ir, **options).to(device=device, dtype=dtype)
    fr = FromSphericalGrid(ir, **options).to(device=device, dtype=dtype)
    width = to.to_grid_mat.shape[-1]
    x = torch.randn(5, width, 3, dtype=dtype, device=device)
    y = torch.randn_like(x)
    def call(a, b):
        # Undersampled finite grids need not make arbitrary nonlinearities
        # exactly equivariant. Default grids test the linear projection;
        # resolved quadrature additionally tests the projected product.
        return fr(to(a)) if default_resolution else fr(to(a) * to(b))
    if mmax is None:
        lhs = call(rotate_features(x, ir), rotate_features(y, ir))
        rhs = rotate_features(call(x, y), ir)
    else:
        # The retained |m|<=M subspace closes under z rotations only.
        angle = 0.731
        c, s = math.cos(angle), math.sin(angle)
        matrix = torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=dtype, device=device)
        rep = representation_from_matrix(ir, matrix, mmax=mmax)
        indices = [ell*ell + ell + m for ell in range(3)
                   for m in range(-min(ell, mmax), min(ell, mmax)+1)]
        reduced = rep[:, indices]
        def rotate(z):
            return torch.einsum("ij,njc->nic", reduced, z)
        lhs, rhs = call(rotate(x), rotate(y)), rotate(call(x, y))
    # Grid tables are generated in fp32, including when later cast to fp64.
    assert_equivariant(lhs, rhs, atol=2e-5, rtol=2e-5)


@pytest.mark.equivariance
@pytest.mark.parametrize("symmetry,count", [(None, 2), (None, 3),
                                             ("sym", 3), ("alt", 3), ([2, 1], 3)])
@pytest.mark.parametrize("channeled", [False, True])
def test_general_product_options(irreps, dtype, device, symmetry, count, channeled):
    factors = [Irrep(1, -1 if irreps.has_parity else None)] * count
    layer = IrrepsProduct(*factors, symmetry=symmetry, channeled=channeled).to(device=device, dtype=dtype)
    inverse = IrrepsFactorize(*factors, symmetry=symmetry, channeled=channeled).to(device=device, dtype=dtype)
    full = IrrepsProduct(*factors).irreps_out
    x = torch.randn(5, 3 ** count, 3, dtype=dtype, device=device)
    matrix = rotation_matrix(dtype, device) * (-1 if irreps.has_parity else 1)
    # Product-basis rotation is a Kronecker product of the factor actions.
    factor_action = representation_from_matrix(Irreps([(1, factors[0])]), matrix).reshape(3, 3)
    action = factor_action
    for _ in range(count - 1):
        action = torch.kron(action, factor_action)
    transformed = torch.einsum("ij,njc->nic", action, x)
    def call(module, value):
        if channeled:
            return module(value)
        # Scalar-channel API accepts arbitrary leading batch axes; each of
        # three independent channels is a separate sample for that API.
        return module(value.transpose(1, 2)).transpose(1, 2)
    y, yr = call(layer, x), call(layer, transformed)
    assert y.shape[1] == layer.irreps_out.dim
    assert layer.irreps_out.has_parity == irreps.has_parity
    assert layer.active_irreps.dim == layer.symmetry_dim
    assert_equivariant(yr, rotate_features(y, full, improper=irreps.has_parity), atol=2e-5, rtol=2e-5)
    recovered = call(inverse, y)
    assert_equivariant(call(inverse, yr), torch.einsum("ij,njc->nic", action, recovered),
                       atol=2e-5, rtol=2e-5)


@pytest.mark.equivariance
def test_product_rejects_mixed_group_factors():
    with pytest.raises(ValueError, match="mix SO"):
        IrrepsProduct(Irrep(1, None), Irrep(2, 1))


SCATTER_CASES = [(mode, None) for mode in [None, "avg_neighbors", "sqrt_degree"]]
SCATTER_CASES += [(mode, "edge") for mode in
                  [None, "avg_neighbors", "sqrt_degree", "weighted_avg", "weighted_sqrt"]]
SCATTER_CASES += [(None, kind) for kind in ["scalar", "one", "column"]]


@pytest.mark.equivariance
@pytest.mark.parametrize("mode,weight_kind", SCATTER_CASES)
def test_scatter_symmetry_and_permutations(irreps, dtype, device, mode, weight_kind):
    dst = torch.arange(17, device=device) % 5
    x = torch.randn(17, irreps.dim, 3, dtype=dtype, device=device)
    weights = None
    if weight_kind == "edge":
        weights = torch.rand(17, dtype=dtype, device=device) + 0.2
    elif weight_kind == "column":
        weights = torch.rand(17, 1, dtype=dtype, device=device) + 0.2
    elif weight_kind in ("scalar", "one"):
        weights = torch.tensor(0.7, dtype=dtype, device=device)
        if weight_kind == "one":
            weights = weights.reshape(1)
    layer = ScatterSum(normalize=mode)
    y = layer(x, dst, num_nodes=5, weights=weights)
    for improper in ((False, True) if irreps.has_parity else (False,)):
        assert_equivariant(layer(rotate_features(x, irreps, improper=improper), dst,
                                 num_nodes=5, weights=weights),
                           rotate_features(y, irreps, improper=improper))
    nodes, edges = torch.randperm(5, device=device), torch.randperm(17, device=device)
    inv = torch.argsort(nodes)
    perm_weights = weights[edges] if weight_kind in ("edge", "column") else weights
    permuted = layer(x[edges], inv[dst[edges]], num_nodes=5, weights=perm_weights)
    assert_equivariant(permuted, y[nodes])


@pytest.mark.equivariance
@pytest.mark.cuda
@pytest.mark.parametrize("softcap", [None, 2.3])
@pytest.mark.parametrize("dropout", [0.0, 0.25])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("training", [False, True])
def test_softmax_scalar_permutations(dtype, device, softcap, dropout, weighted, training):
    layer = ScatterSoftmax(softcap=softcap, exp_dropout=dropout).train(training)
    logits = torch.randn(17, 3, dtype=dtype, device=device)
    dst = torch.arange(17, device=device) % 5
    weights = torch.rand(17, dtype=dtype, device=device) + 0.2 if weighted else None
    node_perm = torch.randperm(5, device=device)
    rng = torch.random.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state() if device == "cuda" else None
    y = layer(logits, dst, 5, weights=weights)
    torch.random.set_rng_state(rng)
    if cuda_rng is not None:
        torch.cuda.set_rng_state(cuda_rng)
    permuted = layer(logits, torch.argsort(node_perm)[dst], 5, weights=weights)
    assert_equivariant(permuted, y)
    # Edge permutations need the same dropout mask permutation. Deterministic
    # evaluation tests this without assuming RNG samples follow edge labels.
    layer.eval()
    order = torch.randperm(17, device=device)
    reference = layer(logits, dst, 5, weights=weights)
    moved = layer(logits[order], dst[order], 5,
                  weights=weights[order] if weights is not None else None)
    assert_equivariant(moved, reference[order])


@pytest.mark.equivariance
@pytest.mark.parametrize("cat_after", [False, True])
@pytest.mark.parametrize("layout", ["flat", "channeled"])
def test_split_separable_options(irreps, dtype, device, cat_after, layout):
    spec = (Irreps([(mul * 3, ir) for mul, ir in irreps]) if layout == "flat" else irreps)
    modules = [nn.SiLU() if ir.l == 0 and ir.p in (None, 1) else
               nn.Tanh() if ir.l == 0 else nn.Identity() for _, ir in spec]
    dim = -1 if layout == "flat" else -2
    declaration = spec if layout == "flat" else ChanneledIrreps(spec, 3)
    layer = Separable(declaration, [1] * len(spec), modules, cat_after=cat_after)
    split = SplitIrreps(declaration, [1, -1])
    x = torch.randn(5, irreps.dim, 3, dtype=dtype, device=device)
    def call(value):
        value = value.flatten(1) if layout == "flat" else value
        parts = split(value)
        torch.testing.assert_close(torch.cat(parts, dim=dim), value)
        result = layer(value)
        return (result if cat_after else torch.cat(result, dim=dim)).reshape_as(x)
    y = call(x)
    for improper in ((False, True) if irreps.has_parity else (False,)):
        assert_equivariant(call(rotate_features(x, irreps, improper=improper)),
                           rotate_features(y, irreps, improper=improper))


@pytest.mark.equivariance
@pytest.mark.parametrize("family", ["linear", "normalization", "gate", "square", "tp", "sc"])
def test_input_gradient_hessian_and_parameter_gradient(irreps, dtype, device, family):
    output_ir = irreps
    spec = ChanneledIrreps(irreps, 3)
    if family == "linear":
        layer = PerIrrepLinear(spec, ChanneledIrreps(irreps, 2), channel_normalize=True)
    elif family == "normalization":
        layer = EquivariantNorm(spec, kind="layer", center=True)
    elif family == "gate":
        layer = Gate(torch.sigmoid, spec)
    elif family == "square":
        layer = TensorNorm(spec)
        output_ir = Irreps([(sum(mul for mul, _ in irreps), (0, 1 if irreps.has_parity else None))])
    elif family == "tp":
        layer = TensorProduct(spec, spec, spec)
    else:
        layer = SymmetricContraction(spec, spec, 2)
    layer = layer.to(device=device, dtype=dtype)
    x = torch.randn(5, irreps.dim, 3, dtype=dtype, device=device)
    direction = torch.randn_like(x)
    other = torch.randn_like(x)
    gates = torch.randn(5, sum(mul for mul, _ in irreps), 3, dtype=dtype, device=device)
    def derivatives(value, tangent, field):
        value = value.detach().requires_grad_(True)
        if family == "linear":
            output = layer(value.flatten(1)).reshape(5, output_ir.dim, 2)
        elif family == "gate":
            output = layer(value, gates)
        elif family == "tp":
            output = layer(value, field)
        else:
            output = layer(value)
        # Cross-copy/channel Gram invariants remain informative even when
        # normalization makes each individual channel norm constant.
        loss, offset = output.new_zeros(()), 0
        for mul, block in output_ir:
            features = output[:, offset:offset + mul * block.dim].reshape(
                5, block.dim, -1)
            gram = torch.einsum("nmi,nmj->nij", features, features)
            loss = loss + gram.square().mean()
            offset += mul * block.dim
        grad = torch.autograd.grad(loss, value, create_graph=True, retain_graph=True)[0]
        hvp = torch.autograd.grad((grad * tangent).sum(), value, retain_graph=True)[0]
        parameters = tuple(layer.parameters())
        parameter_grads = torch.autograd.grad(loss, parameters) if parameters else ()
        return grad, hvp, parameter_grads
    g, h, params = derivatives(x, direction, other)
    assert torch.linalg.vector_norm(g) > 1e-6
    assert torch.linalg.vector_norm(h) > 1e-6
    tolerance = (4e-5 if dtype == torch.float32 else
                 4e-6 if family in ("tp", "sc") else 2e-10)
    for improper in ((False, True) if irreps.has_parity else (False,)):
        gr, hr, changed = derivatives(rotate_features(x, irreps, improper=improper),
                                      rotate_features(direction, irreps, improper=improper),
                                      rotate_features(other, irreps, improper=improper))
        assert_equivariant(gr, rotate_features(g, irreps, improper=improper),
                           atol=tolerance, rtol=tolerance)
        assert_equivariant(hr, rotate_features(h, irreps, improper=improper),
                           atol=tolerance, rtol=tolerance)
        for actual, expected in zip(changed, params):
            torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)


@pytest.mark.equivariance
@pytest.mark.parametrize("training", [False, True])
def test_gradient_output_vector_contract(irreps, dtype, device, training):
    layer = GradientOutput(keys=["features"], prefix="negative_", suffix="_gradient").train(training)
    x = torch.randn(5, irreps.dim, 3, dtype=dtype, device=device)
    def call(value):
        value = value.detach().requires_grad_(True)
        return layer({"features": value, "total_energy": value.square().sum() / 2})[
            "negative_features_gradient"]
    y = call(x)
    torch.testing.assert_close(y, -x)
    for improper in ((False, True) if irreps.has_parity else (False,)):
        assert_equivariant(call(rotate_features(x, irreps, improper=improper)),
                           rotate_features(y, irreps, improper=improper))


@pytest.mark.equivariance
@pytest.mark.parametrize("per_type", [False, True])
@pytest.mark.parametrize("scale_shared", [False, True])
@pytest.mark.parametrize("trainable", [False, True])
def test_scale_shift_parameters(irreps, dtype, device, per_type, scale_shared, trainable):
    x = torch.randn(5, irreps.dim, 3, dtype=dtype, device=device)
    # This API takes true-mul flat features, so use the equivalent expanded type.
    expanded = Irreps([(mul * 3, block) for mul, block in irreps])
    layer = IrrepsScaleShift(
        shift_irreps={"features": expanded}, scale_irreps={"features": expanded},
        per_type=per_type, type_names=["H", "O"], scale_shared=scale_shared,
        shifts_trainable=trainable, scales_trainable=trainable, out_dtype=dtype,
    ).to(device=device, dtype=dtype)
    with torch.no_grad():
        for name, value in list(layer.named_parameters()) + list(layer.named_buffers()):
            if name.startswith('_shift_'):
                value.copy_(torch.linspace(0.21, 0.67, value.numel(),
                                            dtype=dtype, device=device).reshape_as(value))
            elif name.startswith('_scale_'):
                value.copy_(torch.linspace(0.83, 1.47, value.numel(),
                                            dtype=dtype, device=device).reshape_as(value))
    species = torch.tensor([0, 1, 0, 1, 1], device=device)
    def call(value, types=species):
        return layer({"features": value.flatten(1), "atom_types": types})[
            "features"].reshape_as(value)
    y = call(x)
    for improper in ((False, True) if irreps.has_parity else (False,)):
        assert_equivariant(call(rotate_features(x, irreps, improper=improper)),
                           rotate_features(y, irreps, improper=improper))
    permutation = torch.randperm(5, device=device)
    assert_equivariant(call(x[permutation], species[permutation]), y[permutation])


class _PeriodicPairEnergy(nn.Module):
    """Analytic scalar energy, with differentiable periodic-cell geometry."""

    def forward(self, data):
        src, dst = data["edge_index"]
        if "edge_vectors" in data:
            vector = data["edge_vectors"]
        else:
            shift = torch.einsum("ei,eij->ej", data["unit_shifts"].to(data["pos"].dtype),
                                  data["cell"][data["batch"][src]])
            vector = data["pos"][dst] - data["pos"][src] + shift
        values = vector.square().sum(-1).square()
        data["total_energy"] = ScatterSum()(values, data["batch"][src], num_nodes=2)
        return data


@pytest.mark.equivariance
@pytest.mark.parametrize("geometry", ["positions", "edges"])
@pytest.mark.parametrize("training", [False, True])
def test_force_stress_periodic_transformation(dtype, device, geometry, training):
    model = ForceStressOutput(_PeriodicPairEnergy()).to(device).train(training)
    positions = torch.randn(6, 3, dtype=dtype, device=device)
    cells = torch.eye(3, dtype=dtype, device=device).repeat(2, 1, 1) * 2.3
    cells[1] = torch.tensor([[2.7, 0.2, 0], [0.1, 3.1, 0.3], [0, 0.2, 2.4]],
                            dtype=dtype, device=device)
    edges = torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 0, 4, 5, 3]], device=device)
    batch = torch.tensor([0, 0, 0, 1, 1, 1], device=device)
    shifts = torch.tensor([[1, 0, 0], [0, 0, 0], [-1, 0, 0],
                           [0, 1, 0], [0, 0, 0], [0, -1, 0]], device=device)
    def call(pos, cell):
        data = {"pos": pos.detach().requires_grad_(True), "cell": cell,
                "edge_index": edges, "batch": batch, "unit_shifts": shifts,
                "ptr": torch.tensor([0, 3, 6], device=device)}
        if geometry == "edges":
            vector = pos[edges[1]] - pos[edges[0]] + torch.einsum(
                "ei,eij->ej", shifts.to(dtype), cell[batch[edges[0]]])
            data["edge_vectors"] = vector.detach().requires_grad_(True)
        return model(data)
    original = call(positions, cells)
    matrix = -rotation_matrix(dtype, device)
    changed = call(positions @ matrix.T, cells @ matrix.T)
    assert_equivariant(changed["total_energy"], original["total_energy"])
    if geometry == "edges":
        assert_equivariant(changed["edge_forces"], original["edge_forces"] @ matrix.T)
    else:
        assert_equivariant(changed["forces"], original["forces"] @ matrix.T)
        expected = matrix @ original["stress"] @ matrix.T
        assert_equivariant(changed["stress"].flatten(1), expected.flatten(1))
