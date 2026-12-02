"""Rotation-matrix charts and analytic derivatives at identity/half turns.

Matrices carry two Cartesian indices. Lie perturbations use the same axial
coordinate chart in source/native paths, not Cartesian polar-vector errors.
Points are polar vectors; spherical coefficients transform on m. Packed-matrix
errors use Frobenius norms, feature errors retain m, and chart gradients/HVPs
use their declared coordinate axes. Reference SH calls are untouched e3nn.
"""

import copy

import pytest
import torch
from e3nn import o3

from equitorch import Irreps, ChanneledIrreps, RepresentationMatrix, RepresentationAction
from equitorch import SphericalHarmonics
from equitorch.core.rotation import representation_from_matrix
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device
SPEC = "1x0e+1x0o+1x1e+1x1o+1x2e+1x2o+1x3o"


def _inputs(dtype, device, improper):
    quaternions = torch.tensor(
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
            [0.5, 0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5, 0.5],
            [0.3, -0.4, 0.5, 0.6],
        ],
        dtype=dtype,
        device=device,
    )
    quaternions = quaternions / quaternions.norm(dim=-1, keepdim=True)
    # Only constant base charts use this source coordinate conversion.
    bases = o3.quaternion_to_matrix(quaternions)
    signs = torch.ones(7, dtype=dtype, device=device)
    if improper:
        signs[1::2] = -1
    angles = torch.zeros(7, 3, dtype=dtype, device=device, requires_grad=True)
    points = torch.randn(8, 3, dtype=dtype, device=device, requires_grad=True)
    return bases, signs, angles, points


def _matrices(bases, signs, angles):
    x, y, z = angles.unbind(-1)
    zero, one = torch.zeros_like(x), torch.ones_like(x)
    cx, sx, cy, sy, cz, sz = x.cos(), x.sin(), y.cos(), y.sin(), z.cos(), z.sin()
    rx = torch.stack((one, zero, zero, zero, cx, -sx, zero, sx, cx), -1).reshape(
        -1, 3, 3
    )
    ry = torch.stack((cy, zero, sy, zero, one, zero, -sy, zero, cy), -1).reshape(
        -1, 3, 3
    )
    rz = torch.stack((cz, -sz, zero, sz, cz, zero, zero, zero, one), -1).reshape(
        -1, 3, 3
    )
    return signs[:, None, None] * (bases @ rx @ ry @ rz)


def _source_features(points):
    return o3.spherical_harmonics(
        list(range(4)),
        points[..., [1, 2, 0]],
        normalize=True,
        normalization="component",
    )


def _features(matrix, points, signs, *, source, harmonics=None):
    if source:
        values = _source_features(torch.einsum("bij,cj->bci", matrix, points))
    else:
        values = harmonics(points)
    pieces = []
    for _, ir in Irreps(SPEC):
        value = values[..., ir.l**2 : (ir.l + 1) ** 2]
        if source:
            parity = torch.where(
                signs < 0, signs.new_tensor(ir.p * (-1) ** ir.l), signs.new_tensor(1)
            )
            value = value * parity[:, None, None]
        pieces.append(value)
    result = torch.cat(pieces, -1).transpose(-1, -2)
    return result if source else result.expand(matrix.shape[0], -1, -1)


def _loss(value, probe):
    return (value.new_tensor(0.01) * (value * probe).sum()).sin() + value.new_tensor(
        0.001
    ) * value.square().sum()


@pytest.mark.equivariance
@pytest.mark.parametrize("improper", [False, True])
def test_actual_sh_identity_half_turn_charts_and_joint_three_hvps(
    improper, dtype, device
):
    bases, signs, angles, points = _inputs(dtype, device, improper)
    builder = RepresentationMatrix(Irreps(SPEC)).to(device)
    action = RepresentationAction(ChanneledIrreps(Irreps(SPEC), 8))
    harmonics = SphericalHarmonics(3).to(device)
    matrix = _matrices(bases, signs, angles)
    expected = _features(matrix, points, signs, source=True)
    packed = builder(matrix)
    _compare(
        packed,
        representation_from_matrix(Irreps(SPEC), matrix),
        "cached matrix builder",
        representation_axes=(-1,),
    )
    actual = action(
        _features(matrix, points, signs, source=False, harmonics=harmonics), packed
    )
    _compare(expected, actual, "actual SH matrix action", representation_axes=(-2,))
    probe = torch.randn_like(expected)
    ga, gb = [
        torch.autograd.grad(_loss(value, probe), (angles, points), create_graph=True)
        for value in (expected, actual)
    ]
    for left, right in zip(ga, gb):
        assert torch.isfinite(left).all() and torch.isfinite(right).all()
        _compare(left, right, "matrix-chart joint gradient", representation_axes=(-1,))
    for _ in range(3):
        directions = (torch.randn_like(angles), torch.randn_like(points))
        ha, hb = [
            torch.autograd.grad(
                sum((g * d).sum() for g, d in zip(grad, directions)),
                (angles, points),
                retain_graph=True,
            )
            for grad in (ga, gb)
        ]
        for left, right in zip(ha, hb):
            assert torch.isfinite(left).all() and torch.isfinite(right).all()
            _compare(
                left,
                right,
                "matrix-chart joint HVP",
                second=True,
                representation_axes=(-1,),
            )


@pytest.mark.equivariance
def test_identity_l1_angle_derivatives_are_not_nan():
    angle = torch.zeros((), dtype=torch.float64, requires_grad=True)
    generator = torch.tensor(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64
    )
    matrix = torch.matrix_exp(angle * generator)
    packed = RepresentationMatrix(Irreps("1x1o"))(matrix)
    gradient = torch.autograd.grad(packed.sum(), angle, create_graph=True)[0]
    hessian = torch.autograd.grad(gradient, angle)[0]
    torch.testing.assert_close(gradient, angle.new_tensor(0))
    torch.testing.assert_close(hessian, angle.new_tensor(-2))


@pytest.mark.equivariance
@pytest.mark.compile
@pytest.mark.cuda
def test_cached_matrix_builder_cuda_fullgraph_reload_and_hvps(dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    bases, signs, angles, points = _inputs(dtype, "cuda", True)
    builder = RepresentationMatrix(Irreps(SPEC)).cuda()
    restored = copy.deepcopy(builder)
    restored.load_state_dict(builder.state_dict())
    action = RepresentationAction(ChanneledIrreps(Irreps(SPEC), 8))
    harmonics = SphericalHarmonics(3).cuda()

    def native(a, p):
        matrix = _matrices(bases, signs, a)
        return action(
            _features(matrix, p, signs, source=False, harmonics=harmonics),
            restored(matrix),
        )

    expected = _features(_matrices(bases, signs, angles), points, signs, source=True)
    compiled = torch.compile(native, fullgraph=True)
    actual = compiled(angles, points)
    _compare(
        expected, actual, "compiled matrix-chart SH action", representation_axes=(-2,)
    )
    probe = torch.randn_like(expected)
    ga, gb = [
        torch.autograd.grad(_loss(value, probe), (angles, points))
        for value in (expected, actual)
    ]
    for left, right in zip(ga, gb):
        _compare(
            left, right, "compiled matrix-chart gradient", representation_axes=(-1,)
        )

    def materialized(a, p, da, dp):
        gradient = torch.func.grad(
            lambda x, y: _loss(native(x, y), probe), argnums=(0, 1)
        )

        def directional(x, y):
            ga, gp = gradient(x, y)
            return (ga * da).sum() + (gp * dp).sum()

        return torch.func.grad(directional, argnums=(0, 1))(a, p)

    compiled_hvp = torch.compile(materialized, fullgraph=True)
    reference = _features(_matrices(bases, signs, angles), points, signs, source=True)
    gradients = torch.autograd.grad(
        _loss(reference, probe), (angles, points), create_graph=True
    )
    for _ in range(3):
        directions = (torch.randn_like(angles), torch.randn_like(points))
        expected_hvp = torch.autograd.grad(
            sum((g * d).sum() for g, d in zip(gradients, directions)),
            (angles, points),
            retain_graph=True,
        )
        # The nested grad already materializes second derivatives. These arguments
        # are evaluation points; no third-order AOT backward is requested.
        eager_hvp = materialized(angles.detach(), points.detach(), *directions)
        for left, right in zip(expected_hvp, eager_hvp):
            _compare(
                left,
                right,
                "eager materialized matrix-chart HVP",
                second=True,
                representation_axes=(-1,),
            )
        actual_hvp = compiled_hvp(angles.detach(), points.detach(), *directions)
        for left, right in zip(expected_hvp, actual_hvp):
            _compare(
                left,
                right,
                "compiled matrix-chart joint HVP",
                second=True,
                representation_axes=(-1,),
            )
