"""Explicit aligned feature/matrix layouts retain all geometric derivatives.

Global features carry O(3)/SO(3); retained local coefficients only SO(2).
Copies/channels/focus are invariant. Dense matrices carry two coefficient
axes, gradients/HVPs the corresponding dual action. Full matrices are live
math inputs including off-block entries; compact formats declare block action.
"""

import copy

import pytest
import torch

from equitorch import Irreps, ChanneledIrreps, SO3ToSO2Aligned, SO2AlignedToSO3
from equitorch.irreps import SphericalLayout
from equitorch.core.rotation import RotationBlockPlan
from equitorch.core.rotation import representation_from_matrix
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.equivariance
@pytest.mark.parametrize("order", ["l_major", "m_block", "m_negative"])
@pytest.mark.parametrize("M", [0, 1, 2])
def test_full_aligned_preserves_arbitrary_matrix_derivatives(order, M, dtype, device):
    torch.manual_seed(477)
    irreps = Irreps("2x0e+2x1o+1x1e+2x2e")
    layout = SphericalLayout.from_irreps(irreps, M, order=order)
    f = SO3ToSO2Aligned(
        ChanneledIrreps(irreps, 3), M, order=order, matrix_format="full"
    ).to(device)
    b = SO2AlignedToSO3(
        ChanneledIrreps(irreps, 3), M, order=order, matrix_format="full"
    ).to(device)
    index = torch.tensor(layout.full_indices, device=device)
    x = (
        torch.randn(4, irreps.dim, 3, dtype=dtype, device=device) * 0.2
    ).requires_grad_()
    matrix = (
        torch.randn(4, irreps.dim, irreps.dim, dtype=dtype, device=device) * 0.1
    ).requires_grad_()
    inverse = (torch.randn_like(matrix) * 0.1).requires_grad_()

    def source(a, D, backward_matrix):
        # Definition: full action then retained projection; lift embeds omitted
        # coefficients as zeros before applying the supplied inverse operator.
        local = (D @ a).index_select(-2, index)
        embed = local.new_zeros(4, irreps.dim, 3).index_copy(-2, index, local)
        return local, backward_matrix @ embed

    def target(a, D, backward_matrix):
        local = f(a, D)
        return local, b(local, backward_matrix)

    a, c = source(x, matrix, inverse), target(x, matrix, inverse)
    for u, v in zip(a, c):
        _compare(u, v, "full aligned definition", representation_axes=(-2,))
    probes = tuple(torch.randn_like(y) for y in a)

    def loss(out):
        return (
            sum((y * p).sum() for y, p in zip(out, probes)) / 20
        ).sin() + 0.03 * sum(y.square().sum() for y in out)

    vars = (x, matrix, inverse)
    ga = torch.autograd.grad(loss(a), vars, create_graph=True)
    gb = torch.autograd.grad(loss(c), vars, create_graph=True)
    for i, (u, v) in enumerate(zip(ga, gb)):
        _compare(
            u,
            v,
            "full aligned geometry gradient",
            representation_axes=(-2,) if i == 0 else (-2, -1),
        )
    for _ in range(3):
        tangent = tuple(torch.randn_like(v) * 0.1 for v in vars)
        ha, hb = [
            torch.autograd.grad(
                sum((g * t).sum() for g, t in zip(grad, tangent)),
                vars,
                retain_graph=True,
            )
            for grad in (ga, gb)
        ]
        for i, (u, v) in enumerate(zip(ha, hb)):
            _compare(
                u,
                v,
                "full aligned geometry 3HVP",
                second=True,
                representation_axes=(-2,) if i == 0 else (-2, -1),
            )
    # Identity matrices also prove the omitted-component zero embedding law.
    eye = torch.eye(irreps.dim, dtype=dtype, device=device).expand(4, -1, -1)
    restored = b(f(x, eye), eye)
    expected = torch.zeros_like(x).index_copy(-2, index, x.index_select(-2, index))
    _compare(
        expected,
        restored,
        "aligned truncation zero embedding",
        representation_axes=(-2,),
    )


@pytest.mark.equivariance
@pytest.mark.parametrize("order", ["m_block", "m_negative"])
@pytest.mark.parametrize("M", [0, 1, 2])
def test_declared_compact_matrix_formats_and_views(order, M, dtype, device):
    torch.manual_seed(488)
    irreps = Irreps("2x0+2x1+1x2")
    spec = ChanneledIrreps(irreps, 3)
    R = symmetry.rotation_matrix(dtype, device).unsqueeze(0).expand(4, -1, -1)
    packed = representation_from_matrix(irreps, R)
    F, backward_matrix = RotationBlockPlan(irreps, M).to(dtype=dtype, device=device)(packed)
    compact_f = representation_from_matrix(irreps, R, mmax=M, flat=True)
    compact_i = representation_from_matrix(irreps, R, mmax=M, inverse=True, flat=True)
    x = torch.randn(4, irreps.dim, 3, dtype=dtype, device=device) * 0.2
    f = SO3ToSO2Aligned(spec, M, order=order).to(device)
    inv = SO2AlignedToSO3(spec, M, order=order).to(device)
    ff = SO3ToSO2Aligned(spec, M, order=order, matrix_format="packed").to(device)
    ii = SO2AlignedToSO3(spec, M, order=order, matrix_format="packed").to(device)
    y = f(x, F)
    _compare(y, ff(x, compact_f), "declared compact forward", representation_axes=(-2,))
    _compare(
        inv(y, backward_matrix),
        ii(y, compact_i),
        "declared compact inverse",
        representation_axes=(-2,),
    )
    _compare(copy.deepcopy(f)(x, F), y, "aligned deepcopy", representation_axes=(-2,))
    with pytest.raises(ValueError, match="matrix"):
        f(x, compact_f)
    with pytest.raises(ValueError, match="matrix"):
        ff(x, F)
    with pytest.raises(ValueError, match="features"):
        f(x[..., 0], F)
    plain = SO3ToSO2Aligned(irreps, M, order=order).to(device)
    _compare(
        plain(x[..., 0], F), y[..., 0], "plain aligned C1", representation_axes=(-1,)
    )
    with pytest.raises(ValueError, match="features"):
        plain(x, F)


@pytest.mark.equivariance
@pytest.mark.parametrize("matrix_format", ["dense", "packed", "full"])
def test_aligned_empty_batch_typed_channels(matrix_format, dtype, device):
    irreps = Irreps("2x0+1x1+2x2")
    f = SO3ToSO2Aligned(ChanneledIrreps(irreps, 3), 1, matrix_format=matrix_format).to(
        device
    )
    b = SO2AlignedToSO3(ChanneledIrreps(irreps, 3), 1, matrix_format=matrix_format).to(
        device
    )
    x = torch.empty(0, irreps.dim, 3, dtype=dtype, device=device, requires_grad=True)
    shapes = {
        "dense": (
            (f.dim_red_irrep, f.dim_full_irrep),
            (f.dim_full_irrep, f.dim_red_irrep),
        ),
        "packed": ((f.flat_numel_fwd,), (f.flat_numel_inv,)),
        "full": ((irreps.dim, irreps.dim),) * 2,
    }
    matrices = [
        torch.empty(0, *s, dtype=dtype, device=device, requires_grad=True)
        for s in shapes[matrix_format]
    ]
    y = b(f(x, matrices[0]), matrices[1])
    assert y.shape == x.shape
    grad = torch.autograd.grad(y.sum(), (x, *matrices), create_graph=True)
    hvp = torch.autograd.grad(sum(v.square().sum() for v in grad), (x, *matrices))
    assert all(v.numel() == 0 for v in (*grad, *hvp))


@pytest.mark.equivariance
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("order", ["m_block", "m_negative"])
def test_full_aligned_default_fullgraph(order, dtype):
    torch.manual_seed(501)
    irreps = Irreps("2x0+2x1+1x2")
    spec = ChanneledIrreps(irreps, 3)
    f = SO3ToSO2Aligned(spec, 1, order=order, matrix_format="full").cuda()
    inv = SO2AlignedToSO3(spec, 1, order=order, matrix_format="full").cuda()
    x = (
        torch.randn(4, irreps.dim, 3, dtype=dtype, device="cuda", requires_grad=True)
        * 0.1
    )
    R = (
        torch.randn(
            4, irreps.dim, irreps.dim, dtype=dtype, device="cuda", requires_grad=True
        )
        * 0.1
    )

    def call(a, D):
        return inv(f(a, D), D.transpose(-1, -2))

    torch._dynamo.reset()
    compiled = torch.compile(call, fullgraph=True, dynamic=False)
    compiled(x, R)
    a, b = call(x, R), compiled(x, R)
    _compare(a, b, "aligned fullgraph output", representation_axes=(-2,))
    ga = torch.autograd.grad(a.square().sum(), (x, R))
    gb = torch.autograd.grad(b.square().sum(), (x, R))
    for i, (u, v) in enumerate(zip(ga, gb)):
        _compare(
            u,
            v,
            "aligned fullgraph input/matrix gradient",
            representation_axes=(-2,) if i == 0 else (-2, -1),
        )
