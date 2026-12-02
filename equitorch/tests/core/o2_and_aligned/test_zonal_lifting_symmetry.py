"""Local SO(2) zonal scalars lift to full global SO(3) coefficients.

Copies and channels are independent. Radial inputs are local m=0 coefficients,
matrix inputs carry global/local representation axes. Their gradients and joint
HVPs carry the dual actions. Errors retain coefficient L2 or matrix Frobenius.
Independent definitions below accompany actual-source full-model regressions.
"""

import copy

import pytest
import torch
from torch import nn

from equitorch import ChanneledIrreps, Irreps, SO2AlignedToSO3, SO3ToSO2Aligned
from equitorch.nn import lift_zonal
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


def _definition(radial, matrix, alignment):
    if alignment.matrix_format == "full":
        indices = []
        offset = 0
        for mu, ir in alignment.so3_irreps:
            indices.extend(offset + ir.l * mu + c for c in range(mu))
            offset += mu * ir.dim
        embedded = radial.new_zeros((*radial.shape[:-2], offset, radial.shape[-1]))
        embedded = embedded.index_copy(-2, torch.tensor(indices, device=radial.device), radial)
        return matrix @ embedded
    parts = []
    full = reduced = packed = zonal = 0
    for mu, ir in alignment.so3_irreps:
        retained = min(alignment.mmax, ir.l)
        count = 2 * retained + 1
        if alignment.matrix_format == "dense":
            column = matrix[..., full:full+ir.dim, reduced+retained]
        else:
            block = matrix[..., packed:packed+ir.dim*count].reshape(
                *matrix.shape[:-1], ir.dim, count
            )
            column = block[..., retained]
        values = radial[..., zonal:zonal+mu, :]
        parts.append((column[..., :, None, None] * values.unsqueeze(-3)).flatten(-3, -2))
        full += ir.dim
        reduced += count
        packed += ir.dim * count
        zonal += mu
    return torch.cat(parts, dim=-2)


@pytest.mark.equivariance
@pytest.mark.parametrize("spec,M", [("2x0+1x2", 0), ("1x0e+2x1o+1x2e", 1), ("1x0", 0)])
@pytest.mark.parametrize("format", ["dense", "packed", "full"])
def test_definition_joint_gradient_and_three_hvps(spec, M, format, dtype, device):
    alignment = SO2AlignedToSO3(
        ChanneledIrreps(Irreps(spec), 2), M, matrix_format=format,
    ).to(device)
    Z = alignment.layout.order_multiplicities[0]
    radial = torch.randn(2, 3, Z, 2, dtype=dtype, device=device).requires_grad_()
    shape = (
        (alignment.dim_full, alignment.dim_full) if format == "full"
        else (alignment.dim_full_irrep, alignment.dim_red_irrep) if format == "dense"
        else (alignment.flat_numel_inv,)
    )
    matrix = (torch.randn(2, 3, *shape, dtype=dtype, device=device) * .2).requires_grad_()
    expected = _definition(radial, matrix, alignment)
    actual = lift_zonal(radial, matrix, alignment)
    _compare(expected, actual, "zonal definition", representation_axes=(-2,))
    probe = torch.randn_like(expected)
    losses = [
        ((value * probe).sum() * .1).sin() + .03 * value.square().sum()
        for value in (expected, actual)
    ]
    grads = [torch.autograd.grad(loss, (radial, matrix), create_graph=True) for loss in losses]
    axes = [(-2,), (-1,) if format == "packed" else (-2, -1)]
    for a, b, axis in zip(*grads, axes):
        _compare(a, b, "zonal joint gradient", representation_axes=axis)
    for _ in range(3):
        directions = [torch.randn_like(v) * .1 for v in (radial, matrix)]
        hvps = [
            torch.autograd.grad(
                sum((g * v).sum() for g, v in zip(grad, directions)),
                (radial, matrix), retain_graph=True,
            )
            for grad in grads
        ]
        for a, b, axis in zip(*hvps, axes):
            _compare(a, b, "zonal three HVP", second=True, representation_axes=axis)
    assert lift_zonal(radial[:0], matrix[:0], alignment).shape == expected[:0].shape


class _Lift(nn.Module):
    def __init__(self):
        super().__init__()
        self.alignment = SO2AlignedToSO3(ChanneledIrreps(Irreps("2x0+1x2"), 2), 1)

    def forward(self, radial, matrix):
        return lift_zonal(radial, matrix, self.alignment)


@pytest.mark.equivariance
@pytest.mark.compile
def test_compile_export_joint_ad_and_reload(dtype, device):
    torch._dynamo.reset()
    try:
        module = _Lift().to(device)
        radial = torch.randn(3, 3, 2, dtype=dtype, device=device).requires_grad_()
        matrix = torch.randn(3, 6, 4, dtype=dtype, device=device).requires_grad_()
        compiled = torch.compile(module, fullgraph=True)
        exported = torch.export.export(module, (radial, matrix)).module()
        expected = module(radial, matrix)
        for candidate in (compiled, exported, copy.deepcopy(module)):
            candidate.load_state_dict(module.state_dict())
            actual = candidate(radial, matrix)
            _compare(expected, actual, "compiled zonal", representation_axes=(-2,))
            ga = torch.autograd.grad(module(radial, matrix).sin().sum(), (radial, matrix))
            gb = torch.autograd.grad(actual.sin().sum(), (radial, matrix))
            for a, b, axes in zip(ga, gb, [(-2,), (-2, -1)]):
                _compare(a, b, "compiled zonal joint AD", representation_axes=axes)
        assert compiled(radial[:0], matrix[:0]).shape == (0, 7, 2)
    finally:
        torch._dynamo.reset()


@pytest.mark.equivariance
@pytest.mark.parametrize("problem", ["plain", "order", "channels", "copies", "integer", "direction"])
def test_invalid_declared_storage(problem):
    irreps = Irreps("1x0+1x1")
    alignment = SO2AlignedToSO3(
        irreps if problem == "plain" else ChanneledIrreps(irreps, 2), 1,
        order="l_major" if problem == "order" else "m_block",
    )
    radial = torch.randn(3, 2, 2)
    if problem == "channels":
        radial = radial[..., :1]
    elif problem == "copies":
        radial = radial[:, :1]
    elif problem == "integer":
        radial = radial.long()
    elif problem == "direction":
        alignment = SO3ToSO2Aligned(ChanneledIrreps(irreps, 2), 1)
    with pytest.raises(ValueError):
        lift_zonal(radial, torch.randn(3, 4, 4), alignment)
