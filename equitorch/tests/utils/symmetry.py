"""Independent tensor actions and non-cancelling symmetry assertions.

All feature blocks use `(..., m, mul, C)` storage. The group acts on m;
copies, channels, learned intertwiner weights and invariant gates are fixed.
For an invariant scalar loss, input gradients transform like the inputs and
the Hessian transforms on both feature indices.
"""

from functools import lru_cache
import math

import pytest
import torch

from equitorch.irreps import Irreps
from equitorch.core.rotation import representation_from_matrix


@pytest.fixture(params=[torch.float32, torch.float64], scope="module")
def dtype(request):
    return request.param


@pytest.fixture(params=["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(),
                                     reason="CUDA is unavailable")
)], scope="module")
def device(request):
    return request.param


@pytest.fixture(params=["so3", "o3"], scope="module")
def irreps(request):
    return Irreps("2x0+3x1+2x2" if request.param == "so3" else
                  "2x0e+2x0o+3x1e+2x1o+2x2e")


def rotation_matrix(dtype=torch.float64, device="cpu", angle=0.731,
                    axis=(2.0, -3.0, 5.0)):
    """Return a proper, non-axis-aligned rotation without changing RNG state."""
    axis = torch.tensor(axis, dtype=dtype, device=device)
    axis = axis / torch.linalg.vector_norm(axis)
    x, y, z = axis.unbind()
    zero = x * 0
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero)).reshape(3, 3)
    eye = torch.eye(3, dtype=dtype, device=device)
    return eye + math.sin(angle) * skew + (1 - math.cos(angle)) * (skew @ skew)


@lru_cache(maxsize=256)
def _blocks(spec, dtype, device, improper, element):
    irreps = Irreps(spec)
    angle, axis = [(0.731, (2.0, -3.0, 5.0)),
                   (1.213, (-4.0, 1.0, 2.0)),
                   (math.pi, (1.0, 2.0, -1.0))][element]
    matrix = rotation_matrix(dtype, device, angle, axis)
    if improper:
        matrix = -matrix
    flat = representation_from_matrix(irreps, matrix.unsqueeze(0))[0]
    blocks = []
    offset = 0
    for _, ir in irreps:
        blocks.append(flat[offset:offset + ir.dim**2].reshape(ir.dim, ir.dim))
        offset += ir.dim**2
    return tuple(blocks)


def rotate_features(x, irreps, *, improper=False, element=0):
    """Apply O(3)/SO(3) to (N,D) or (N,D,C), without using Action.forward."""
    irreps = Irreps(irreps)
    flat = x.ndim == 2
    value = x.unsqueeze(-1) if flat else x
    assert value.ndim == 3 and value.shape[1] == irreps.dim
    pieces = []
    offset = 0
    for (mul, ir), matrix in zip(
        irreps, _blocks(str(irreps), x.dtype, str(x.device), improper, element)
    ):
        block = value[:, offset:offset + mul * ir.dim].reshape(
            value.shape[0], ir.dim, mul, value.shape[-1]
        )
        pieces.append(torch.einsum("ij,njkc->nikc", matrix, block).reshape(
            value.shape[0], mul * ir.dim, value.shape[-1]
        ))
        offset += mul * ir.dim
    result = torch.cat(pieces, dim=1)
    return result.squeeze(-1) if flat else result


def rotate_so2(x, irreps, angle=0.731):
    """Rotate every cos/sin pair by m*angle; all copies/channels stay fixed."""
    flat = x.ndim == 2
    value = x.unsqueeze(-1) if flat else x
    assert value.ndim == 3 and value.shape[1] == irreps.dim
    pieces = []
    offset = 0
    for mul, ir in irreps:
        block = value[:, offset:offset + mul * ir.dim]
        if ir.m == 0:
            pieces.append(block)
        else:
            cosine, sine = block[:, :mul], block[:, mul:]
            c, s = math.cos(ir.m * angle), math.sin(ir.m * angle)
            pieces.append(torch.cat((c * cosine - s * sine,
                                     s * cosine + c * sine), dim=1))
        offset += mul * ir.dim
    result = torch.cat(pieces, dim=1)
    return result.squeeze(-1) if flat else result


def assert_equivariant(actual, expected, *, atol=None, rtol=None):
    """Check prescribed mean/L2 error plus worst sample/channel L2 error.

    Inputs are (N,D,C), (N,D), or scalar outputs (N,). Flattened feature
    callers must restore their explicit channel dimension before calling.
    The second check prevents cancellation across samples and channels.
    """
    assert actual.shape == expected.shape
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    if atol is None:
        atol = 2e-5 if actual.dtype == torch.float32 else 2e-10
    if rtol is None:
        rtol = 2e-5 if actual.dtype == torch.float32 else 2e-10
    if actual.ndim == 1:
        actual, expected = actual[:, None, None], expected[:, None, None]
    elif actual.ndim == 2:
        actual, expected = actual.unsqueeze(-1), expected.unsqueeze(-1)
    assert actual.ndim == 3
    difference = actual - expected
    averaged_error = torch.linalg.vector_norm(difference.mean(dim=(0, 2)))
    averaged_scale = torch.linalg.vector_norm(expected.mean(dim=(0, 2)))
    assert averaged_error <= atol + rtol * averaged_scale, (
        f"mean/L2 error={averaged_error.item():.3e}"
    )
    errors = torch.linalg.vector_norm(difference, dim=1)
    scales = torch.linalg.vector_norm(expected, dim=1)
    assert torch.all(errors <= atol + rtol * scales), (
        f"worst sample/channel L2 error={errors.max().item():.3e}"
    )
