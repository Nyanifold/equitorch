"""边方向和特征随 SO(3) 旋转，路径权重为不变量。"""

from equitorch.tests.utils.symmetry import dtype as dtype, device as device
import pytest
import torch
from equitorch import AlignedSO3Convolution
from equitorch import ChanneledIrreps
from equitorch import Irreps
from equitorch import SphericalHarmonics
from equitorch import TensorProduct
from equitorch.tests.utils.phase3.aligned_convolution import _compare

@pytest.mark.equivariance
@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("batched", [False, True])
def test_aligned_u1u_round_trip_and_gradients(sparse, batched, dtype, device):
    torch.manual_seed(917)
    source = Irreps("2x0+2x1+1x2")
    edge = Irreps("1x0+1x1+1x2+1x3+1x4")
    target = Irreps("1x0+1x1+2x2+1x3")
    channels = 3
    args = (ChanneledIrreps(source, channels), edge, ChanneledIrreps(target, channels))
    paths = [(0, 0, 0), (1, 1, 1), (2, 2, 2)] if sparse else None
    aligned = AlignedSO3Convolution(*args, paths=paths).to(device=device, dtype=dtype)
    direct = TensorProduct(
        *args, mode="u1u", internal_weights=False, paths=paths
    ).to(device=device, dtype=dtype)
    x = torch.randn(5, source.dim, channels, device=device, dtype=dtype, requires_grad=True)
    r = torch.randn(5, 3, device=device, dtype=dtype, requires_grad=True)
    shape = (channels, len(direct.weight_paths))
    w = torch.randn(
        (5, *shape) if batched else shape, device=device, dtype=dtype, requires_grad=True
    )
    harmonics = SphericalHarmonics(edge.lmax).to(device=device, dtype=dtype)(r)
    local = aligned.to_so2_weights(w)
    _compare(w, aligned.to_so3_weights(local), (), "path weight round trip")
    first, second = direct(x, harmonics, w), aligned(x, r, local)
    _compare(first, second, (-2,), "output")
    gradients = [torch.autograd.grad(value.square().sum(), (x, r, w))
                 for value in (first, second)]
    for left, right, axes, name in zip(
        *gradients, ((-2,), (-1,), ()), ("feature gradient", "edge gradient", "weight gradient")
    ):
        _compare(left, right, axes, name, gradient=True)
    if sparse:
        with pytest.raises(ValueError, match="path constraints"):
            aligned.to_so3_weights(torch.ones_like(local))

