"""边方向和特征随 SO(3) 旋转，路径权重为不变量。"""

import pytest
import torch
from equitorch import AlignedSO3Convolution
from equitorch import SphericalHarmonics
from equitorch import TensorProduct
from equitorch.tests.utils.phase3.aligned_convolution import _compare

@pytest.mark.contract
def test_aligned_u1u_rejects_nonunique_inverse():
    aligned = AlignedSO3Convolution("1x0", "2x0", "1x0")
    weights = aligned.to_so2_weights(torch.ones(1, 2))
    with pytest.raises(ValueError, match="unique inverse"):
        aligned.to_so3_weights(weights)


@pytest.mark.contract
def test_explicit_copy_paths_norm_harmonics_and_empty_edges():
    source, edge, target = "2x1", "1x0+1x2", "2x1"
    paths = [(0, 1, 1), (1, 0, 0)]
    aligned = AlignedSO3Convolution(
        source, edge, target, copy_paths=paths, normalization="norm"
    ).double()
    direct = TensorProduct(
        source, edge, target, mode="u1u", copy_paths=paths, internal_weights=False
    ).double()
    x = torch.arange(12, dtype=torch.float64).reshape(2, 6, 1)
    r = torch.tensor([[0., 0., 1.], [0., 0., -1.]], dtype=torch.float64)
    w = torch.tensor([[0.75, -0.25]], dtype=torch.float64)
    full_harmonics = SphericalHarmonics(2, normalization="norm")(r)
    harmonics = torch.cat((full_harmonics[:, :1], full_harmonics[:, 4:]), dim=-1)
    local = aligned.to_so2_weights(w)
    _compare(direct(x, harmonics, w), aligned(x, r, local), (-2,), "polar edges")
    assert aligned(x[:0], r[:0], local).shape == (0, 6, 1)

