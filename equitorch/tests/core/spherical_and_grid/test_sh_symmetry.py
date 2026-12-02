"""Tests for SphericalHarmonics（l_max 构造，2026-08-10 用户确认接口）。"""

from equitorch.tests.utils.symmetry import assert_equivariant
import math
import torch
import pytest
from equitorch import Irreps
from equitorch import SphericalHarmonics
from equitorch.core.rotation import RepresentationMatrix
from equitorch.core.rotation import RepresentationAction

class TestSphericalHarmonicsEquivariance:
    """#145 等变：D·Y(r) = Y(R·r)（逐 l 块）。"""

    @pytest.mark.equivariance
    def test_equivariance(self):
        sh = SphericalHarmonics(l_max=4)
        y = sh(torch.randn(1, 3))  # 预热
        for l in range(5):
            ir = Irreps(f'1x{l}')
            alpha = torch.tensor([0.7]); beta = torch.tensor([1.2])
            gamma = torch.tensor([0.3])
            D = RepresentationMatrix(ir).from_eulers(
                alpha, beta, gamma).squeeze(0)
            act = RepresentationAction(ir)
            a, b, g = alpha.item(), beta.item(), gamma.item()
            Rz_a = torch.tensor([[math.cos(a), -math.sin(a), 0],
                                 [math.sin(a), math.cos(a), 0], [0, 0, 1]])
            Ry_b = torch.tensor([[math.cos(b), 0, math.sin(b)],
                                 [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
            Rz_g = torch.tensor([[math.cos(g), -math.sin(g), 0],
                                 [math.sin(g), math.cos(g), 0], [0, 0, 1]])
            R = Rz_a @ Ry_b @ Rz_g
            r = torch.randn(50, 3)
            r = r / r.norm(dim=-1, keepdim=True)
            yl = sh(r)[..., l * l: l * l + 2 * l + 1]
            path1 = act(yl, rep=D)
            path2 = sh(r @ R.T)[..., l * l: l * l + 2 * l + 1]
            assert_equivariant(path1, path2, atol=0.0002, rtol=0.0)

