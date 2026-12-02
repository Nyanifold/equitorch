"""Tests for primitives/normalization.py — C13 EquivariantNorm."""

from equitorch.tests.utils.symmetry import assert_equivariant
import pytest
import torch
from equitorch import Irreps
from equitorch import EquivariantNorm
from equitorch.irreps import ChanneledIrreps

class TestEquivariantNormNontrivial:
    """#159-#162 goal 非平凡：N=1024、非平凡 irreps/channel、四验证。"""





    @pytest.mark.equivariance
    def test_equivariance(self):
        """旋转两路径（归一化等变）。"""
        torch.manual_seed(0)
        import equitorch.tests.utils.tensor_dot_helpers as ttd

        ir = Irreps("4x0+2x1+1x2")
        C = 16
        norm = EquivariantNorm(ChanneledIrreps(ir, C), kind="layer_rms")
        x = torch.randn(4, 15, C)
        ang = (torch.tensor([0.7]), torch.tensor([1.2]), torch.tensor([0.3]))
        D = ttd._rot(ir, ang)
        path1 = ttd._rotate(norm(x), ir, C, D)
        path2 = norm(ttd._rotate(x, ir, C, D))
        assert_equivariant(path1, path2, atol=0.0002, rtol=0.0)

