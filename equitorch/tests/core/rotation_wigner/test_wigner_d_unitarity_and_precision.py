"""Tests for primitives/wigner_d.py — WignerD（Cayley-Klein 摊平 D_flat）。"""

from equitorch.tests.utils.symmetry import assert_equivariant
import torch
import pytest
from equitorch import Irreps
from equitorch.core.wigner_d import WignerD
from equitorch.tests.utils.phase3.wigner_d import _flat_to_dense

class TestWignerDFlat:
    """摊平 D_flat 格式（§2.0）。"""


    @pytest.mark.unit
    def test_identity(self):
        q = torch.tensor([[1.0, 0, 0, 0]])
        D = WignerD(lmax=3)(q)
        I_flat = torch.cat([torch.eye(2*l+1).reshape(-1) for l in range(4)])
        assert (D.squeeze(0) - I_flat).abs().max() < 1e-5

    @pytest.mark.unit
    def test_unitarity(self):
        ir = Irreps('1x0e + 1x1o')
        q = torch.randn(5, 4)
        D = WignerD(lmax=1, irreps=ir)(q)
        D_dense = _flat_to_dense(D, ir)
        I = torch.eye(ir.dim).unsqueeze(0)
        assert (D_dense @ D_dense.transpose(-1, -2) - I).abs().max() < 1e-4

    @pytest.mark.unit
    def test_high_l_fp64(self):
        ir = Irreps('1x3e + 1x4e + 1x5e + 1x6e')
        q = torch.randn(2, 4, dtype=torch.float64)
        D = WignerD(lmax=6, irreps=ir)(q)
        D_dense = _flat_to_dense(D, ir)
        I = torch.eye(ir.dim, dtype=torch.float64).unsqueeze(0)
        assert_equivariant(D_dense @ D_dense.transpose(-1, -2),
                           I.expand_as(D_dense), atol=1e-9, rtol=1e-9)





class TestHighOrder:
    """高阶内容：lmax=6 等变性、fp64 数值对拍。"""


    @pytest.mark.unit
    def test_lmax6_fp64_unitarity(self):
        """l_max=6 fp64 全块酉性。"""
        calc = WignerD(lmax=6)
        q = torch.randn(3, 4, dtype=torch.float64)
        D = calc(q)
        ir = Irreps('1x0e+1x1e+1x2e+1x3e+1x4e+1x5e+1x6e')
        D_dense = _flat_to_dense(D, ir)
        I = torch.eye(ir.dim, dtype=torch.float64).unsqueeze(0)
        assert (D_dense @ D_dense.transpose(-1, -2) - I).abs().max() < 1e-4

