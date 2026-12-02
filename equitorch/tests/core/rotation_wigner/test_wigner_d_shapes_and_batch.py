"""Tests for primitives/wigner_d.py — WignerD（Cayley-Klein 摊平 D_flat）。"""

import torch
import pytest
from equitorch import Irreps
from equitorch.core.wigner_d import WignerD
from equitorch.tests.utils.phase3.wigner_d import _flat_to_dense

class TestWignerDFlat:
    """摊平 D_flat 格式（§2.0）。"""

    @pytest.mark.unit
    def test_flat_shape(self):
        calc = WignerD(lmax=3)
        q = torch.randn(5, 4)
        D = calc(q)
        assert D.shape == (5, 1 + 9 + 25 + 49)








class TestWignerDNontrivial:
    """#147 goal 非平凡：N=1024 多四元数批量 + 多 l + 数值/语意/等变/对拍。"""

    @pytest.mark.unit
    def test_n1024_forward(self):
        """N=1024 批量四元数（l=1..7）前向形状 + 有限性 + 酉性。"""
        calc = WignerD(lmax=7)
        q = torch.randn(1024, 4)
        q = q / q.norm(dim=-1, keepdim=True)
        D = calc(q)
        assert D.shape == (1024, 1 + 9 + 25 + 49 + 81 + 121 + 169 + 225)
        assert torch.isfinite(D).all()
        # 逐样本酉性（抽样）
        ir_all = Irreps('+'.join(f'1x{l}' for l in range(calc.lmax + 1)))
        for i in range(0, 1024, 128):
            Dd = _flat_to_dense(D[i], ir_all)
            assert (Dd @ Dd.T - torch.eye(Dd.shape[0])).abs().max() < 1e-4



