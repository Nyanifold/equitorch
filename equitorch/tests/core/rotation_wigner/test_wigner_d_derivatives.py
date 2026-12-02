"""Tests for primitives/wigner_d.py — WignerD（Cayley-Klein 摊平 D_flat）。"""

import torch
import pytest
from equitorch.core.wigner_d import WignerD

class TestWignerDNontrivial:
    """#147 goal 非平凡：N=1024 多四元数批量 + 多 l + 数值/语意/等变/对拍。"""


    @pytest.mark.higher_ad
    def test_batch_grad(self):
        """批量四元数可微（反向）。"""
        calc = WignerD(lmax=3)
        q = torch.randn(256, 4, requires_grad=True)
        q = q / q.norm(dim=-1, keepdim=True)
        D = calc(q)
        g = torch.autograd.grad(D.sum(), q)[0]
        assert g.shape == q.shape and torch.isfinite(g).all()


