"""C12 归一化激活 验证（#155-#157）。

- 数值（#155）：N=1024 归一化性质（E[φ²]=1 / Var=1）、手动 φ(x)/c 对拍
- 语意（#156）：两模式、可复现、预定义理论常数
- 对拍（#157）：e3nn normalize2mom 数值一致性
"""

import torch
import pytest
import math
from equitorch import NormalizedSoftplus

class TestNumerical:
    """#155 数值验证。"""




    @pytest.mark.higher_ad
    def test_second_order(self):
        """前向+反向（可微）。"""
        n = NormalizedSoftplus()
        x = torch.randn(64, 16, requires_grad=True)
        y = n(x)
        g = torch.autograd.grad(y.sum(), x, create_graph=True)[0]
        assert torch.isfinite(g).all()
        second = torch.autograd.grad(g.sum(), x)[0]
        sigmoid = torch.sigmoid(x.detach())
        expected = sigmoid * (1 - sigmoid) / n._c
        assert torch.linalg.vector_norm(second) > 1e-3
        torch.testing.assert_close(second, expected)


class TestPredefinedVariants:
    """2026-08-12：自归一化 ShiftedSoftplus / GeLU / Mish / Sigmoid。"""

    VARIANTS = [
        ("NormalizedShiftedSoftplus",
         lambda x: torch.nn.functional.softplus(x) - math.log(2.0)),
        ("NormalizedGeLU", torch.nn.functional.gelu),
        ("NormalizedMish", torch.nn.functional.mish),
        ("NormalizedSigmoid", torch.sigmoid),
    ]

    def _make(self, name, mode='second_moment'):
        return getattr(__import__('equitorch', fromlist=[name]), name)(mode=mode)



    @pytest.mark.higher_ad
    def test_differentiable(self):
        """前向+反向（可微）。"""
        for name, _ in self.VARIANTS:
            n = self._make(name)
            x = torch.randn(64, 16, requires_grad=True)
            g = torch.autograd.grad(n(x).sum(), x)[0]
            assert torch.isfinite(g).all(), name



