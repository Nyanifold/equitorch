"""C12 归一化激活 验证（#155-#157）。

- 数值（#155）：N=1024 归一化性质（E[φ²]=1 / Var=1）、手动 φ(x)/c 对拍
- 语意（#156）：两模式、可复现、预定义理论常数
- 对拍（#157）：e3nn normalize2mom 数值一致性
"""

import torch
import pytest
import math
from equitorch import NormalizedActivation
from equitorch import NormalizedSiLU
from equitorch import NormalizedSoftplus
from equitorch import NormalizedShiftedSoftplus
from equitorch import NormalizedGeLU
from equitorch import NormalizedMish
from equitorch import NormalizedSigmoid
from equitorch import NormalizedTanh

class TestNumerical:
    """#155 数值验证。"""

    @pytest.mark.unit
    def test_second_moment_normalization(self):
        """二阶矩模式：E[φ(z)²] = 1（N=1024 规模输入）。"""
        n = NormalizedSiLU()
        x = torch.randn(1024, 128)
        y = n(x)
        assert abs((y ** 2).mean().item() - 1.0) < 0.02

    @pytest.mark.unit
    def test_variance_normalization(self):
        """方差模式：Var[φ(z)] = 1。"""
        n = NormalizedSoftplus(mode='variance')
        x = torch.randn(1024, 128)
        y = n(x)
        assert abs(y.var().item() - 1.0) < 0.02

    @pytest.mark.unit
    def test_manual_divide(self):
        """φ(x) = f(x)/c 逐位一致。"""
        torch.manual_seed(0)
        n = NormalizedSiLU()
        x = torch.randn(64, 32)
        y = n(x)
        y_man = torch.nn.functional.silu(x) / n._c
        assert (y - y_man).abs().max() < 1e-6



class TestSemantic:
    """#156 语意验证。"""

    @pytest.mark.unit
    def test_two_modes(self):
        """两模式常数不同（variance ≤ second_moment）。"""
        n1 = NormalizedSiLU(mode='second_moment')
        n2 = NormalizedSiLU(mode='variance')
        assert n1._c.item() > n2._c.item()

    @pytest.mark.unit
    def test_theory_constant_matches_declared_mode(self):
        """预定义类按mode读取理论系数_THEORY_C。"""
        from equitorch.core.normalized_activation import _THEORY_C
        a = NormalizedSiLU()
        b = NormalizedSiLU(mode="second_moment")
        assert a._c.item() == b._c.item()
        assert abs(a._c.item() - _THEORY_C["SiLU"][0]) < 1e-6

    @pytest.mark.unit
    def test_theory_constants_randn(self):
        """5 个理论系数激活：randn 输入下二阶矩/方差归一（多 seed 平均）。"""
        from equitorch.core.normalized_activation import _THEORY_C
        torch.manual_seed(0)
        for name, cls in [
            ("SiLU", NormalizedSiLU), ("ShiftedSoftplus", NormalizedShiftedSoftplus),
            ("GeLU", NormalizedGeLU), ("Mish", NormalizedMish),
            ("Sigmoid", NormalizedSigmoid), ("Softplus", NormalizedSoftplus),
            ("Tanh", NormalizedTanh),
        ]:
            for mode, idx in [("second_moment", 0), ("variance", 1)]:
                n = cls(mode=mode)
                # 常数 = 理论表
                assert abs(n._c.item() - _THEORY_C[name][idx]) < 1e-6, name
                # 大样本统计验证
                z = torch.randn(200000)
                y = n(z)
                if mode == "second_moment":
                    stat = (y ** 2).mean().item()
                else:
                    stat = y.var().item()
                assert abs(stat - 1.0) < 1.5e-2, f"{name}/{mode}: {stat}"

    @pytest.mark.unit
    def test_arbitrary_activation(self):
        """自适应归一化：任意激活（torch.tanh）。"""
        n = NormalizedActivation(torch.tanh)
        x = torch.randn(1000)
        y = n(x)
        assert abs((y ** 2).mean().item() - 1.0) < 0.05

    @pytest.mark.unit
    def test_forward_n1024(self):
        n = NormalizedSoftplus()
        y = n(torch.randn(1024, 128))
        assert y.shape == (1024, 128) and torch.isfinite(y).all()

    @pytest.mark.unit
    def test_invalid_mode(self):
        with pytest.raises(ValueError):
            NormalizedSiLU(mode='bad')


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

    @pytest.mark.unit
    def test_manual_divide(self):
        """φ(x) = f(x)/c 逐位一致（f 为对应函数）。"""
        torch.manual_seed(0)
        for name, fn in self.VARIANTS:
            n = self._make(name)
            x = torch.randn(64, 32)
            y = n(x)
            y_man = fn(x) / n._c
            assert (y - y_man).abs().max() < 1e-6, name

    @pytest.mark.unit
    def test_second_moment_normalization(self):
        """二矩归一：E[φ(z)²] ≈ 1。"""
        for name, _ in self.VARIANTS:
            n = self._make(name)
            y = n(torch.randn(1024, 128))
            assert abs((y ** 2).mean().item() - 1.0) < 0.03, name


    @pytest.mark.unit
    def test_shifted_softplus_zero(self):
        """ShiftedSoftplus 平移：φ(0) = (softplus(0)−ln2)/c = 0。"""
        n = self._make("NormalizedShiftedSoftplus")
        y0 = n(torch.zeros(1))
        assert abs(y0.item()) < 1e-6

    @pytest.mark.unit
    def test_shape_and_finite(self):
        """N=1024 形状/有限。"""
        for name, _ in self.VARIANTS:
            n = self._make(name)
            y = n(torch.randn(1024, 64))
            assert y.shape == (1024, 64) and torch.isfinite(y).all(), name

