"""Tests for primitives/radials.py — C15 RadialBasis, C16 scalar cutoffs."""

import pytest
import torch
from equitorch import PolynomialCutoff
from equitorch import C3Cutoff
from equitorch import CosineCutoff

class TestCutoffFunctions:
    """C16 四个 cutoff 类（2026-08-11：不同类 + 纯权重函数 + r_max 参数）。"""

    @pytest.mark.unit
    def test_endpoints(self):
        for cls in (PolynomialCutoff, C3Cutoff, CosineCutoff):
            cutoff = cls(5.0)
            r0 = torch.tensor([0.0]); r5 = torch.tensor([5.0])
            assert abs(cutoff(r0)[0].item() - 1.0) < 1e-10, cls
            assert abs(cutoff(r5)[0].item()) < 1e-10, cls

    @pytest.mark.unit
    def test_types(self):
        for cls in (PolynomialCutoff, C3Cutoff, CosineCutoff):
            c = cls(5.0)
            r = torch.linspace(0, 5, 20)
            y = c(r)  # 纯权重：标量→标量，同形状
            assert y.shape == r.shape
            assert y[-1].abs() < 1e-10, f"{cls}: not zero at r_max"
            assert (y[0] - 1.0).abs() < 1e-3, f"{cls}: not 1 at r=0"

    @pytest.mark.unit
    def test_r_max_optional(self):
        """r_max 可选传入进行归一化（r_max 处衰减为 0）。"""
        r = torch.linspace(0, 3, 7)
        for cls in (PolynomialCutoff, C3Cutoff, CosineCutoff):
            c = cls(r_max=3.0)
            y = c(r)
            assert y.shape == r.shape
            assert y[-1].abs() < 1e-10  # r=r_max → 0

    @pytest.mark.unit
    def test_arbitrary_shape(self):
        """任意形状标量 → 同形状权重（非作用，纯边权重）。"""
        c = PolynomialCutoff(5.0)
        for shape in [(2,), (2, 1), (3, 4)]:
            r = torch.rand(shape) * 5.0
            y = c(r)
            assert y.shape == shape
            assert torch.isfinite(y).all()
        # 乘法是调用方组合：x * env(r)
        r = torch.tensor([2.5, 5.0])
        feat = torch.ones(2, 4)
        y = feat * c(r).unsqueeze(-1)
        assert y.shape == (2, 4)
        assert y[1].abs().max() < 1e-10  # r=5 → 全 0


class TestRadialBasisN1024:
    """goal 非平凡：N=1024 批量（C15/C16 标量域原语）。"""


    @pytest.mark.unit
    def test_cutoff_n1024(self):
        import torch
        torch.manual_seed(0)
        r = torch.rand(1024) * 5.0
        for cls in (PolynomialCutoff, C3Cutoff, CosineCutoff):
            e = cls(5.0)
            v = e(r)  # 纯权重：标量→标量（2026-08-11）
            assert v.shape == (1024,) and torch.isfinite(v).all()
            assert v.max().item() <= 1.0 and v.min().item() >= -1e-3
        # f(r_cut) = 0
        e = C3Cutoff(5.0)
        assert e(torch.full((1024,), 5.0)).abs().max() < 1e-6

