"""Tests for primitives/radials.py — C15 RadialBasis, C16 scalar cutoffs."""

import pytest
import math
import torch
from equitorch import RadialBasis

class TestRadialBasis:
    @pytest.mark.unit
    def test_all_types(self):
        for t in ['bessel_sin', 'bessel_sinc', 'gaussian', 'chebyshev']:
            rb = RadialBasis(8, 5.0, t)
            y = rb(torch.linspace(0, 5, 10))
            assert y.shape == (10, 8), f"{t}: {y.shape}"
            assert not torch.isnan(y).any(), f"{t}: NaN"

    @pytest.mark.unit
    def test_trainable(self):
        for t in ['bessel_sin', 'gaussian', 'chebyshev']:
            rb = RadialBasis(8, 5.0, t, trainable=True)
            assert any(p.requires_grad for p in rb.parameters()), \
                f"{t}: no trainable params"

    @pytest.mark.unit
    def test_not_trainable(self):
        rb = RadialBasis(8, 5.0, 'bessel_sin', trainable=False)
        assert not any(p.requires_grad for p in rb.parameters())

    @pytest.mark.unit
    def test_bessel_freq_init(self):
        """bessel 频率初始化为 angular wave number n·π/r_cut。"""
        rb = RadialBasis(3, 5.0, 'bessel_sin', trainable=True)
        expected = torch.tensor([math.pi/5, 2 * math.pi/5, 3 * math.pi/5])
        assert torch.allclose(rb.frequencies, expected, atol=1e-5)



class TestRadialBasisN1024:
    """goal 非平凡：N=1024 批量（C15/C16 标量域原语）。"""

    @pytest.mark.unit
    def test_n1024_all_kinds(self):
        import torch
        torch.manual_seed(0)
        r = torch.rand(1024)
        for kind in ['bessel_sin', 'bessel_sinc', 'gaussian', 'chebyshev']:
            rb = RadialBasis(8, 5.0, kind=kind)
            y = rb(r)
            assert y.shape == (1024, 8) and torch.isfinite(y).all()
        # 逐位手动对拍（bessel_sin）
        import math
        rb = RadialBasis(8, 5.0, kind='bessel_sin')
        y = rb(r)
        y_man = torch.stack([
            math.sqrt(2 / 5.0) * torch.sin(n * math.pi * r / 5.0) / r
            for n in range(1, 9)], dim=-1)
        assert (y - y_man).abs().max() < 1e-6


