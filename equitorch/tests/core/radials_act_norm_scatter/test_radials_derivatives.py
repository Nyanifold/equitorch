"""Tests for primitives/radials.py — C15 RadialBasis, C16 scalar cutoffs."""

import pytest
import torch
from equitorch import RadialBasis

class TestRadialBasis:




    @pytest.mark.higher_ad
    def test_gradient(self):
        rb = RadialBasis(8, 5.0, 'gaussian', trainable=True)
        r = torch.linspace(0, 5, 10)
        y = rb(r)
        y.sum().backward()
        assert rb.centers.grad is not None

