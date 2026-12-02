"""Tests for primitives/normalization.py — C13 EquivariantNorm."""

import pytest
import torch
from equitorch import Irreps
from equitorch import EquivariantNorm

class TestEquivariantNorm:




    @pytest.mark.higher_ad
    def test_gradient(self):
        norm = EquivariantNorm(Irreps("4x0e + 2x1o"))
        x = torch.randn(3, 10, requires_grad=True)
        y = norm(x)
        y.sum().backward()
        assert x.grad is not None

