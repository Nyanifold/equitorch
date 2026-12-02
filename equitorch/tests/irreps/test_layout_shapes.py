"""Tests for Irrep, Irreps, SO2RealIrreps, ChanneledIrreps, Layout."""

import torch
import pytest
from equitorch import Irreps
from equitorch import TransposeIrrepsLayout
from equitorch import IrrepsReshape

class TestLayout:
    @pytest.mark.contract
    def test_transpose_roundtrip(self):
        ir = Irreps('2x0e + 3x1o + 1x2e')
        adapter = TransposeIrrepsLayout(ir)
        x = torch.arange(ir.dim, dtype=torch.float32).unsqueeze(0)
        x_mul = adapter.ir_mul_to_mul_ir(x)
        x_back = adapter.mul_ir_to_ir_mul(x_mul)
        assert torch.equal(x, x_back)

    @pytest.mark.contract
    def test_flatten_lprimary(self):
        ir = Irreps('4x0e + 4x1o')
        lp = IrrepsReshape((Irreps("1x0e+1x1o"), 4))
        x = torch.arange(ir.dim, dtype=torch.float32).unsqueeze(0)
        y = lp.to_channels(x)
        assert y.shape == (1, 4, 4)
        x_back = lp.to_flat(y)
        assert torch.equal(x, x_back)

    @pytest.mark.contract
    def test_reshape_requires_explicit_channels(self):
        ir = Irreps('4x0e + 3x1o')  # muls not equal
        with pytest.raises(TypeError):
            IrrepsReshape(ir)

