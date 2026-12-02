"""Tests for primitives/others.py — SplitIrreps, Separable."""

import torch, pytest
from equitorch import Irreps, SplitIrreps, Separable


class TestSplitIrreps:
    @pytest.mark.unit
    def test_basic(self):
        ir = Irreps('4x0e + 2x1o + 1x2e')
        sp = SplitIrreps((ir, 8), [2, 1])
        x = torch.randn(5, ir.dim, 8)
        a, b = sp(x)
        # first 2 irreps: 4*1 + 2*3 = 10 dims
        # last 1 irrep: 1*5 = 5 dims
        assert a.shape == (5, 10, 8)
        assert b.shape == (5, 5, 8)

    @pytest.mark.unit
    def test_wildcard(self):
        ir = Irreps('4x0e + 2x1o + 1x2e')
        sp = SplitIrreps((ir, 8), [1, -1])
        x = torch.randn(5, ir.dim, 8)
        a, b = sp(x)
        assert a.shape == (5, 4, 8)   # 4x0e = 4 dims
        assert b.shape == (5, 11, 8)  # 2x3+5 = 11 dims

    @pytest.mark.unit
    def test_roundtrip(self):
        ir = Irreps('4x0e + 2x1o')
        sp = SplitIrreps((ir, 4), [1, 1])
        x = torch.randn(3, ir.dim, 4)
        a, b = sp(x)
        assert torch.equal(torch.cat([a, b], dim=-2), x)

    @pytest.mark.unit
    def test_default_dim(self):
        sp = SplitIrreps((Irreps('2x0e + 1x1o'), 4), [2])
        x = torch.randn(3, 5, 4)  # dim=-2 is the 5
        out = sp(x)
        assert len(out) == 1
        assert out[0].shape == (3, 5, 4)

    @pytest.mark.unit
    def test_validation(self):
        with pytest.raises(ValueError):
            SplitIrreps(Irreps('1x0e + 1x1o'), [3])  # sum != total


class TestSeparable:
    @pytest.mark.unit
    def test_basic(self):
        ir = Irreps('4x0e + 2x1o')
        import torch.nn as nn
        sep = Separable((ir, 8), [1, 1], [nn.SiLU(), None])
        x = torch.randn(3, ir.dim, 8)
        y = sep(x)
        assert y.shape == x.shape
        # l=0 部分被 SiLU 激活，l=1 不变
        l0_out = y[:, :4, :]
        l0_in = x[:, :4, :]
        assert (l0_out - nn.functional.silu(l0_in)).abs().max() < 1e-6
        # l=1 不变
        assert torch.equal(y[:, 4:, :], x[:, 4:, :])

    @pytest.mark.unit
    def test_no_cat(self):
        ir = Irreps('2x0e + 1x1o')
        sep = Separable((ir, 4), [1, 1], [None, None], cat_after=False)
        x = torch.randn(3, ir.dim, 4)
        out = sep(x)
        assert isinstance(out, list)
        assert len(out) == 2

    @pytest.mark.unit
    def test_validation(self):
        with pytest.raises(ValueError):
            Separable(Irreps('1x0e'), [1], [None, None])  # length mismatch
