"""Tests for primitives/activations.py — C10 Gate, C12 ScalarActivation, SwiGLU."""

import torch
import pytest
import torch.nn as nn
from equitorch import Irreps
from equitorch import ChanneledIrreps
from equitorch import Gate as EqtGate
from equitorch import ScalarActivation
from equitorch import SwiGLU

class TestGateSemantic:
    @pytest.mark.unit
    def test_basic(self):
        """两段式 [gates | gated]，gates 通道数 = gated 总 mul。"""
        # 复杂：多 irreps、不相同 mul、多 channel
        gate = EqtGate(torch.sigmoid, Irreps('4x0e + 2x1o + 8x2e'))
        gated = torch.randn(3, 4 + 6 + 40)  # 4*1 + 2*3 + 8*5 = 50
        gates = torch.randn(3, 14)          # 4 + 2 + 8
        y = gate(gated, gates)
        assert y.shape == (3, 50)

    @pytest.mark.unit
    def test_scalars_are_gated(self):
        """l=0 (dim=1) 的 irrep 也被 gate——统一按 irrep 处理。"""
        gate = EqtGate(torch.sigmoid, Irreps('2x0e + 2x1o + 1x2e'))
        gates = torch.tensor([[10., 20., 30., 40., 50.]])
        gated = torch.ones(1, 2 + 6 + 5)  # 13
        y = gate(gated, gates)
        # l=0 块（前 2 通道）: sigmoid(10), sigmoid(20)
        assert abs(y[0, 0].item() - torch.sigmoid(torch.tensor(10.)).item()) < 1e-6
        assert abs(y[0, 1].item() - torch.sigmoid(torch.tensor(20.)).item()) < 1e-6
        # l=1 块（6 元素，3m × 2mul）: sigmoid(30), sigmoid(40)
        assert abs(y[0, 2] - torch.sigmoid(torch.tensor(30.))).max() < 1e-6
        assert abs(y[0, 5] - torch.sigmoid(torch.tensor(40.))).max() < 1e-6
        # l=2 块（5 元素，5m × 1mul）: sigmoid(50)
        assert abs(y[0, 8] - torch.sigmoid(torch.tensor(50.))).max() < 1e-6

    @pytest.mark.unit
    def test_module_activation(self):
        """act_gates 接受 nn.Module（如 nn.SiLU()）或普通函数。"""
        gate = EqtGate(nn.SiLU(), '4x0e + 2x1o + 8x2e')
        gated = torch.randn(3, 50)
        gates = torch.randn(3, 14)
        y = gate(gated, gates)
        gates_act = nn.functional.silu(gates)
        # 手动：逐块 (dim, mul) × gate
        off, goff = 0, 0
        outs = []
        for mul, ir in Irreps('4x0e + 2x1o + 8x2e'):
            d = ir.dim
            blk = gated[:, off:off+mul*d].reshape(3, d, mul)
            gv = gates_act[:, goff:goff+mul].unsqueeze(1)
            outs.append((blk * gv).reshape(3, mul*d))
            off += mul*d; goff += mul
        expected = torch.cat(outs, dim=-1)
        assert (y - expected).abs().max() < 1e-6

    @pytest.mark.unit
    def test_gates_must_be_l0(self):
        """gates 是标量张量——数量 = gated 总 mul（构造时推导）。"""
        gate = EqtGate(torch.sigmoid, Irreps('4x0e + 2x1o + 8x2e'))
        assert gate.num_gates == 14  # 扁平模式: 完整 mul 和 4+2+8

    @pytest.mark.unit
    def test_no_act_direct_multiply(self):
        """act_gates=None → gates 直接乘，不激活。"""
        gate = EqtGate(None, Irreps('2x0e'))
        gated = torch.randn(3, 2)
        gates = torch.randn(3, 2)
        y = gate(gated, gates)
        assert (y - gated * gates).abs().max() < 1e-6

    @pytest.mark.unit
    def test_gates_channel_count(self):
        """forward 时 gates 数量必须 = num_gates。"""
        gate = EqtGate(torch.sigmoid, Irreps('4x0e + 2x1o + 8x2e'))
        gated = torch.randn(3, 50)
        with pytest.raises(ValueError):
            gate(gated, torch.randn(3, 13))  # 13 ≠ 14

    @pytest.mark.unit
    def test_manual_match(self):
        """手动实现对比（含 l=0 和 l>0）。"""
        gate = EqtGate(torch.sigmoid, Irreps('4x0e + 2x1o + 8x2e'))
        gated = torch.randn(3, 50)
        gates = torch.randn(3, 14)
        y = gate(gated, gates)
        gates_act = torch.sigmoid(gates)
        off, goff = 0, 0
        outs = []
        for mul, ir in Irreps('4x0e + 2x1o + 8x2e'):
            d = ir.dim
            blk = gated[:, off:off+mul*d].reshape(3, d, mul)
            gv = gates_act[:, goff:goff+mul].unsqueeze(1)
            outs.append((blk * gv).reshape(3, mul*d))
            off += mul*d; goff += mul
        expected = torch.cat(outs, dim=-1)
        assert (y - expected).abs().max() < 1e-6


class TestScalarActivation:
    @pytest.mark.unit
    def test_basic(self):
        act = ScalarActivation(nn.SiLU())
        x = torch.randn(3, 5)
        assert act(x).shape == x.shape

    @pytest.mark.unit
    def test_matches_function(self):
        act = ScalarActivation(nn.SiLU())
        x = torch.randn(3, 5)
        assert torch.allclose(act(x), torch.nn.functional.silu(x))


class TestSwiGLU:
    @pytest.mark.unit
    def test_basic(self):
        glu = SwiGLU()
        x = torch.randn(3, 10)
        y = glu(x)
        assert y.shape == (3, 5)

    @pytest.mark.unit
    def test_matches_manual(self):
        glu = SwiGLU()
        x = torch.randn(3, 10)
        a, b = x.chunk(2, dim=-1)
        expected = torch.nn.functional.silu(a) * b
        assert torch.allclose(glu(x), expected)


class TestGateNontrivial:
    """#153 goal 非平凡：N=1024、非平凡 irreps/channel、四验证。"""

    @pytest.mark.unit
    def test_n1024_channeled(self):
        """channeled 3D：gates (N, Σμ, C) 逐 (mul, 通道) 广播块内 m。"""
        C = 128
        ir = ChanneledIrreps('4x0+2x1+1x2+1x3+1x4', C)
        gate = EqtGate(torch.sigmoid, ir)
        N = 1024
        gated = torch.randn(N, 31, C)  # D = Σμ·o（mul 展开）
        gates = torch.randn(N, 9, C)  # Σμ = 4+2+1+1+1 = 9
        y = gate(gated, gates)
        assert y.shape == (N, 31, C)
        # 手动：逐块 (m, mul, C) × gates (mul, C)
        gv = torch.sigmoid(gates)  # (N, 9, C)
        off = goff = 0
        for mul, irr in Irreps(ir.irreps):
            d = irr.dim
            blk = gated[:, off:off + mul * d, :].reshape(N, d, mul, C)
            gm = gv[:, goff:goff + mul, :].unsqueeze(1)  # (N, 1, mul, C)
            y_man = (blk * gm).reshape(N, mul * d, C)
            assert (y[:, off:off + mul * d, :] - y_man).abs().max() < 1e-5
            off += mul * d
            goff += mul



