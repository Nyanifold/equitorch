"""Tests for primitives/activations.py — C10 Gate, C12 ScalarActivation, SwiGLU."""

from equitorch.tests.utils.symmetry import assert_equivariant
import torch
import pytest
from equitorch import Irreps
from equitorch import ChanneledIrreps
from equitorch import Gate as EqtGate
from equitorch.core.rotation import RepresentationMatrix
from equitorch.core.rotation import RepresentationAction

class TestGateEquivariance:
    @pytest.mark.equivariance
    def test_equivariance(self):
        gate = EqtGate(torch.sigmoid, Irreps('4x0e + 2x1o + 8x2e'))
        ir_in = Irreps('14x0e + 4x0e + 2x1o + 8x2e')  # gates + gated
        ir_out = gate.irreps_out  # 4x0e + 2x1o + 8x2e
        a = torch.tensor([0.7]); b = torch.tensor([1.2]); g = torch.tensor([0.3])
        D_in = RepresentationMatrix(ir_in).from_eulers(a, b, g).squeeze(0)
        D_out = RepresentationMatrix(ir_out).from_eulers(a, b, g).squeeze(0)
        act_in = RepresentationAction(ir_in)
        act_out = RepresentationAction(ir_out)
        x = torch.randn(3, ir_in.dim)
        path1 = act_out(gate(x[..., 14:], x[..., :14]), rep=D_out)
        path2 = gate(act_in(x, rep=D_in)[..., 14:],
                     act_in(x, rep=D_in)[..., :14])
        assert_equivariant(path1, path2, atol=0.0002, rtol=0.0)


class TestGateNontrivial:
    """#153 goal 非平凡：N=1024、非平凡 irreps/channel、四验证。"""


    @pytest.mark.equivariance
    def test_channeled_equivariance(self):
        """channeled 旋转两路径（N=1024 规模、非平凡 irreps）。"""
        C = 64
        ir = ChanneledIrreps('4x0+2x1+1x2+1x3+1x4', C)
        gate = EqtGate(torch.sigmoid, ir)
        # 复用旋转基建；块切用含 mul 的 irreps（Gate 输出 D = Σμ·o = 31）
        import equitorch.tests.utils.tensor_dot_helpers as ttd
        ir_b = Irreps('4x0+2x1+1x2+1x3+1x4')
        N = 1024
        gated = torch.randn(N, 31, C)
        gates = torch.randn(N, 9, C)
        ang = (torch.tensor([0.7]), torch.tensor([1.2]), torch.tensor([0.3]))
        D = ttd._rot(ir_b, ang)
        gated_r = ttd._rotate(gated, ir_b, C, D)
        # gates 是标量（旋转不变）
        path1 = gate(gated_r, gates)
        path2 = ttd._rotate(gate(gated, gates), ir_b, C, D)
        assert_equivariant(path1, path2, atol=0.0002, rtol=0.0)


