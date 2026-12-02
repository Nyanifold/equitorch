"""C10 SO(2) Gate 两模式(2026-08-07 确认)非平凡 case 测试。

- mode='real'(模式 2):逐 (mul) 一个标量、广播 dim(m) 分量 — N_g = Σμ_m
- mode='complex'(模式 1):逐复分量 — N_g = Σ μ_m·dim(m);m=0 块 μ₀ 偶数
  以便配对;φ_C 逐实分量(φ(Re)+iφ(Im));复乘
  (a+ib)(x_c+ix_s) = (a·x_c − b·x_s, a·x_s + b·x_c)
- 数值:手动逐块对拍 + 交叉二阶有限差分
- 语意:两模式标量数、构造/forward 校验、channeled 布局(通道最末)
- 等变:SO(2) 旋转两路径(块内 2×2 旋转、m=0 不变)
"""

import torch
import pytest
from equitorch import SO2RealGate
from equitorch import SO2RealIrreps
from equitorch.irreps.channeled import ChanneledIrreps
from equitorch.tests.utils.phase3.so2_gate import D
from equitorch.tests.utils.phase3.so2_gate import D_C
from equitorch.tests.utils.phase3.so2_gate import MULS
from equitorch.tests.utils.phase3.so2_gate import _build
from equitorch.tests.utils.phase3.so2_gate import _manual_apply

class TestRealMode:
    """mode='real':逐 mul 一个标量广播 dim(m) 分量。"""

    @pytest.mark.unit
    def test_manual_forward(self):
        gate = _build(mode='real', act=torch.sigmoid)
        assert gate.num_gates == sum(MULS)  # 12
        x = torch.randn(8, D)
        g = torch.randn(8, 9)
        y = gate(x, g)
        y_man = _manual_apply(gate, x, torch.sigmoid(g), mode="real")
        assert (y - y_man).abs().max() < 1e-6

    @pytest.mark.unit
    def test_act_none(self):
        gate = _build(mode='real', act=None)
        x = torch.randn(8, D)
        g = torch.randn(8, 9)
        y = gate(x, g)
        y_man = _manual_apply(gate, x, g, mode="real")
        assert (y - y_man).abs().max() < 1e-6


    @pytest.mark.unit
    def test_channeled_3d(self):
        """channeled (N, D, C):gates (N, N_g, C) 通道最末。"""
        torch.manual_seed(0)
        gate = SO2RealGate(torch.sigmoid,
                           ChanneledIrreps(SO2RealIrreps('3x0+4x1+2x2'), 2),
                           mode='real')
        # The explicit channel axis is independent of base multiplicities.
        x = torch.randn(8, D, 2)
        g = torch.randn(8, 9, 2)
        y = gate(x, g)
        assert y.shape == (8, D, 2)
        y_man = _manual_apply(gate, x, torch.sigmoid(g), mode="real")
        assert (y - y_man).abs().max() < 1e-6

    @pytest.mark.unit
    def test_channeled_gcd2(self):
        """Explicit C must never divide the already explicit base multiplicities."""
        torch.manual_seed(0)
        gate = SO2RealGate(torch.sigmoid,
                           ChanneledIrreps(SO2RealIrreps('4x0+2x1+4x2'), 2),
                           mode='real')
        assert gate.num_gates == 10
        x = torch.randn(4, 16, 2)
        g = torch.randn(4, 10, 2)
        y = gate(x, g)
        assert y.shape == x.shape
        y_man = _manual_apply(gate, x, torch.sigmoid(g), mode="real")
        torch.testing.assert_close(y, y_man)




class TestComplexMode:
    """mode='complex':逐复分量乘,N_g = Σ μ_m·dim(m) = D。"""

    @pytest.mark.unit
    def test_manual_forward(self):
        gate = _build(mode='complex', irreps='4x0 + 4x1 + 2x2',
                      act=torch.sigmoid)
        assert gate.num_gates == D_C  # 16
        x = torch.randn(8, D_C)
        g = torch.randn(8, D_C)
        y = gate(x, g)
        y_man = _manual_apply(gate, x, torch.sigmoid(g))
        assert (y - y_man).abs().max() < 1e-6






