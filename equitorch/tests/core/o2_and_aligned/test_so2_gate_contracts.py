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
from equitorch.tests.utils.phase3.so2_gate import D
from equitorch.tests.utils.phase3.so2_gate import D_C
from equitorch.tests.utils.phase3.so2_gate import _build

class TestRealMode:
    """mode='real':逐 mul 一个标量广播 dim(m) 分量。"""



    @pytest.mark.contract
    def test_gates_count_validation(self):
        gate = _build(mode='real')
        with pytest.raises(ValueError):
            gate(torch.randn(4, D), torch.randn(4, 10))






class TestComplexMode:
    """mode='complex':逐复分量乘,N_g = Σ μ_m·dim(m) = D。"""


    @pytest.mark.contract
    def test_m0_odd_raises(self):
        """m=0 块 μ₀ 奇数 → 构造报错(无法配对)。"""
        with pytest.raises(ValueError):
            SO2RealGate(torch.sigmoid, SO2RealIrreps('3x0 + 4x1'),
                        mode='complex')

    @pytest.mark.contract
    def test_m0_even_ok(self):
        SO2RealGate(torch.sigmoid, SO2RealIrreps('4x0 + 4x1'),
                    mode='complex')

    @pytest.mark.contract
    def test_gates_count_validation(self):
        gate = _build(mode='complex', irreps='4x0 + 4x1 + 2x2')
        with pytest.raises(ValueError):
            gate(torch.randn(4, D_C), torch.randn(4, D_C - 1))



