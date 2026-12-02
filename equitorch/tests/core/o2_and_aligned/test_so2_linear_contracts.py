"""C03 SO2Linear 非平凡 case 四验证。

非平凡（goal 精神）：N=1024、mul_m0=3、muls_m=(4,2,1)（模拟
SO3→SO2 转换贡献 mul_m = Σ_{l≥|m|}μ_l）、C_in=C_out=128。

- 数值（#122）：手动逐块对拍 + 交叉二阶有限差分 + 方差保持（含 m≥1 1/√2）
- 语意（#123）：m 块间零耦合、bias 仅 m0、每副本独立、weight_numel、1/√2 语义、
  外部权重、m=0 跨 mul 混合自由
- 等变（#124）：SO(2) 旋转两路径（块内 2×2 旋转、m0 不变）
- 对拍（#125）：EquiformerV2 SO2_Linear + DPA-4 SO2Linear 原始类
"""

import torch
import pytest
from equitorch.tests.utils.phase3.so2_linear import C_IN
from equitorch.tests.utils.phase3.so2_linear import C_OUT
from equitorch.tests.utils.phase3.so2_linear import D
from equitorch.tests.utils.phase3.so2_linear import MULS_M
from equitorch.tests.utils.phase3.so2_linear import MUL_M0
from equitorch.tests.utils.phase3.so2_linear import _build

class TestSO2NontrivialSemantic:
    """#123 语意验证。"""

    @pytest.mark.contract
    def test_weight_numel(self):
        lin = _build()
        expected = (MUL_M0 * C_OUT) * (MUL_M0 * C_IN) + sum(
            (2 * m * C_OUT) * (m * C_IN) for m in MULS_M)
        assert lin.weight_numel == expected

    @pytest.mark.contract
    def test_block_diagonal_across_m(self):
        """不同 |m| 块间零耦合：破坏 m=2 输入不影响 m0/m1/m3 输出。"""
        lin = _build(C_in=32, C_out=32)
        x = torch.randn(8, D, 32)
        x2 = x.clone()
        s = MUL_M0 + 2 * MULS_M[0]   # m=2 块起始
        x2[:, s:s + 2 * MULS_M[1], :] = 999.0
        y, y2 = lin(x), lin(x2)
        off = 0
        for m in lin.irreps_out.ms:
            mul = lin.irreps_out.get_mul(m)
            dim = 1 if m == 0 else 2
            if m != 2:
                same = (y[:, off:off + dim * mul, :]
                        - y2[:, off:off + dim * mul, :]).abs().max()
                assert same < 1e-5, f"m={m} 耦合了: {same}"
            off += dim * mul

    def testbias_cycle(self):
        """bias R^{μ_out,0*C_out} 仅作用于 m0，每个输出副本独立。"""
        lin = _build(C_in=8, C_out=8)
        with torch.no_grad():
            lin.weights.zero_()
            lin.bias.copy_(torch.arange(lin.bias_numel, dtype=torch.float32))
        y = lin(torch.zeros(3, D, 8))
        y0 = y[:, :MUL_M0, :]
        assert torch.allclose(y0, torch.arange(MUL_M0 * 8.).reshape(1, MUL_M0, 8).expand(3, -1, -1))
        assert y[:, MUL_M0:, :].abs().max() == 0  # m≥1 无 bias

    @pytest.mark.contract
    def test_m1_half_scale(self):
        """m≥1 权重初始化后乘 1/√2：元素方差 = 1/(2·fan_in)。"""
        lin = _build(C_in=8, C_out=8)
        s, e = lin.weight_offsets[1]
        w1 = lin.weights[s:e]
        # uniform(±√(3/(4·8))) × 1/√2 → var = 1/(4·8·2)
        expected_var = 1.0 / (2 * 4 * 8)
        assert abs(w1.var().item() - expected_var) / expected_var < 0.05
        s0, e0 = lin.weight_offsets[0]
        w0 = lin.weights[s0:e0]
        assert abs(w0.var().item() - 1.0 / (3 * 8)) / (1.0 / (3 * 8)) < 0.05

    @pytest.mark.contract
    def test_m0_cross_mul_mixing(self):
        """m=0 稠密块任意混合：W_0 非块对角（跨 mul 混合自由）。"""
        lin = _build(C_in=4, C_out=4)
        with torch.no_grad():
            lin.weights.zero_()
            # 填一个跨 mul 非对角元素：t_out=0 由 t_in=1 贡献
            lin.weights[0 * 12 + 1] = 1.0   # (mul0·C_out=12, mul0·C_in=12) 展平
        x = torch.zeros(1, D, 4)
        x[:, 0, 1] = 1.0                     # m0 块 i=0, r=1
        y = lin(x)
        assert abs(y[0, 0, 0].item() - 1.0) < 1e-6  # 跨 mul 混合生效

    @pytest.mark.contract
    def test_external_weights(self):
        lin = _build(internal_weights=False)
        B = 16
        w = torch.randn(B, lin.weight_numel)
        x = torch.randn(B, D, C_IN)
        y = lin(x, weight=w)
        assert y.shape == (B, D, C_OUT)
        with pytest.raises(ValueError):
            lin(x)

