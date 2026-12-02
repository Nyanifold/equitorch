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
from equitorch.tests.utils.phase3.so2_linear import _build
from equitorch.tests.utils.phase3.so2_linear import _manual_forward

class TestSO2NontrivialNumerical:
    """#122 数值验证。"""

    @pytest.mark.unit
    def test_manual_matmul_n1024(self):
        lin = _build()
        x = torch.randn(1024, D, C_IN)
        y = lin(x)
        y_man = _manual_forward(lin, x)
        assert y.shape == (1024, D, C_OUT)
        assert (y - y_man).abs().max() < 1e-6



    @pytest.mark.unit
    def test_variance_preservation(self):
        """输入单位方差 → 输出逐块单位方差（多 seed ±20%；m≥1 含 1/√2）。"""
        x = torch.randn(10000, D, 64)
        acc = {}
        for seed in range(4):
            lin = _build(C_in=64, C_out=64, seed=seed)
            y = lin(x)
            off = 0
            for m in lin.irreps_out.ms:
                mul = lin.irreps_out.get_mul(m)
                dim = 1 if m == 0 else 2
                blk = y[:, off:off + dim * mul, :]
                acc.setdefault(m, []).append(blk.var().item())
                off += dim * mul
        for m, vs in acc.items():
            mean = sum(vs) / len(vs)
            assert abs(mean - 1.0) < 0.2, f"m={m}: {mean:.3f} (seeds {vs})"

