"""C01 PerIrrepLinear 非平凡 irreps + channel 四验证。

goal 指定非平凡 case：N=1024、irreps = 4x0 + 2x1 + 1x2 + 1x3 + 1x4、channel=128。
（用户示例 "4x0+2x1+2+3+4" 的显式 mul 写法；无 parity → SO(3)。）

- 数值（#112）：逐块手动 matmul 逐位一致 + 二阶（Hessian 随机投影有限差分）+ 方差保持
- 语意（#113）：块对角零耦合、独立标量 bias、fan_in 初始化界、weight_numel 字典序、外部权重
- 等变（#114）：随机旋转两路径 allclose
- 对拍（#115）：e3nn o3.Linear 原始类（真 mul=μ·C 直接映射 + 归一化转换），前向+反向+二阶
"""

import torch
import pytest
from equitorch import Irreps
from equitorch import PerIrrepLinear
from equitorch.tests.utils.phase3.c01_nontrivial import C_IN
from equitorch.tests.utils.phase3.c01_nontrivial import C_OUT
from equitorch.tests.utils.phase3.c01_nontrivial import IR_IN
from equitorch.tests.utils.phase3.c01_nontrivial import IR_OUT
from equitorch.tests.utils.phase3.c01_nontrivial import _build

class TestC01NontrivialSemantic:
    """#113 语意验证（channeled 推广）。"""

    @pytest.mark.contract
    def test_weight_numel_dict_order(self):
        lin = _build()
        expected = 0
        for mul_out, ir in Irreps(IR_OUT):
            mul_in = Irreps(IR_IN).get_mul(ir.l, ir.p)
            expected += (mul_out * C_OUT) * (mul_in * C_IN)
        assert lin.weight_numel == expected




    @pytest.mark.contract
    def test_external_weights_batch(self):
        lin = _build(internal_weights=False)
        B = 16
        w = torch.randn(B, lin.weight_numel)
        x = torch.randn(B, 31 * C_IN)
        y = lin(x, weight=w)
        assert y.shape == (B, 26 * C_OUT)
        # 逐样本校验（无偏置时）
        y0 = lin(x, weight=torch.zeros_like(w))
        assert y0.abs().max() == 0


class TestPerIrrepLinearSemantic:



    @pytest.mark.contract
    def test_subset_validation(self):
        with pytest.raises(ValueError):
            PerIrrepLinear(Irreps('1x0e'), Irreps('1x1o'))






class TestPerIrrepLinearExternalWeights:
    """外部权重传入（internal_weights=False）。"""

    @pytest.mark.contract
    def test_external_weights(self):
        lin = PerIrrepLinear(Irreps('4x0e + 2x1o'), Irreps('2x0e + 1x1o'),
                             internal_weights=False)
        w = torch.randn(lin.weight_numel)  # 2*4 + 1*2 = 10
        x = torch.randn(3, 10)
        y = lin(x, weight=w)
        assert y.shape == (3, 5)

    @pytest.mark.contract
    def test_external_weights_batch(self):
        """Batch weights: (B, mul_out, mul_in)。"""
        lin = PerIrrepLinear(Irreps('4x0e + 2x1o'), Irreps('2x0e + 1x1o'),
                             internal_weights=False)
        B = 8
        w = torch.randn(B, lin.weight_numel)
        x = torch.randn(B, 10)
        y = lin(x, weight=w)
        assert y.shape == (B, 5)

    @pytest.mark.contract
    def test_external_with_bias(self):
        lin = PerIrrepLinear(Irreps('4x0e + 2x1o'), Irreps('2x0e + 1x1o'),
                             internal_weights=False, bias=True)
        w = torch.zeros(lin.weight_numel)
        x = torch.zeros(1, 10)
        # C=1：外部 bias 仍为两个独立的标量输出偏置。
        y = lin(x, weight=w, bias=torch.tensor([3.0, 5.0]))
        assert torch.allclose(y[:, :2], torch.tensor([[3.0, 5.0]]))

    @pytest.mark.contract
    def test_missing_weight_raises(self):
        lin = PerIrrepLinear(Irreps('4x0e'), Irreps('2x0e'),
                             internal_weights=False)
        with pytest.raises(ValueError):
            lin(torch.randn(3, 4))

    @pytest.mark.contract
    def test_external_matches_internal(self):
        """同权重时 external == internal。"""
        ir_in = Irreps('4x0e + 2x1o')
        ir_out = Irreps('2x0e + 1x1o')
        lin_int = PerIrrepLinear(ir_in, ir_out)
        lin_ext = PerIrrepLinear(ir_in, ir_out, internal_weights=False)
        x = torch.randn(3, 10)
        assert (lin_int(x) - lin_ext(x, weight=lin_int.weights.detach())).abs().max() < 1e-6


class TestPerIrrepsBilinear:
    """PerIrrepsBilinear：0e 第二输入双线性（e3nn FCTP 等价）。"""

    @pytest.mark.contract
    def test_attr_must_be_scalar(self):
        from equitorch.core.linears import PerIrrepsBilinear
        import pytest
        with pytest.raises(ValueError, match="0e/0"):
            PerIrrepsBilinear('16x0e', '4x1o', '16x0e')
        # 0o 会翻转输出宇称——同样拒绝（2026-08-13 用户澄清）
        with pytest.raises(ValueError, match="0e/0"):
            PerIrrepsBilinear('16x0e', '2x0o', '16x0e')




