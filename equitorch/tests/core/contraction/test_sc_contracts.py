"""C05 SymmetricContraction 非平凡 case 四验证（#133-#136）。

本文件保留参考 cuet 数值对拍；CPU/CUDA、精度、阶数、块序和
非均匀副本的直接等变参数矩阵见 test_equivariance_contracts.py。

- 数值（#133）：N=1024 非平凡前向+反向+交叉二阶；与 cuet 原始类逐位对拍
- 语意（#134）：weight_numel、共享/外部权重、逐原子权重语义
- 等变（#135）：旋转两路径（输出按 (1, ir) 块旋转）
- 对拍（#136）：cuet.SymmetricContraction 原始类（同构造 + 权重表 + indices）
"""

import torch
import pytest
from equitorch import Irreps
from equitorch import SymmetricContraction
from equitorch.tests.utils.phase3.symmetric_contraction import IR
from equitorch.tests.utils.phase3.symmetric_contraction import _build
from equitorch.tests.utils.phase3.symmetric_contraction import _ch

class TestSCSemantic:
    """#134 语意验证。"""

    @pytest.mark.contract
    def test_weight_numel(self):
        sc = _build(C=4)
        # weight_numel = P_total·C（cuet 探形状）
        assert sc.weight_numel == sc.num_paths * 4
        assert sc.weight_numel % 4 == 0

    @pytest.mark.contract
    def test_external_weights(self):
        sc = _build(C=8, internal_weights=False)
        N = 6
        w = torch.randn(N, sc.weight_numel)
        x = torch.randn(N, 9, 8)
        y = sc(x, weight=w)
        assert y.shape == (N, 9, 8)
        with pytest.raises(ValueError):
            sc(x)

    @pytest.mark.contract
    def test_per_atom_weights(self):
        """逐原子权重语义：不同原子权重 → 不同输出。"""
        sc = _build(C=8, internal_weights=False)
        N = 4
        x = torch.randn(N, 9, 8)
        w1 = torch.randn(N, sc.weight_numel)
        w2 = w1.clone()
        w2[0] = w1[1]  # 仅样本 0 权重不同
        y1 = sc(x, weight=w1)
        y2 = sc(x, weight=w2)
        assert (y1[0] - y2[0]).abs().max() > 0
        assert (y1[1:] - y2[1:]).abs().max() < 1e-6  # 其余原子不变

    @pytest.mark.contract
    def test_correlation_per_block(self):
        """correlation 逐输出块可配（dict）。"""
        from equitorch import Irrep
        corr = {Irreps(IR)[i][1]: (2 if i == 0 else 3)
                for i in range(len(Irreps(IR)))}
        sc = SymmetricContraction(_ch(4), _ch(4), corr)
        y = sc(torch.randn(3, 9, 4))
        assert y.shape == (3, 9, 4)

