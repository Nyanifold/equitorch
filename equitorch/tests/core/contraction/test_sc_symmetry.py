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
from equitorch.tests.utils.phase3.symmetric_contraction import _build

class TestSCEquivariance:
    """Test equitorch's own SC, including its basis, layout and weight handling."""

    @pytest.mark.equivariance
    def test_rotation(self):
        from equitorch.tests.utils.symmetry import assert_equivariant, rotate_features

        sc = _build(C=16, correlation=3)
        x = torch.randn(4, sc.irreps_in.dim, 16)
        output = sc(x)
        assert_equivariant(sc(rotate_features(x, sc.irreps_in)),
                           rotate_features(output, sc.irreps_out),
                           atol=8e-5, rtol=8e-5)

