"""C06 ToSphericalGrid/FromSphericalGrid 非平凡 case 四验证（#138-#141）。

非平凡：N=1024、l=0..4、独立channel=128。
base μ=1；多副本的独立函数投影另见统一契约专项：输入 D = Σ o = 25。

- 数值（#138）：N=1024 前向+反向、From∘To 恒等、投影矩阵手动（SH 采样）对拍
- 语意（#139）：拒 parity/SO2、G 与精度、无参数、矩阵 buffer 预计算
- 等变（#140）：旋转两路径（ToGrid→逐点乘积→FromGrid 与直接旋转）
- 对拍（#141）：DPA-4 S2GridNet 原始类（Lebedev 投影矩阵）
"""

import pytest
from equitorch import Irreps
from equitorch import ToSphericalGrid
from equitorch import FromSphericalGrid
from equitorch.core.spherical_grid import load_lebedev_rule
from equitorch.tests.utils.phase3.spherical_grid import D
from equitorch.tests.utils.phase3.spherical_grid import _build

class TestGridSemantic:
    """#139 语意验证。"""

    @pytest.mark.contract
    def test_reject_parity(self):
        with pytest.raises(ValueError):
            ToSphericalGrid(Irreps('4x0e+2x1o'))
        with pytest.raises(ValueError):
            FromSphericalGrid(Irreps('4x0e+2x1o'))

    @pytest.mark.contract
    def test_reject_so2(self):
        from equitorch import SO2RealIrreps
        with pytest.raises(ValueError):
            ToSphericalGrid(SO2RealIrreps('4x0+2x1'))

    @pytest.mark.contract
    def test_grid_precision(self):
        """精度 ≥ 3·lmax 自动；G = 点数。"""
        to_g, _ = _build()
        assert to_g.grid_precision >= 3 * 4
        assert to_g.G == len(load_lebedev_rule(to_g.grid_precision)[0])

    @pytest.mark.contract
    def test_no_params(self):
        to_g, from_g = _build(C=4)
        assert sum(p.numel() for p in to_g.parameters()) == 0
        assert sum(p.numel() for p in from_g.parameters()) == 0
        # 矩阵为 buffer（预计算，前向零计算）
        assert to_g.to_grid_mat.shape == (to_g.G, D)
        assert from_g.from_grid_mat.shape == (D, to_g.G)

