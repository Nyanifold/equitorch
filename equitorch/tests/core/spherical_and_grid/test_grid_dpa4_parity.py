"""C06 ToSphericalGrid/FromSphericalGrid 非平凡 case 四验证（#138-#141）。

非平凡：N=1024、l=0..4、独立channel=128。
base μ=1；多副本的独立函数投影另见统一契约专项：输入 D = Σ o = 25。

- 数值（#138）：N=1024 前向+反向、From∘To 恒等、投影矩阵手动（SH 采样）对拍
- 语意（#139）：拒 parity/SO2、G 与精度、无参数、矩阵 buffer 预计算
- 等变（#140）：旋转两路径（ToGrid→逐点乘积→FromGrid 与直接旋转）
- 对拍（#141）：DPA-4 S2GridNet 原始类（Lebedev 投影矩阵）
"""

import torch
import pytest
import math
from equitorch import Irreps
from equitorch import ToSphericalGrid
from equitorch import FromSphericalGrid
from equitorch.convert.base.verification import compare_tensor

class TestGridVsDpa4:
    """#141 对拍：DPA-4 S2GridProjector 原始类（Lebedev 投影矩阵）。

    约定差异（转换函数）：
    - equitorch：component 归一（ΣY² = 2l+1）逐块 + F_inv 正交逆
    - DPA-4：norm 归一（ΣY² = 1）÷ √(lmax+1)（to）/ × √(lmax+1)·(2l+1)（from）
    逐块转换：eqt_to 块 == DPA_to 块 · √(2l+1)·√(lmax+1)。
    """

    @pytest.mark.parity
    def test_vs_dpa4(self):
        from pathlib import Path
        import sys

        ref_root = Path(__file__).resolve().parents[4] / "references" / "deepmd-kit"
        sys.path.insert(0, str(ref_root))
        from deepmd.dpmodel.descriptor.dpa4_nn.projection import \
            S2GridProjector

        torch.manual_seed(0)
        lmax = 3
        ir = Irreps('1x0+1x1+1x2+1x3')
        e_to, e_from = ToSphericalGrid(ir), FromSphericalGrid(ir)
        dpa = S2GridProjector(
            lmax=lmax, mmax=lmax, precision='float64',
            grid_resolution_list=[e_to.grid_precision, e_to.G],
            coefficient_layout='packed', grid_method='lebedev')
        to_d, from_d = dpa.to_grid_mat, dpa.from_grid_mat
        # 逐块转换：eqt_to 块 == DPA_to 块 · √(2l+1)·√(lmax+1)
        off = 0
        for mul, irr in ir:
            d = irr.dim
            scale = math.sqrt(2 * irr.l + 1) * math.sqrt(lmax + 1)
            d_to = to_d[:, off:off + d] * scale
            e_to_b = e_to.to_grid_mat[:, off:off + d]
            compare_tensor(e_to_b, torch.as_tensor(d_to).to(e_to_b),
                           representation_axes=(1,), atol=1e-5, rtol=1e-4)
            off += d
        # 前向对拍（转换在输入系数维：y_eq = DPA_to(D_J·x)）
        C_ = 8
        x = torch.randn(5, 16, C_)
        y_eq = e_to(x)
        factor = torch.cat([torch.full((irr.dim,),
                                       math.sqrt(2 * irr.l + 1)
                                       * math.sqrt(lmax + 1))
                            for _, irr in ir]).reshape(1, -1, 1)
        y_dpa = torch.from_numpy(
            dpa.to_grid((x * factor).detach().numpy()))
        compare_tensor(y_eq, y_dpa.to(y_eq), representation_axes=(1,), atol=1e-4, rtol=1e-4)

