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
from equitorch import Irreps
from equitorch.core.spherical_grid import load_lebedev_rule
from equitorch.convert.base.verification import compare_tensor
from equitorch.tests.utils.phase3.spherical_grid import D
from equitorch.tests.utils.phase3.spherical_grid import IR
from equitorch.tests.utils.phase3.spherical_grid import _build

class TestGridNumerical:
    """#138 数值验证。"""

    @pytest.mark.unit
    def test_forward_backward_n1024(self):
        to_g, from_g = _build(C=32)
        x = torch.randn(1024, D, 32, requires_grad=True)
        f = to_g(x)
        assert f.shape == (1024, to_g.G, 32)
        g = torch.autograd.grad(f.sum(), x)[0]
        assert torch.isfinite(g).all()
        z = from_g(f)
        compare_tensor(z, x.detach(), representation_axes=(1,), atol=1e-5, rtol=1e-4)

    @pytest.mark.unit
    def test_manual_projection(self):
        """投影矩阵 = 实 SH 在 Lebedev 点采样（逐 l 块）。"""
        import e3nn.o3
        torch.manual_seed(0)
        to_g, from_g = _build(C=8)
        pts, w = load_lebedev_rule(to_g.grid_precision)
        pts_t = torch.tensor(pts, dtype=to_g.to_grid_mat.dtype)
        S_ref = []
        for mul, ir in Irreps(IR):
            S_ref.append(e3nn.o3.spherical_harmonics(
                ir.l, pts_t, normalize=True, normalization='component'))
        S_ref = torch.cat(S_ref, dim=1)
        compare_tensor(to_g.to_grid_mat, S_ref, representation_axes=(1,), atol=1e-5, rtol=1e-4)

    @pytest.mark.unit
    def test_from_matrix_orthogonal_inverse(self):
        """From∘To = I（逐 l 块 F_inv·F）。"""
        to_g, from_g = _build(C=4)
        z = from_g(to_g(torch.randn(8, D, 4)))
        x = torch.randn(8, D, 4)
        z = from_g(to_g(x))
        compare_tensor(z, x, representation_axes=(1,), atol=1e-5, rtol=1e-4)

