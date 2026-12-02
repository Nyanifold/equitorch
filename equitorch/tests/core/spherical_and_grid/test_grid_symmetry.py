"""C06 ToSphericalGrid/FromSphericalGrid 非平凡 case 四验证（#138-#141）。

非平凡：N=1024、l=0..4、独立channel=128。
base μ=1；多副本的独立函数投影另见统一契约专项：输入 D = Σ o = 25。

- 数值（#138）：N=1024 前向+反向、From∘To 恒等、投影矩阵手动（SH 采样）对拍
- 语意（#139）：拒 parity/SO2、G 与精度、无参数、矩阵 buffer 预计算
- 等变（#140）：旋转两路径（ToGrid→逐点乘积→FromGrid 与直接旋转）
- 对拍（#141）：DPA-4 S2GridNet 原始类（Lebedev 投影矩阵）
"""

from equitorch.tests.utils.symmetry import assert_equivariant
import torch
import pytest
import math
from equitorch import Irreps
from equitorch.core.rotation import RepresentationMatrix
from equitorch.tests.utils.phase3.spherical_grid import D
from equitorch.tests.utils.phase3.spherical_grid import IR
from equitorch.tests.utils.phase3.spherical_grid import _build

class TestGridEquivariance:
    """#140 等变：ToGrid→逐点乘积→FromGrid 与直接旋转两路径。"""

    @staticmethod
    def _rot(irreps, ang):
        full = RepresentationMatrix(irreps).from_eulers(*ang).squeeze(0)
        D_ = {}
        off = 0
        for mul, ir in irreps:
            d = ir.dim
            D_[str(ir)] = full[off:off + d * d].reshape(d, d)
            off += d * d
        return D_

    @staticmethod
    def _rotate(x, irreps, C, D_):
        N = x.shape[0]
        out = []
        off = 0
        for mul, ir in irreps:
            d = ir.dim
            blk = x[:, off:off + d, :].reshape(N, d, C)
            blk = torch.einsum('nmd,lm->nld', blk, D_[str(ir)])
            out.append(blk.reshape(N, d, C))
            off += d
        return torch.cat(out, dim=1)

    @pytest.mark.equivariance
    def test_pointwise_product(self):
        """f = From(To(x)·To(y)) 在旋转下等变。"""
        to_g, from_g = _build(C=16)
        ir_b = Irreps(IR)
        x = torch.randn(4, D, 16)
        y = torch.randn(4, D, 16)
        torch.manual_seed(7)
        for _ in range(3):
            ang = torch.rand(3) * 2 * math.pi
            Di = self._rot(ir_b, ang)
            Do = self._rot(ir_b, ang)
            xr, yr = self._rotate(x, ir_b, 16, Di), \
                self._rotate(y, ir_b, 16, Di)
            f1 = self._rotate(from_g(to_g(x) * to_g(y)), ir_b, 16, Do)
            f2 = from_g(to_g(xr) * to_g(yr))
            assert_equivariant(f1, f2, atol=0.0002, rtol=0.0)

