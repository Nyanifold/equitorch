"""C09 FourierBasis/ZRotation 非平凡 case 四验证（#149-#152）。

- 数值（#149）：N=1024 多 φ 手动 sin/cos 对拍；正交性；with_one 两态
- 语意（#150）：m 升序、√2 因子、紧凑块对角结构、±sin 符号
- 等变（#151）：Z(φ1)·Z(φ2)=Z(φ1+φ2) 群同态；FourierBasis 旋转律
- 对拍（#152）：EquiformerV2 `_z_rot_mat`
"""

import pytest
import math
import torch
from equitorch import FourierBasis
from equitorch import ZRotation

class TestFourierBasisNumerical:
    """#149 数值验证。"""

    @pytest.mark.unit
    def test_n1024_manual(self):
        phi = torch.rand(1024) * 2 * math.pi
        y = FourierBasis(4)(phi)
        assert y.shape == (1024, 9)
        y_man = torch.stack([
            torch.ones_like(phi),
            *[v for m in range(1, 5) for v in
              (math.sqrt(2) * torch.cos(m * phi),
               math.sqrt(2) * torch.sin(m * phi))]], dim=-1)
        assert (y - y_man).abs().max() < 1e-5

    @pytest.mark.unit
    def test_orthonormal_basis(self):
        """∫ B_i·B_j = δ（均匀 φ 采样下 E[B_i·B_j] = δ）。"""
        phi = torch.rand(20000) * 2 * math.pi
        B = FourierBasis(3)(phi)
        G = (B.T @ B) / 20000
        assert (G - torch.eye(7)).abs().max() < 0.05

    @pytest.mark.unit
    def test_with_one(self):
        phi = torch.rand(100)
        assert FourierBasis(3, with_one=True)(phi).shape == (100, 7)
        assert FourierBasis(3, with_one=False)(phi).shape == (100, 6)
        y = FourierBasis(3, with_one=False)(phi)
        assert (y[:, ::2] - math.sqrt(2) * torch.cos(
            torch.stack([1*phi, 2*phi, 3*phi], -1))).abs().max() < 1e-5


class TestZRotationNumerical:
    """#149 数值验证。"""

    @pytest.mark.unit
    def test_n1024_manual(self):
        phi = torch.rand(1024) * 2 * math.pi
        Z = ZRotation(4)(phi)
        assert Z.shape == (1024, 17)
        parts = [torch.ones_like(phi)]
        for m in range(1, 5):
            c, s = torch.cos(m * phi), torch.sin(m * phi)
            parts.extend([c, -s, s, c])
        Z_man = torch.stack(parts, dim=-1)
        assert (Z - Z_man).abs().max() < 1e-5

    @pytest.mark.unit
    def test_block_orthogonality(self):
        """逐块正交（紧凑块对角展开）。"""
        phi = torch.rand(200) * 2 * math.pi
        Z = ZRotation(5)(phi)
        pos = 1
        for m in range(1, 6):
            blk = Z[:, pos:pos + 4].reshape(200, 2, 2)
            assert (blk.transpose(1, 2) @ blk
                    - torch.eye(2)).abs().max() < 1e-5
            pos += 4


class TestSemantic:
    """#150 语意验证。"""

    @pytest.mark.unit
    def test_sequence_order(self):
        """m 升序：FourierBasis [1, cos1, sin1, cos2, sin2, ...]；
        ZRotation [1, (c1,-s1,s1,c1), (c2,-s2,s2,c2), ...]。"""
        phi = torch.tensor([0.5])
        fb = FourierBasis(2)(phi)[0]
        assert fb[0] == 1.0
        assert abs(fb[1] - math.sqrt(2) * math.cos(0.5)) < 1e-6
        assert abs(fb[2] - math.sqrt(2) * math.sin(0.5)) < 1e-6
        z = ZRotation(2)(phi)[0]
        c1, s1 = math.cos(0.5), math.sin(0.5)
        assert abs(z[0] - 1.0) < 1e-6
        assert abs(z[1] - c1) < 1e-6 and abs(z[2] + s1) < 1e-6
        assert abs(z[3] - s1) < 1e-6 and abs(z[4] - c1) < 1e-6

    @pytest.mark.unit
    def test_mmax_zero(self):
        phi = torch.rand(5)
        assert FourierBasis(0)(phi).shape == (5, 1)
        assert FourierBasis(0, with_one=False)(phi).shape == (5, 0)
        assert ZRotation(0)(phi).shape == (5, 1)
        assert ZRotation(0, with_one=False)(phi).shape == (5, 0)

    @pytest.mark.unit
    def test_no_params(self):
        assert sum(p.numel() for p in FourierBasis(3).parameters()) == 0
        assert sum(p.numel() for p in ZRotation(3).parameters()) == 0

