"""C09 FourierBasis/ZRotation 非平凡 case 四验证（#149-#152）。

- 数值（#149）：N=1024 多 φ 手动 sin/cos 对拍；正交性；with_one 两态
- 语意（#150）：m 升序、√2 因子、紧凑块对角结构、±sin 符号
- 等变（#151）：Z(φ1)·Z(φ2)=Z(φ1+φ2) 群同态；FourierBasis 旋转律
- 对拍（#152）：EquiformerV2 `_z_rot_mat`
"""

import pytest
import torch
from equitorch import FourierBasis
from equitorch import ZRotation
from equitorch.tests.utils.symmetry import assert_equivariant

class TestEquivariance:
    """#151 等变。"""

    @pytest.mark.equivariance
    def test_group_homomorphism(self):
        """Z(φ1)·Z(φ2) = Z(φ1+φ2)（紧凑块对角展开逐块）。"""
        a, b = torch.tensor([0.5]), torch.tensor([0.9])
        Za = ZRotation(3)(a)
        Zb = ZRotation(3)(b)
        Zab = ZRotation(3)(a + b)
        # 展开块对角
        def blocks(Z):
            out = [Z[:, 0:1].unsqueeze(-1)]
            pos = 1
            for _ in range(3):
                out.append(Z[:, pos:pos + 4].reshape(1, 2, 2))
                pos += 4
            return out
        for Ba, Bb, Bab in zip(blocks(Za), blocks(Zb), blocks(Zab)):
            assert_equivariant(Ba @ Bb, Bab, atol=1e-05, rtol=0.0)

    @pytest.mark.equivariance
    def test_fourier_rotation_law(self):
        """FourierBasis(φ+ψ) = ZRotation(ψ) 作用（逐 m 块）。"""
        phi, psi = torch.tensor([0.3]), torch.tensor([1.1])
        fb1 = FourierBasis(3)(phi + psi)         # (1, 7)
        fb0 = FourierBasis(3)(phi)
        Z = ZRotation(3)(psi)                    # 紧凑 (1, 13)
        # 逐块作用：m=0 不变；m≥1 (√2c', √2s') = R_ψ·(√2c, √2s)
        assert abs(fb1[0, 0] - fb0[0, 0]) < 1e-6
        pos = 1
        for m in range(1, 4):
            c, s = fb0[0, pos], fb0[0, pos + 1]
            c1, s1 = fb1[0, pos], fb1[0, pos + 1]
            # 紧凑块 [c, −s, s, c]：c 在 +0、s 在 +2
            zc, zs = Z[0, 1 + 4 * (m - 1)], Z[0, 3 + 4 * (m - 1)]
            assert abs(c1 - (zc * c - zs * s)) < 1e-5
            assert abs(s1 - (zs * c + zc * s)) < 1e-5
            pos += 2

