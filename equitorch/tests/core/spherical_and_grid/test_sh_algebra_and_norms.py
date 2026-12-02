"""Tests for SphericalHarmonics（l_max 构造，2026-08-10 用户确认接口）。"""

import math
import torch
import pytest
from equitorch import SphericalHarmonics

class TestSphericalHarmonicsSemantic:
    """#144 语意验证。"""

    @pytest.mark.unit
    def test_l0_constant(self):
        sh = SphericalHarmonics(l_max=0, normalization='component')
        y = sh(torch.ones(5, 3) / math.sqrt(3))
        assert torch.allclose(y[:, 0], torch.ones(5))

    @pytest.mark.unit
    def test_unsold_theorem(self):
        """‖Y^l(r̂)‖² = 2l+1 对任意方向（逐 l 块）。"""
        sh = SphericalHarmonics(l_max=3, normalization='component')
        r = torch.randn(1000, 3)
        r = r / r.norm(dim=-1, keepdim=True)
        y = sh(r)
        for l in range(4):
            vals = (y[..., l * l: l * l + 2 * l + 1] ** 2).sum(dim=-1)
            assert vals.std() < 1e-5, f"l={l}: std={vals.std():.1e}"
            assert abs(vals.mean() - (2 * l + 1)) < 1e-5

    @pytest.mark.unit
    def test_component_variance(self):
        """逐元素方差 ≈ 1（球面均匀采样）。"""
        r = torch.randn(2000, 3)
        r = r / r.norm(dim=-1, keepdim=True)
        sh = SphericalHarmonics(l_max=3, normalization='component')
        y = sh(r)
        for l in range(1, 4):  # l=0 单分量（常数 1，var=0）
            var = y[..., l * l: l * l + 2 * l + 1].var(dim=0).mean().item()
            assert abs(var - 1.0) < 0.1, f"l={l}: var={var:.3f}"

    @pytest.mark.unit
    def test_l1_order(self):
        """Y^1(r̂) = √3·(y, z, x)（分量序）。"""
        sh = SphericalHarmonics(l_max=1, normalization='component')
        rt3 = math.sqrt(3)
        r = torch.tensor([[1., 0, 0], [0, 1., 0], [0, 0, 1.]])
        y = sh(r)[..., 1:4]  # l=1 块
        assert torch.allclose(y[0], torch.tensor([0., 0., rt3]), atol=1e-6)  # +x
        assert torch.allclose(y[1], torch.tensor([rt3, 0., 0.]), atol=1e-6)  # +y
        assert torch.allclose(y[2], torch.tensor([0., rt3, 0.]), atol=1e-6)  # +z

    @pytest.mark.unit
    def test_lmax_shape_and_irreps(self):
        """l_max 输出 Σ(2l+1)；so3/o3_irreps 属性（2026-08-10 接口）。"""
        sh = SphericalHarmonics(l_max=3)
        y = sh(torch.randn(4, 3))
        assert y.shape == (4, 1 + 3 + 5 + 7)  # 16
        assert str(sh.so3_irreps) == '1x0 + 1x1 + 1x2 + 1x3'
        assert str(sh.o3_irreps) == '1x0e + 1x1o + 1x2e + 1x3o'
        assert sh.irreps_out is sh.o3_irreps
        # 不允许指定 parity（接口：仅 l_max + 归一化）
        with pytest.raises(TypeError):
            SphericalHarmonics(l_max=1, p_in=-1)
        with pytest.raises(ValueError):
            SphericalHarmonics(l_max=-1)

    @pytest.mark.unit
    def test_normalize_input(self):
        """normalize_input=True 内部归一化（非单位向量）；False 关闭。"""
        sh = SphericalHarmonics(l_max=1, normalize_input=True)
        y1 = sh(torch.tensor([[0., 0., 2.]]))[..., 1:4]
        y2 = sh(torch.tensor([[0., 0., 1.]]))[..., 1:4]
        assert (y1 - y2).abs().max() < 1e-6  # 归一化后等价
        sh_raw = SphericalHarmonics(l_max=1, normalize_input=False)
        y3 = sh_raw(torch.tensor([[0., 0., 1.]]))[..., 1:4]
        assert (y3 - y2).abs().max() < 1e-6


class TestSphericalHarmonicsNumerical:
    """#143 数值验证（N=1024 非平凡、归一化三选一）。"""

    @pytest.mark.unit
    def test_n1024(self):
        sh = SphericalHarmonics(l_max=4, normalization='component')
        r = torch.randn(1024, 3)
        r = r / r.norm(dim=-1, keepdim=True)
        y = sh(r)
        assert y.shape == (1024, 25)  # Σ_{l=0..4}(2l+1)
        assert torch.isfinite(y).all()

    @pytest.mark.unit
    def test_all_normalizations(self):
        r = torch.randn(500, 3)
        r = r / r.norm(dim=-1, keepdim=True)
        for norm in ['component', 'norm', 'integral']:
            sh = SphericalHarmonics(l_max=2, normalization=norm)
            y = sh(r)
            assert not torch.isnan(y).any(), f"NaN in {norm}"
        # norm：Σ|Y^l|² = 1（逐 l 块）；integral：∫ = 1（Σ·4π/N ≈ 1）
        sh_n = SphericalHarmonics(l_max=2, normalization='norm')
        for l in range(3):
            v = (sh_n(r)[..., l * l: l * l + 2 * l + 1] ** 2).sum(-1).mean()
            assert abs(v - 1.0) < 1e-3, f"l={l}: {v}"
        sh_i = SphericalHarmonics(l_max=2, normalization='integral')
        for l in range(3):
            v = (sh_i(r)[..., l * l: l * l + 2 * l + 1] ** 2).sum(-1).mean()
            assert abs(v - (2 * l + 1) / (4 * math.pi)) < 1e-2, f"l={l}: {v}"


