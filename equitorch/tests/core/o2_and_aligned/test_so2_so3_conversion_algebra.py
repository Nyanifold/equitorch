r"""SO3ToSO2 / SO2ToSO3 / ToEuc / FromEuc 验证。

- 语义：手动 index 对拍（非平凡用例含 l≥1 且 mul>1 块，16 号 §7.2 教训），fp32+fp64
- roundtrip：SO3ToSO2 与 SO2ToSO3 互为精确逆（双向）
- 等变：SO3 绕 z 旋转 → 转换，与先转换再 SO2 旋转一致；
  比较 `mean(batch, channel)` 后对等变维 `torch.norm(p=2)`（禁 abs(diff)）
- ToEuc/FromEuc：l=1 手动置换对拍（含 mul>1、C>1）、roundtrip、其他 l 透传、
  SphericalHarmonics 物理对照（Y^1 = √3·(x,y,z)）

参考布局（手算基准）：
- so3 = 2x0e+3x1e+1x2e，D=16：
  l=0 (μ=2) 起 0：m0→[0,1]
  l=1 (μ=3) 起 2：[m-1→2,3,4] [m0→5,6,7] [m+1→8,9,10]
  l=2 (μ=1) 起 11：[m-2→11] [m-1→12] [m0→13] [m+1→14] [m+2→15]
- so2 = 6x0+4x1+1x2，D=16：
  |m|=0（6 槽）：l0→[0,1]，l1→[5,6,7]，l2→[13]
  |m|=1 cos（4 槽）：l1→[8,9,10]，l2→[14]；sin（4 槽）：l1→[2,3,4]，l2→[12]
  |m|=2 cos（1 槽）→[15]；sin（1 槽）→[11]
- SO3ToSO2 perm = [0,1,5,6,7,13, 8,9,10,14, 2,3,4,12, 15,11]
- 截断 so2=6x0+4x1（mmax=1）：perm = [0,1,5,6,7,13, 8,9,10,14, 2,3,4,12]
- ToEuc("1x0e+2x1e+3x2e")（l=1 μ=2，起 1；l=2 μ=3 起 7）：
  perm = [0, 5,6, 1,2, 3,4, 7..21]
- FromEuc 同 irreps：perm = [0, 3,4, 5,6, 1,2, 7..21]
"""

import math
import pytest
import torch
from equitorch import ChanneledIrreps
from equitorch import FromEuc
from equitorch import Irreps
from equitorch import SO2RealIrreps
from equitorch import SO2ToSO3
from equitorch import SO2AlignedToSO3
from equitorch import SO3ToSO2
from equitorch import SO3ToSO2Aligned
from equitorch import SphericalHarmonics
from equitorch import ToEuc
from equitorch.tests.utils.phase3.so2_so3 import PERM_FULL
from equitorch.tests.utils.phase3.so2_so3 import PERM_TRUNC
from equitorch.tests.utils.phase3.so2_so3 import SO2
from equitorch.tests.utils.phase3.so2_so3 import SO3
from equitorch.tests.utils.phase3.so2_so3 import _expected_marker
from equitorch.tests.utils.phase3.so2_so3 import _marker_input

class TestSO3ToSO2Semantic:
    """手动 index 对拍（非平凡用例，l≥1 且 mul>1 块）。"""

    @pytest.mark.unit
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_manual_index_channeled(self, dtype):
        torch.manual_seed(0)
        N, C = 4, 3
        m = SO3ToSO2((SO3, C), (SO2, C))
        x = _marker_input(SO3.dim, C, N, dtype)
        y = m(x)
        assert y.shape == (N, SO2.dim, C)
        assert torch.equal(y, _expected_marker(PERM_FULL, C, N, dtype))

    @pytest.mark.unit
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_manual_index_plain(self, dtype):
        """普通 Irreps（C=1）2D 输入。"""
        N = 4
        m = SO3ToSO2(SO3, SO2)
        x = torch.arange(SO3.dim, dtype=dtype).expand(N, SO3.dim)
        y = m(x)
        assert y.shape == (N, SO2.dim)
        assert torch.equal(y, x.index_select(1, torch.tensor(PERM_FULL)))

    @pytest.mark.unit
    def test_m_truncation(self):
        """so2 只保留 |m| ≤ 1：|m|=2 分量被丢弃，输出 D=14。"""
        so2_trunc = SO2RealIrreps("6x0 + 4x1")
        N, C = 2, 2
        m = SO3ToSO2((SO3, C), (so2_trunc, C))
        assert m.so2_irreps.dim == 14
        x = _marker_input(SO3.dim, C, N, torch.float64)
        y = m(x)
        assert y.shape == (N, 14, C)
        assert torch.equal(y, _expected_marker(PERM_TRUNC, C, N, torch.float64))
        # 被丢弃的 |m|=2 源分量（src 11、15）不得出现在输出
        assert 11 not in PERM_TRUNC and 15 not in PERM_TRUNC

    @pytest.mark.unit
    def test_channeled_tuple_input(self):
        """(Irreps|str, C) 元组路径（channeled_coerce）。"""
        m = SO3ToSO2(("2x0e + 3x1e + 1x2e", 2), ("6x0 + 4x1 + 1x2", 2))
        assert m.num_channels == 2
        x = torch.randn(3, SO3.dim, 2)
        assert m(x).shape == (3, 16, 2)





class TestSO2ToSO3Semantic:
    """SO2ToSO3 手动对拍（与 SO3ToSO2 的 perm 互为逆）。"""

    @pytest.mark.unit
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_manual_index_channeled(self, dtype):
        N, C = 3, 4
        m = SO2ToSO3((SO2, C), (SO3, C))
        x = _marker_input(SO2.dim, C, N, dtype)
        y = m(x)
        assert y.shape == (N, SO3.dim, C)
        # 期望 = x 在 SO2 perm（PERM_FULL）下的逆序：y[k] = x[src] 且
        # x[j] 由 PERM_FULL[j] 给出 → y 的第 k 槽应等于 x[PERM_FULL^-1[k]]
        inv = [0] * len(PERM_FULL)
        for j, src in enumerate(PERM_FULL):
            inv[src] = j
        assert torch.equal(y, _expected_marker(inv, C, N, dtype))



class TestRoundtrip:
    """SO3ToSO2 与 SO2ToSO3 互为逆（双向、纯置换 → 逐位恒等）。"""

    @pytest.mark.unit
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("C", [1, 3])
    def test_so3_so2_so3(self, dtype, C):
        torch.manual_seed(0)
        N = 4
        spec3 = SO3 if C == 1 else ChanneledIrreps(SO3, C)
        spec2 = SO2 if C == 1 else ChanneledIrreps(SO2, C)
        so2so3 = SO2ToSO3(spec2, spec3)
        so3so2 = SO3ToSO2(spec3, spec2)
        if C == 1:
            x = torch.randn(N, SO3.dim, dtype=dtype)
            y = so3so2(x)
            assert y.shape == (N, SO2.dim)
            z = so2so3(y)
        else:
            x = torch.randn(N, SO3.dim, C, dtype=dtype)
            y = so3so2(x)
            z = so2so3(y)
        assert torch.equal(z, x)

    @pytest.mark.unit
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_so2_so3_so2(self, dtype):
        torch.manual_seed(0)
        N, C = 3, 2
        x = torch.randn(N, SO2.dim, C, dtype=dtype)
        y = SO2ToSO3((SO2, C), (SO3, C))(x)
        z = SO3ToSO2((SO3, C), (SO2, C))(y)
        assert torch.equal(z, x)


class TestToEuc:
    r"""ToEuc：l=1 手动置换对拍（mul>1、C>1）、roundtrip、透传、物理对照。"""

    IRREPS = Irreps("1x0e + 2x1e + 3x2e")
    PERM = [0, 5, 6, 1, 2, 3, 4] + list(range(7, 22))

    @pytest.mark.unit
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_manual_index_channeled(self, dtype):
        torch.manual_seed(0)
        N, C = 3, 4
        m = ToEuc((self.IRREPS, C))
        x = _marker_input(self.IRREPS.dim, C, N, dtype)
        y = m(x)
        assert y.shape == x.shape
        assert torch.equal(y, _expected_marker(self.PERM, C, N, dtype))

    @pytest.mark.unit
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_manual_index_plain(self, dtype):
        N = 2
        m = ToEuc(self.IRREPS)
        x = torch.arange(self.IRREPS.dim, dtype=dtype).expand(N, -1)
        assert torch.equal(m(x), x.index_select(1, torch.tensor(self.PERM)))

    @pytest.mark.unit
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_roundtrip(self, dtype):
        torch.manual_seed(0)
        N, C = 3, 2
        x = torch.randn(N, self.IRREPS.dim, C, dtype=dtype)
        assert torch.equal(FromEuc((self.IRREPS, C))(ToEuc((self.IRREPS, C))(x)), x)
        assert torch.equal(ToEuc((self.IRREPS, C))(FromEuc((self.IRREPS, C))(x)), x)

    @pytest.mark.unit
    def test_other_l_passthrough(self):
        """l≠1 块原样透传（l=2 块起 7、长 15）。"""
        torch.manual_seed(0)
        x = torch.randn(3, self.IRREPS.dim, 2)
        y = ToEuc((self.IRREPS, 2))(x)
        assert torch.equal(y[:, 7:, :], x[:, 7:, :])

    @pytest.mark.unit
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_sh_l1_is_euclid_times_sqrt3(self, dtype):
        r"""物理对照：Y^1 = √3·(y,z,x) → ToEuc 后 = √3·(x,y,z) = √3·r̂。

        模块本身不做 √3 缩放——SH 输出已含 √3；该断言同时固定分量置换
        与“无额外缩放”。
        """
        torch.manual_seed(0)
        N = 100
        r = torch.randn(N, 3, dtype=dtype)
        r = r / r.norm(dim=-1, keepdim=True)
        sh = SphericalHarmonics(l_max=1, normalization="component")(r)[..., 1:4]
        assert sh.shape == (N, 3)
        y = ToEuc("1x1")(sh)
        rtol = 1e-4 if dtype == torch.float32 else 1e-8
        atol = 1e-5 if dtype == torch.float32 else 1e-10
        assert torch.allclose(y, math.sqrt(3) * r, rtol=rtol, atol=atol), (
            "ToEuc(SH) should equal √3·r̂"
        )
        # FromEuc 逆：√3·r̂ → SH
        z = FromEuc("1x1")(math.sqrt(3) * r)
        assert torch.allclose(z, sh, rtol=rtol, atol=atol)
        # 方向抽查：x̂ → SH=(0,0,√3) → ToEuc=(√3,0,0)
        xh = torch.tensor([[1.0, 0.0, 0.0]], dtype=dtype)
        yh = ToEuc("1x1")(SphericalHarmonics(l_max=1)(xh)[..., 1:4])
        assert torch.allclose(
            yh, torch.tensor([[math.sqrt(3), 0, 0]], dtype=dtype), rtol=rtol, atol=atol
        )



class TestAlignedModules:
    """2026-08-17 SO3ToSO2Aligned / SO2AlignedToSO3：一步对齐 + m 置换。"""

    def _rot(self, B):
        from equitorch.core.rotation import representation_from_matrix

        A = torch.randn(B, 3, 3)
        Q, _ = torch.linalg.qr(A)
        det = torch.det(Q)
        Q[:, :, 2] *= torch.where(det < 0, -1.0, 1.0).unsqueeze(-1)
        return Q.float(), representation_from_matrix

    @pytest.mark.unit
    def test_forward_matches_two_step(self):
        so3 = Irreps("1x0 + 1x1 + 1x2")
        mmax, B, C = 1, 5, 64
        Q, rep_fn = self._rot(B)
        from equitorch.core.rotation import RepresentationAction

        x = torch.randn(B, so3.dim, C)
        align = SO3ToSO2Aligned(ChanneledIrreps(so3, C), mmax)
        F = rep_fn(so3, Q, mmax=mmax)
        y = align(x, F)
        # 两步: RepresentationAction 全旋转 -> SO3ToSO2(mmax)
        Dfull = rep_fn(so3, Q)
        xrot = RepresentationAction((so3, C))(x, Dfull)
        y2 = SO3ToSO2((so3, C), mmax=mmax)(xrot)
        assert torch.allclose(y, y2, atol=1e-5)

    @pytest.mark.unit
    def test_dense_flat_match(self):
        so3 = Irreps("1x0 + 1x1 + 1x2")
        mmax, B, C = 1, 4, 32
        Q, rep_fn = self._rot(B)
        x = torch.randn(B, so3.dim, C)
        align = SO3ToSO2Aligned(ChanneledIrreps(so3, C), mmax)
        align_inv = SO2AlignedToSO3(ChanneledIrreps(so3, C), mmax)
        F = rep_fn(so3, Q, mmax=mmax)
        backward_matrix = rep_fn(so3, Q, mmax=mmax, inverse=True)
        Ff = rep_fn(so3, Q, mmax=mmax, flat=True)
        If = rep_fn(so3, Q, mmax=mmax, inverse=True, flat=True)
        y = align(x, F)
        z = align_inv(y, backward_matrix)
        yf = SO3ToSO2Aligned(ChanneledIrreps(so3, C), mmax, matrix_format="packed")(
            x, Ff
        )
        zf = SO2AlignedToSO3(ChanneledIrreps(so3, C), mmax, matrix_format="packed")(
            yf, If
        )
        assert torch.allclose(y, yf, atol=1e-6)
        assert torch.allclose(z, zf, atol=1e-6)

    @pytest.mark.unit
    def test_nonuniform_mul(self):
        so3 = Irreps("2x1 + 1x2")
        mmax, B, C = 1, 3, 64
        Q, rep_fn = self._rot(B)
        x = torch.randn(B, so3.dim, C)
        align = SO3ToSO2Aligned(ChanneledIrreps(so3, C), mmax)
        y = align(x, rep_fn(so3, Q, mmax=mmax))
        assert y.shape == (B, 9, C)
        z = SO2AlignedToSO3(ChanneledIrreps(so3, C), mmax)(
            y, rep_fn(so3, Q, mmax=mmax, inverse=True)
        )
        assert z.shape == (B, so3.dim, C)

    @pytest.mark.unit
    def test_full_mmax_roundtrip(self):
        so3 = Irreps("1x0 + 1x1 + 1x2")
        B, C = 3, 32
        Q, rep_fn = self._rot(B)
        x = torch.randn(B, so3.dim, C)
        y = SO3ToSO2Aligned(ChanneledIrreps(so3, C), mmax=2)(x, rep_fn(so3, Q, mmax=2))
        z = SO2AlignedToSO3(ChanneledIrreps(so3, C), mmax=2)(
            y, rep_fn(so3, Q, mmax=2, inverse=True)
        )
        assert torch.allclose(z, x, atol=1e-5)

