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

import pytest
import torch
from equitorch import FromEuc
from equitorch import Irreps
from equitorch import SO2RealIrreps
from equitorch import SO2ToSO3
from equitorch import SO3ToSO2
from equitorch import ToEuc
from equitorch.tests.utils.phase3.so2_so3 import PERM_FULL
from equitorch.tests.utils.phase3.so2_so3 import PERM_TRUNC
from equitorch.tests.utils.phase3.so2_so3 import SO2
from equitorch.tests.utils.phase3.so2_so3 import SO3
from equitorch.tests.utils.phase3.so2_so3 import _expected_marker
from equitorch.tests.utils.phase3.so2_so3 import _marker_input

class TestSO3ToSO2Semantic:
    """手动 index 对拍（非平凡用例，l≥1 且 mul>1 块）。"""





    @pytest.mark.contract
    def test_inconsistent_mul_raises(self):
        with pytest.raises(ValueError, match="inconsistent"):
            SO3ToSO2(SO3, SO2RealIrreps("5x0 + 4x1 + 1x2"))

    @pytest.mark.contract
    def test_channel_mismatch_raises(self):
        with pytest.raises(ValueError, match="channel mismatch"):
            SO3ToSO2((SO3, 2), (SO2, 3))

    @pytest.mark.contract
    def test_no_params_and_buffer(self):
        m = SO3ToSO2(SO3, SO2)
        assert sum(p.numel() for p in m.parameters()) == 0
        assert m.perm.dtype == torch.int64
        assert m.perm.tolist() == PERM_FULL


class TestSO2ToSO3Semantic:
    """SO2ToSO3 手动对拍（与 SO3ToSO2 的 perm 互为逆）。"""


    @pytest.mark.contract
    def test_missing_m_raises(self):
        with pytest.raises(ValueError, match="missing"):
            SO2ToSO3(SO2RealIrreps("6x0 + 4x1"), SO3)


class TestToEuc:
    r"""ToEuc：l=1 手动置换对拍（mul>1、C>1）、roundtrip、透传、物理对照。"""

    IRREPS = Irreps("1x0e + 2x1e + 3x2e")
    PERM = [0, 5, 6, 1, 2, 3, 4] + list(range(7, 22))






    @pytest.mark.contract
    def test_no_params(self):
        assert sum(p.numel() for p in ToEuc(self.IRREPS).parameters()) == 0
        assert sum(p.numel() for p in FromEuc(self.IRREPS).parameters()) == 0


class TestMmax:
    """2026-08-17 新增 mmax 参数：自动构造截断 SO2 / 截断 SO3 输出。"""

    @pytest.mark.contract
    def test_so3_to_so2_mmax_auto_truncated(self):
        m = SO3ToSO2((SO3, 2), mmax=1)
        assert m.so2_irreps == SO2RealIrreps("6x0 + 4x1")
        assert m.mmax == 1
        N, C = 2, 2
        x = _marker_input(SO3.dim, C, N, torch.float64)
        y = m(x)
        assert y.shape == (N, 14, C)
        assert torch.equal(y, _expected_marker(PERM_TRUNC, C, N, torch.float64))

    @pytest.mark.contract
    def test_so3_to_so2_mmax_auto_full(self):
        m = SO3ToSO2((SO3, 2), mmax=2)
        assert m.so2_irreps == SO2
        N, C = 2, 2
        x = _marker_input(SO3.dim, C, N, torch.float64)
        y = m(x)
        assert y.shape == (N, SO2.dim, C)
        assert torch.equal(y, _expected_marker(PERM_FULL, C, N, torch.float64))

    @pytest.mark.contract
    def test_so3_to_so2_mmax_channeled(self):
        """mmax 自动构造时必须继承 SO3 侧 channel 数。"""
        m = SO3ToSO2((SO3, 3), mmax=1)
        assert m.num_channels == 3
        assert m.so2_irreps.dim == 14
        x = torch.randn(2, SO3.dim, 3)
        assert m(x).shape == (2, 14, 3)

    @pytest.mark.contract
    def test_so3_to_so2_requires_arg(self):
        with pytest.raises(ValueError, match="so2_irreps 或 mmax"):
            SO3ToSO2(SO3)

    @pytest.mark.contract
    def test_so2_to_so3_mmax_reduced(self):
        so2_trunc = SO2RealIrreps("6x0 + 4x1")
        m = SO2ToSO3(so2_trunc, SO3, mmax=1)
        assert m.mmax == 1
        x = torch.arange(SO3.dim, dtype=torch.float64).expand(2, SO3.dim)
        y = SO3ToSO2(SO3, mmax=1)(x)  # (2, 14)
        z = m(y)
        assert z.shape == (2, 14)
        # 期望 = 全 SO3 中 |m|≤1 的行（l=0 m0; l=1 m=-1..+1; l=2 m=-1..+1）
        mask = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14]
        assert torch.equal(z, x.index_select(1, torch.tensor(mask)))

    @pytest.mark.contract
    def test_so2_to_so3_mmax_full_roundtrip(self):
        so2_trunc = SO2RealIrreps("6x0 + 4x1 + 1x2")
        N, C = 3, 2
        m = SO2ToSO3((so2_trunc, C), (SO3, C), mmax=2)
        x = torch.randn(N, SO3.dim, C, dtype=torch.float64)
        y = SO3ToSO2((SO3, C), mmax=2)(x)
        z = m(y)
        assert torch.equal(z, x)

    @pytest.mark.contract
    def test_so2_to_so3_mmax_missing_raises(self):
        with pytest.raises(ValueError, match="missing"):
            SO2ToSO3(SO2RealIrreps("6x0"), SO3, mmax=1)

    @pytest.mark.contract
    def test_so2_to_so3_mmax_extra_raises(self):
        with pytest.raises(ValueError, match="> mmax"):
            SO2ToSO3(SO2RealIrreps("6x0 + 4x1 + 1x2"), SO3, mmax=1)

