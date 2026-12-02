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
from equitorch import RepresentationAction
from equitorch import RepresentationMatrix
from equitorch import SO3ToSO2
from equitorch.tests.utils.phase3.so2_so3 import SO2
from equitorch.tests.utils.phase3.so2_so3 import SO3
from equitorch.tests.utils.phase3.so2_so3 import _rotate_so2_z
from equitorch.tests.utils.phase3.so2_so3 import _rotate_so3_z

class TestEquivariance:
    r"""z 旋转两路径一致：旋转 SO3 → 转换 ≡ 转换 → SO2 旋转。"""

    @pytest.mark.equivariance
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_z_rotation_equivariance(self, dtype):
        r"""mean(batch, channel) 后对等变维 torch.norm(p=2)。"""
        torch.manual_seed(0)
        N, C = 8, 3
        phi = 0.7
        so3so2 = SO3ToSO2((SO3, C), (SO2, C))
        x = torch.randn(N, SO3.dim, C, dtype=dtype)
        # 路径 A：先 SO3 z 旋转再转换
        y_a = so3so2(_rotate_so3_z(x, SO3, phi))
        # 路径 B：先转换再 SO2 旋转
        y_b = _rotate_so2_z(so3so2(x), SO2, phi)
        resid = (y_a - y_b).mean(dim=(0, 2))  # mean(batch, channel)
        err = resid.norm(p=2)  # 等变维 2-norm
        tol = 1e-5 if dtype == torch.float32 else 1e-10
        assert err < tol, f"z-rotation equivariance err={err.item()}"

    @pytest.mark.equivariance
    def test_manual_z_matches_representation_action(self):
        r"""手动 z 旋转与 equitorch RepresentationAction(R_z) 一致（约定锚定）。

        注：`_matrix_to_quaternion` 已于 2026-08-10 修复（Shepperd 正确
        实现 + det=-1 proper 部分），`from_matrix` 可用；此处仍用
        `from_eulers(φ, 0, 0)`（ZYZ 内旋 β=γ=0 → 纯 R_z(φ)）锚定约定。
        """
        torch.manual_seed(0)
        N, C = 6, 2
        phi = 0.7
        x = torch.randn(N, SO3.dim, C, dtype=torch.float64)
        phi_t = torch.tensor([phi], dtype=torch.float64)
        D = RepresentationMatrix(SO3).from_eulers(phi_t, phi_t * 0, phi_t * 0)
        x_rot = RepresentationAction((SO3, C))(x, D)
        x_man = _rotate_so3_z(x, SO3, phi)
        assert (x_rot - x_man).abs().max() < 1e-10

    @pytest.mark.equivariance
    def test_so2_z_matches_zrotation_module(self):
        """手动 SO2 旋转与 equitorch ZRotation 紧凑块一致（约定锚定）。"""
        from equitorch import ZRotation

        torch.manual_seed(0)
        N, C = 5, 2
        phi = 0.7
        x = torch.randn(N, SO2.dim, C, dtype=torch.float64)
        y_man = _rotate_so2_z(x, SO2, phi)
        y_rot = x.clone()
        off = 0
        for mul_m, ir2 in SO2:
            m = ir2.m
            if m == 0:
                off += mul_m
                continue
            zblk = ZRotation(m, with_one=True)(torch.tensor([phi], dtype=x.dtype))[0]
            lo, hi = 1 + 4 * (m - 1), 5 + 4 * (m - 1)
            r2 = zblk[lo:hi].reshape(2, 2)  # [[c,-s],[s,c]]（第 0 位是 m=0 的 1）
            seg = y_rot[..., off : off + 2 * mul_m, :].reshape(N, 2, mul_m, C)
            seg2 = torch.einsum("ij,njmc->nimc", r2, seg)
            y_rot[..., off : off + 2 * mul_m, :] = seg2.reshape(N, 2 * mul_m, C)
            off += 2 * mul_m
        assert (y_man - y_rot).abs().max() < 1e-12

