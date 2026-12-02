# ruff: noqa: E741 - l is the documented angular momentum index
"""Tests for primitives/rotation.py — RepresentationMatrix/Action, 边对齐。

WignerD（Cayley-Klein）测试见同目录 test_wigner_d_*.py。
几何向量及其协向量按 Cartesian 旋转；表示系数按 m 轴旋转，矩阵作用于两个
表示指标，副本/通道不变。截断仅保留局部 SO(2) 域；矩阵差使用完整 Frobenius
或 packed L2，向量差使用逐样本 L2，禁止分量 abs 最大值代替表示范数。
"""

import pytest
import math
import torch
from equitorch import Irreps
from equitorch.core.rotation import RepresentationMatrix

class TestRectangularWignerD:
    """2026-08-17 新增 mmax/inverse：直接生成截断非方阵 Wigner-D。"""

    def _ir(self):
        return Irreps("1x0 + 1x1 + 1x2")

    def _valid_rotations(self, n):
        A = torch.randn(n, 3, 3)
        Q, _ = torch.linalg.qr(A)
        det = torch.det(Q)
        Q[:, :, 2] *= torch.where(det < 0, -1.0, 1.0).unsqueeze(-1)
        return Q.float()

    @pytest.mark.unit
    def test_vector_rect_shapes(self):
        ir = self._ir()
        v = torch.randn(5, 3)
        F = RepresentationMatrix(ir, mmax=1).from_vector(v)
        inverse = RepresentationMatrix(ir, mmax=1, inverse=True).from_vector(v)
        assert F.shape == (5, 7, 9)  # D_red=1+3+3, D_full=1+3+5
        assert inverse.shape == (5, 9, 7)

    @pytest.mark.unit
    def test_matrix_rect_forward_row_norms(self):
        ir = self._ir()
        R = self._valid_rotations(6)
        F = RepresentationMatrix(ir, mmax=1).from_matrix(R)
        row_norms = (F * F).sum(dim=-1)
        assert torch.allclose(row_norms, torch.ones_like(row_norms), atol=1e-5)

    @pytest.mark.unit
    def test_matrix_rect_inverse_block_mean_row_norms(self):
        ir = self._ir()
        R = self._valid_rotations(6)
        inverse = RepresentationMatrix(ir, mmax=1, inverse=True).from_matrix(R)
        for l in range(3):
            rows = inverse[:, l * l : (l + 1) ** 2, :]
            row_norms = (rows * rows).sum(dim=-1)  # (B, 2l+1)
            mean_norm = row_norms.mean(dim=1)
            assert torch.allclose(mean_norm, torch.ones_like(mean_norm), atol=1e-5)

    @pytest.mark.unit
    def test_rect_matches_flat_slicing(self):
        from equitorch.core.rotation import representation_from_matrix

        ir = self._ir()
        R = self._valid_rotations(3)
        mmax = 1
        F = RepresentationMatrix(ir, mmax=mmax).from_matrix(R)
        inverse = RepresentationMatrix(ir, mmax=mmax, inverse=True).from_matrix(R)
        D = representation_from_matrix(ir, R)  # 方阵摊平

        x = torch.randn(3, 9, 4)
        # 正向 = 方阵逐 l 作用后选行
        y = torch.bmm(F, x)
        y_flat = []
        off = 0
        for l in range(3):
            d = 2 * l + 1
            Dl = D[:, off : off + d * d].reshape(3, d, d)
            off += d * d
            xl = x[:, l * l : (l + 1) ** 2, :]
            yl = torch.einsum("bij,bjc->bic", Dl, xl)
            r = min(mmax, l)
            y_flat.append(yl[:, (l - r) : (l + r + 1), :])
        y_flat = torch.cat(y_flat, dim=1)
        assert torch.allclose(y, y_flat, atol=1e-6)

        # 反向 = 方阵转置选列 + T7 rescale
        z = torch.bmm(inverse, y)
        z_flat = []
        off = 0
        y_off = 0
        for l in range(3):
            d = 2 * l + 1
            Dl = D[:, off : off + d * d].reshape(3, d, d)
            off += d * d
            r = min(mmax, l)
            cnt = 2 * r + 1
            yl = y[:, y_off : y_off + cnt, :]
            y_off += cnt
            zl = torch.einsum(
                "bij,bjc->bic", Dl.transpose(-1, -2)[:, :, (l - r) : (l + r + 1)], yl
            )
            if l > mmax:
                zl = zl * math.sqrt((2 * l + 1) / (2 * mmax + 1))
            z_flat.append(zl)
        z_flat = torch.cat(z_flat, dim=1)
        assert torch.allclose(z, z_flat, atol=1e-6)

    @pytest.mark.unit
    def test_full_mmax_roundtrip(self):
        ir = self._ir()
        R = self._valid_rotations(4)
        F = RepresentationMatrix(ir, mmax=2).from_matrix(R)
        inverse = RepresentationMatrix(ir, mmax=2, inverse=True).from_matrix(R)
        x = torch.randn(4, 9, 3)
        y = torch.bmm(F, x)
        z = torch.bmm(inverse, y)
        assert torch.allclose(z, x, atol=1e-5)


class TestRectangularWignerDS2Expectation:
    """S² 均匀边向量下，截断反向 Wigner-D 的逐元素期望方差保持。"""

    @pytest.mark.unit
    def test_inverse_row_norm_expectation_over_s2(self):
        torch.manual_seed(0)
        ir = Irreps("1x0 + 1x1 + 1x2 + 1x3")
        n = 30000
        v = torch.randn(n, 3)
        v = v / v.norm(dim=1, keepdim=True)
        mmax = 1
        inverse = RepresentationMatrix(ir, mmax=mmax, inverse=True).from_vector(
            v
        )  # (n, 16, 10)
        row_norm2 = (inverse * inverse).sum(dim=-1).mean(dim=0)  # (16,)
        for l in range(4):
            blk = row_norm2[l * l : (l + 1) ** 2]
            assert torch.allclose(
                blk,
                torch.ones_like(blk),
                atol=0.01,
            ), f"l={l}: E[r²] over S² 偏离 1: {blk.tolist()}"

