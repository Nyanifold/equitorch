# ruff: noqa: E741 - l is the documented angular momentum index
"""Tests for primitives/rotation.py — RepresentationMatrix/Action, 边对齐。

WignerD（Cayley-Klein）测试见同目录 test_wigner_d_*.py。
几何向量及其协向量按 Cartesian 旋转；表示系数按 m 轴旋转，矩阵作用于两个
表示指标，副本/通道不变。截断仅保留局部 SO(2) 域；矩阵差使用完整 Frobenius
或 packed L2，向量差使用逐样本 L2，禁止分量 abs 最大值代替表示范数。
"""

import pytest
import torch
from equitorch import Irreps
from equitorch.core.rotation import RepresentationMatrix
from equitorch.core.rotation import RepresentationAction
from equitorch.core.rotation import build_edge_quaternion
from equitorch.tests.utils.phase3.rotation import _flat_to_dense

class TestRepresentationMatrix:
    @pytest.mark.unit
    def test_identity(self):
        D = RepresentationMatrix(Irreps("1x0e+1x1o")).from_eulers(
            torch.zeros(1), torch.zeros(1), torch.zeros(1)
        )
        I_flat = torch.cat([torch.eye(2 * l + 1).reshape(-1) for l in range(2)])
        assert torch.linalg.vector_norm(D.squeeze(0) - I_flat) < 1e-5

    @pytest.mark.unit
    def test_mul_broadcast(self):
        """同一 l 的 mul 副本共享同一块（摊平每 irrep 一份）。"""
        ir = Irreps("2x0e + 3x1o")
        D = RepresentationMatrix(ir).from_eulers(
            torch.tensor([0.5]), torch.tensor([1.0]), torch.tensor([1.5])
        )
        assert D.shape[-1] == 1 + 9  # 每 irrep 一份，mul 不复制

    @pytest.mark.unit
    def test_from_quaternion(self):
        q = torch.tensor([[1.0, 0, 0, 0]])
        D = RepresentationMatrix(Irreps("1x0e+1x1o")).from_quaternion(q)
        I_flat = torch.cat([torch.eye(2 * l + 1).reshape(-1) for l in range(2)])
        assert torch.linalg.vector_norm(D.squeeze(0) - I_flat) < 1e-5

    @pytest.mark.unit
    def test_from_matrix_identity(self):
        R = torch.eye(3).unsqueeze(0)
        D = RepresentationMatrix(Irreps("1x0e+1x1o")).from_matrix(R)
        I_flat = torch.cat([torch.eye(2 * l + 1).reshape(-1) for l in range(2)])
        assert torch.linalg.vector_norm(D.squeeze(0) - I_flat) < 1e-5


class TestRepresentationAction:
    @pytest.mark.unit
    def test_shapes(self):
        ir = Irreps("3x0e+2x1o+1x2e")
        rm = RepresentationMatrix(ir)
        act = RepresentationAction(ir)
        D = rm.from_eulers(
            torch.tensor([0.5]), torch.tensor([1.0]), torch.tensor([1.5])
        )
        assert D.shape == (1, 1 + 9 + 25)  # (batch, Σ(2l+1)²)
        x = torch.randn(4, ir.dim)
        y = act(x, rep=D.squeeze(0))
        assert y.shape == x.shape

    @pytest.mark.unit
    def test_forward_inv(self):
        """D·Dᵀ = inverse（摊平块内正交）。"""
        ir = Irreps("1x0e+1x1o")
        D = RepresentationMatrix(ir).from_eulers(
            torch.tensor([0.5]), torch.tensor([1.2]), torch.tensor([2.0])
        )
        D_dense = _flat_to_dense(D, ir)
        inverse = torch.eye(ir.dim)
        assert (
            torch.linalg.matrix_norm(
                D_dense @ D_dense.transpose(-1, -2) - inverse
            ).max()
            < 5e-4
        )


class TestEdgeAlignment:
    @pytest.mark.unit
    def test_align_to_z(self):
        v = torch.randn(50, 3)
        v = v / v.norm(dim=-1, keepdim=True)
        q = build_edge_quaternion(v)
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        R = torch.stack(
            [
                torch.stack(
                    [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                    dim=-1,
                ),
                torch.stack(
                    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                    dim=-1,
                ),
                torch.stack(
                    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
                    dim=-1,
                ),
            ],
            dim=-2,
        )
        v_aligned = torch.einsum("bij,bj->bi", R, v)
        target = torch.tensor([0.0, 0.0, 1.0])
        assert torch.linalg.vector_norm(v_aligned - target, dim=-1).max() < 1e-4

    @pytest.mark.unit
    def test_edge_zero(self):
        q = build_edge_quaternion(torch.zeros(3))
        assert not torch.isnan(q).any()

    @pytest.mark.unit
    def test_representation_from_vector(self):
        """边对齐表示：作用于边向量对应的 l=1 特征。"""
        from equitorch.tests.utils import sh_all

        sh = sh_all(1)
        rep = RepresentationMatrix(sh.irreps_out)
        v = torch.tensor([[1.0, 0.0, 0.0]])  # +x
        D = rep.from_vector(v).squeeze(0)
        # D 是旋转矩阵（yzx 基），应正交
        D_dense = _flat_to_dense(D, sh.irreps_out)
        inverse = torch.eye(4)
        assert torch.linalg.matrix_norm(D_dense @ D_dense.T - inverse) < 1e-4


class TestRepresentationActionBatchedChanneled:
    """2026-08-17 修复：batched rep + channeled 输入的 broadcast bug。"""

    @pytest.mark.unit
    def test_nonuniform_mul_channeled(self):
        ir = Irreps("2x1 + 1x2")
        B, C = 5, 64
        rm = RepresentationMatrix(ir)
        act = RepresentationAction((ir, C))
        R, _ = torch.linalg.qr(torch.randn(B, 3, 3))
        R[:, :, 0] *= torch.linalg.det(R).sign().unsqueeze(-1)
        D = rm.from_matrix(R)
        x = torch.randn(B, ir.dim, C)
        y = act(x, D)
        # 手动两次块变换
        D1 = D[:, 0:9].reshape(B, 3, 3)
        D2 = D[:, 9:34].reshape(B, 5, 5)
        x1 = x[:, 0:6, :].reshape(B, 3, 2 * C)
        y1 = torch.bmm(D1, x1).reshape(B, 6, C)
        x2 = x[:, 6:11, :].reshape(B, 5, 1 * C)
        y2 = torch.bmm(D2, x2).reshape(B, 5, C)
        y_man = torch.cat([y1, y2], dim=1)
        assert torch.allclose(y, y_man, atol=1e-5)

    @pytest.mark.unit
    def test_single_rep_still_works(self):
        ir = Irreps("2x1 + 1x2")
        C = 8
        rm = RepresentationMatrix(ir)
        act = RepresentationAction((ir, C))
        D = rm.from_eulers(
            torch.tensor([0.5]), torch.tensor([1.0]), torch.tensor([1.5])
        )
        x = torch.randn(4, ir.dim, C)
        assert act(x, D.squeeze(0)).shape == x.shape

