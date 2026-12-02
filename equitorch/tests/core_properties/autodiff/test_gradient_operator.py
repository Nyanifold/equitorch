"""Tests for GradientOutput（纯算子：对 dict 中某标量键求梯度）。"""
import pytest

import torch
from equitorch import GradientOutput


class TestGradientOutput:
    @pytest.mark.higher_ad
    def test_basic(self):
        go = GradientOutput(keys=["x"])
        data = {"x": torch.randn(3, 4).requires_grad_(True)}
        data["total_energy"] = data["x"].sum(dim=-1)  # 调用方前向
        out = go(data)
        assert "grad_x" in out
        assert out["grad_x"].shape == (3, 4)
        # -∂(Σx_i)/∂x_j = -1
        assert torch.allclose(out["grad_x"], -torch.ones(3, 4))

    @pytest.mark.higher_ad
    def test_prefix_suffix(self):
        go = GradientOutput(keys=["x"], prefix="d_", suffix="_force")
        data = {"x": torch.randn(3, 4).requires_grad_(True)}
        data["total_energy"] = data["x"].sum(dim=-1)
        out = go(data)
        assert "d_x_force" in out

    @pytest.mark.higher_ad
    def test_custom_scalar_key(self):
        go = GradientOutput(scalar_key="my_scalar", keys=["x"])
        data = {"x": torch.randn(3, 4).requires_grad_(True)}
        data["my_scalar"] = data["x"].sum(dim=-1) * 2
        out = go(data)
        assert torch.allclose(out["grad_x"], -2 * torch.ones(3, 4))

    @pytest.mark.higher_ad
    def test_eval_mode(self):
        go = GradientOutput(keys=["x"])
        go.eval()
        data = {"x": torch.randn(3, 4).requires_grad_(True)}
        data["total_energy"] = data["x"].sum(dim=-1)
        out = go(data)
        assert "grad_x" in out  # eval 下 create_graph=False 但梯度可算

    @pytest.mark.higher_ad
    def test_no_scalar_model_needed(self):
        """纯算子：不包装模型（2026-08-11）；scalar 由调用方写入 dict。"""
        go = GradientOutput(keys=["pos"])
        data = {"pos": torch.randn(3, 3).requires_grad_(True)}
        data["total_energy"] = data["pos"].sum()
        out = go(data)
        assert "grad_pos" in out
        assert torch.allclose(out["grad_pos"], -torch.ones(3, 3))

    @pytest.mark.higher_ad
    def test_missing_key_ok(self):
        go = GradientOutput(keys=["pos"])
        data = {"x": torch.randn(3, 4).requires_grad_(True)}
        data["total_energy"] = data["x"].sum(dim=-1)
        out = go(data)
        assert "grad_pos" not in out
