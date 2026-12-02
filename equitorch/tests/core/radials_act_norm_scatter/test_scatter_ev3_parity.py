"""Tests for primitives/scatter.py — C17 ScatterSum, C18 GraphSoftmax."""

import torch
import pytest
from equitorch import ScatterSoftmax

class TestScatterSoftmaxVsEquiformerV3:
    """对拍(铁律 8):EquiformerV3 GraphSoftmax 原始类 + exp_rescale。

    references/equiformer_v3/experimental/models/equiformer_v3/softmax.py:23。
    等价设置:equitorch weights ↔ 参考 exp_rescale(逐边张量,乘在 shifted-exp 上、
    参与分母)。softcap=None、exp_dropout=0(确定性)。
    """

    def _both(self, E, N):
        torch.manual_seed(0)
        from pathlib import Path
        import sys

        ref_root = Path(__file__).resolve().parents[4] / "references" / "equiformer_v3"
        sys.path.insert(0, str(ref_root))
        from experimental.models.equiformer_v3.softmax import (
            GraphSoftmax as E3GraphSoftmax,
        )

        logits = torch.randn(E)
        dst = torch.randint(0, N, (E,))
        w = torch.rand(E)
        return (
            ScatterSoftmax(epsilon=1e-16, epsilon_mode="add", detach_max=True),
            E3GraphSoftmax(),
            logits,
            dst,
            w,
        )

    @pytest.mark.parity
    def test_forward_weighted(self):
        E, N = 1024 * 4, 128
        sm, ref, logits, dst, w = self._both(E, N)
        y = sm(logits, dst, N, weights=w)
        y_ref = ref(logits, index=dst, num_nodes=N, exp_rescale=w)
        assert y.shape == y_ref.shape == (E,)
        assert (y - y_ref).abs().max() < 1e-5

    @pytest.mark.parity
    def test_forward_plain(self):
        """无权重等价:equitorch 默认 = 参考 exp_rescale=None。"""
        E, N = 1024 * 4, 128
        sm, ref, logits, dst, _ = self._both(E, N)
        y = sm(logits, dst, N)
        y_ref = ref(logits, index=dst, num_nodes=N)
        assert (y - y_ref).abs().max() < 1e-5

    @pytest.mark.parity
    def test_backward_weighted(self):
        """反向对拍:梯度 allclose。"""
        E, N = 1024 * 4, 128
        sm, ref, logits, dst, w = self._both(E, N)
        logits.requires_grad_(True)
        y = sm(logits, dst, N, weights=w)
        probe = torch.randn_like(y)
        (y * probe).sum().backward()
        g = logits.grad.clone()
        logits.grad = None
        y_ref = ref(logits, index=dst, num_nodes=N, exp_rescale=w)
        (y_ref * probe).sum().backward()
        g_ref = logits.grad
        assert torch.linalg.vector_norm(g_ref) > 1e-3
        assert (g - g_ref).abs().max() < 1e-4

