"""Tests for primitives/scatter.py — C17 ScatterSum, C18 GraphSoftmax."""

import torch
import pytest
from equitorch import ScatterSoftmax

class TestScatterSoftmax:


    @pytest.mark.higher_ad
    def test_gradient(self):
        sm = ScatterSoftmax()
        ei = torch.tensor([[0, 1, 1], [0, 1, 1]])
        x = torch.tensor([[0.0], [1.0], [2.0]], requires_grad=True)
        y = sm(x, ei, 2)
        probe = torch.tensor([[0.7], [-0.4], [1.3]])
        (y * probe).sum().backward()
        # sum(softmax) is constant and gives a vacuous zero-gradient test.
        weighted_mean = torch.zeros(2, 1).index_add_(0, ei[1], y.detach() * probe)
        expected = y.detach() * (probe - weighted_mean[ei[1]])
        assert torch.linalg.vector_norm(expected) > 1e-3
        torch.testing.assert_close(x.grad, expected)





