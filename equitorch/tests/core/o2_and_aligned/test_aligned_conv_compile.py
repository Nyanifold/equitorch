"""边方向和特征随 SO(3) 旋转，路径权重为不变量。"""

import pytest
import torch
from equitorch import AlignedSO3Convolution
from equitorch.tests.utils.phase3.aligned_convolution import _compare

@pytest.mark.backend
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_aligned_u1u_compiles_forward_and_backward():
    irreps = "1x0+1x1+1x2"
    module = AlignedSO3Convolution(irreps, irreps, irreps).cuda()
    x = torch.randn(4, 9, 1, device="cuda", requires_grad=True)
    r = torch.randn(4, 3, device="cuda", requires_grad=True)
    w = torch.randn(4, 1, len(module.plan.copy_paths), device="cuda", requires_grad=True)

    def call(features, edges, weights):
        return module(features, edges, module.to_so2_weights(weights))

    expected = call(x, r, w)
    actual = torch.compile(call, fullgraph=True)(x, r, w)
    _compare(expected, actual, (-2,), "compiled output")
    gradients = [torch.autograd.grad(value.square().sum(), (x, r, w))
                 for value in (actual, expected)]
    for first, second, axes, name in zip(
        *gradients, ((-2,), (-1,), ()), ("feature gradient", "edge gradient", "weight gradient")
    ):
        _compare(second, first, axes, f"compiled {name}", gradient=True)

