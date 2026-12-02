"""指数 Bernstein 基的原始实现、截断边界及可学习 alpha 对照。

距离、基函数、alpha 与所有导数均为旋转不变标量。比较保留完整基函数向量，
原始系数缓冲区及参数直接来自官方模块，输入域为正距离。
"""

import pytest
import torch

from equitorch import ExponentialBernsteinRadialBasis
from equitorch.tests.utils.qhnet import reference_module
from equitorch.tests.utils import symmetry
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.model
@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("basis", [3, 8])
def test_original_bernstein_basis_and_joint_hessians(fixed, basis, dtype, device):
    original = reference_module().ExponentialBernsteinRadialBasisFunctions
    source = original(basis, 3.0, fix_alpha=fixed).to(device=device, dtype=dtype)
    target = ExponentialBernsteinRadialBasis(basis, 3.0, fixed_alpha=fixed).to(
        device=device, dtype=dtype
    )
    target.load_state_dict(source.state_dict())
    r = torch.tensor(
        [0.1, 0.3, 1.0, 2.4, 3.0, 3.2], device=device, dtype=dtype, requires_grad=True
    )
    a, b = source(r[:, None]), target(r)
    _compare(a, b, "QHNet Bernstein basis", representation_axes=(-1,))
    variables = [(r, source._alpha), (r, target._alpha)]
    gradients = [
        torch.autograd.grad(
            value.square().sum(), v, create_graph=True, allow_unused=True
        )
        for value, v in zip((a, b), variables)
    ]
    for first, second in zip(*gradients):
        if first is None or second is None:
            assert first is None and second is None
        else:
            _compare(
                first,
                second,
                "QHNet Bernstein gradient",
                representation_axes=tuple(range(first.ndim)),
            )
    for _ in range(3):
        directions = (torch.randn_like(r), torch.randn_like(source._alpha))
        hvps = [
            torch.autograd.grad(
                sum(
                    (g * d).sum() for g, d in zip(gradient, directions) if g is not None
                ),
                v,
                retain_graph=True,
                allow_unused=True,
            )
            for gradient, v in zip(gradients, variables)
        ]
        for first, second in zip(*hvps):
            if first is None or second is None:
                assert first is None and second is None
            else:
                _compare(
                    first,
                    second,
                    "QHNet Bernstein 3HVP",
                    second=True,
                    representation_axes=tuple(range(first.ndim)),
                )
