"""SO(2) 张量积的独立复数代数、布局、权重和高阶导数契约。

输入、输出、输入梯度及 Hessian 两端按各自频率旋转。基础副本、独立通道、
权重和采样轴不变，样本置换作用于前导批次轴。旋转检查使用不变平方范数损失。
数值依据是独立 torch.complex 乘法与共轭乘法，当前无 QHNetV2 来源实现可对拍。
特征误差保留表示轴 L2，参数误差保留全部权重坐标的 Frobenius 范数。
"""

import pytest
import torch
from equitorch import ChanneledIrreps
from equitorch import SO2RealIrreps
from equitorch import SO2TensorProduct
from equitorch import SO2FullTensorProduct
from equitorch.core import Gate
from equitorch.core import SO2RealGate
from equitorch.tests.utils.metrics import _compare
from equitorch.tests.utils import symmetry
from equitorch.tests.utils.so2_tensor_product_helpers import _complex_reference as _complex_reference
from equitorch.tests.utils.phase3.so2_tensor_product import device as device
from equitorch.tests.utils.phase3.so2_tensor_product import dtype as dtype

@pytest.mark.equivariance
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("mode", ["uuu", "u1u", "uu1"])
def test_rotations_gradients_and_sample_permutations(weighted, mode, dtype, device):
    torch.manual_seed(123)
    first, second = SO2RealIrreps("2x0+1x1+1x3"), SO2RealIrreps("1x0+2x1+1x2")
    cls = SO2TensorProduct if weighted else SO2FullTensorProduct
    module = cls(
        ChanneledIrreps(first, 3),
        ChanneledIrreps(second, 1 if mode == "u1u" else 3),
        mode=mode,
    ).to(device=device, dtype=dtype)
    a = torch.randn(4, first.dim, 3, device=device, dtype=dtype) * 0.2
    b = (
        torch.randn(
            4, second.dim, module.input_layouts[1].channels, device=device, dtype=dtype
        )
        * 0.2
    )
    expected = module(a, b)
    _compare(
        expected,
        _complex_reference(module, a, b, module.weights),
        "SO2 complete weighted/unweighted formulas",
        representation_axes=(-2,),
    )
    for angle in (0.37, -1.21):
        ra, rb = (
            symmetry.rotate_so2(a, first, angle),
            symmetry.rotate_so2(b, second, angle),
        )
        actual = module(ra, rb)
        _compare(
            actual,
            symmetry.rotate_so2(expected, module.irreps_out, angle),
            "SO2 TP rotations",
            representation_axes=(-2,),
        )
        gradients = []
        curvatures = []
        va, vb = torch.randn_like(a), torch.randn_like(b)
        directions = (
            (va, vb),
            (
                symmetry.rotate_so2(va, first, angle),
                symmetry.rotate_so2(vb, second, angle),
            ),
        )
        for (x, y), tangent in zip(((a, b), (ra, rb)), directions):
            x, y = x.detach().requires_grad_(), y.detach().requires_grad_()
            gradient = torch.autograd.grad(
                module(x, y).square().sum(), (x, y), create_graph=True
            )
            gradients.append(gradient)
            curvatures.append(
                torch.autograd.grad(
                    sum((g * t).sum() for g, t in zip(gradient, tangent)), (x, y)
                )
            )
        for original, rotated, base in zip(*gradients, (first, second)):
            _compare(
                rotated,
                symmetry.rotate_so2(original, base, angle),
                "SO2 TP gradient action",
                second=True,
                representation_axes=(-2,),
            )
        for original, rotated, base in zip(*curvatures, (first, second)):
            _compare(
                rotated,
                symmetry.rotate_so2(original, base, angle),
                "SO2 TP Hessian action",
                second=True,
                representation_axes=(-2,),
            )
    order = torch.tensor([2, 0, 3, 1], device=device)
    _compare(
        module(a[order], b[order]),
        expected[order],
        "SO2 TP permutations",
        representation_axes=(-2,),
    )
    assert not any(isinstance(child, (Gate, SO2RealGate)) for child in module.modules())

