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
from equitorch.core import configure_execution
from equitorch.tests.utils.harness import _joint
from equitorch.tests.utils.metrics import _compare
from equitorch.tests.utils.so2_tensor_product_helpers import _complex_reference as _complex_reference
from equitorch.tests.utils.phase3.so2_tensor_product import device as device
from equitorch.tests.utils.phase3.so2_tensor_product import dtype as dtype

@pytest.mark.backend
@pytest.mark.parametrize("mode", ["uuu", "u1u", "uu1"])
def test_broadcast_focus_and_compiled_joint_derivatives(mode, dtype, device):
    base = SO2RealIrreps("1x0+1x1")
    specs = [
        ChanneledIrreps(base, C)
        for C in (2, 1 if mode == "u1u" else 2, 1 if mode == "uu1" else 2)
    ]
    module = SO2TensorProduct(*specs, mode=mode, internal_weights=False).to(
        device=device, dtype=dtype
    )
    configure_execution(module, policy="autograd")
    a = torch.randn(2, 1, base.dim, 2, device=device, dtype=dtype) * 0.1
    b = (
        torch.randn(1, 3, base.dim, specs[1].num_channels, device=device, dtype=dtype)
        * 0.1
    )
    w = torch.randn(2, 1, 2, len(module.weight_paths), device=device, dtype=dtype) * 0.1
    _joint(
        module,
        lambda x, y, weights: _complex_reference(module, x, y, weights),
        (a, b, w),
        (-2,),
        ((-2,), (-2,), (-2, -1)),
        "SO2 compiled TP",
    )


@pytest.mark.backend
def test_full_product_compiled_joint_derivatives(dtype, device):
    spec = ChanneledIrreps(SO2RealIrreps("1x0+1x1"), 2)
    module = SO2FullTensorProduct(spec, spec).to(device=device, dtype=dtype)
    configure_execution(module, policy="autograd")
    a, b = [
        torch.randn(3, spec.irreps.dim, 2, dtype=dtype, device=device) * 0.1
        for _ in range(2)
    ]
    _joint(
        module,
        lambda x, y: _complex_reference(module, x, y),
        (a, b),
        (-2,),
        ((-2,), (-2,)),
        "SO2 compiled full product",
    )


@pytest.mark.backend
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("mode", ["uuu", "u1u", "uu1"])
@pytest.mark.parametrize("weighted", [False, True])
def test_auto_cuda_fullgraph_forward_and_backward(mode, weighted, dtype):
    spec = SO2RealIrreps("1x0+1x1")
    declarations = [ChanneledIrreps(spec, C) for C in (2, 1 if mode == "u1u" else 2)]
    if weighted:
        module = SO2TensorProduct(*declarations, mode=mode, internal_weights=False)
    else:
        module = SO2FullTensorProduct(*declarations, mode=mode)
    module = module.to(device="cuda", dtype=dtype)
    inputs = [
        (
            torch.randn(
                3, spec.dim, declaration.num_channels, dtype=dtype, device="cuda"
            )
            * 0.1
        ).requires_grad_()
        for declaration in declarations
    ]
    if weighted:
        inputs.append(
            (
                torch.randn(2, len(module.weight_paths), device="cuda", dtype=dtype)
                * 0.1
            ).requires_grad_()
        )
    expected = _complex_reference(module, *inputs)
    compiled = torch.compile(module, fullgraph=True, dynamic=False)
    compiled(*inputs)
    actual = compiled(*inputs)
    _compare(
        actual, expected, "SO2 fused CUDA compiled forward", representation_axes=(-2,)
    )
    gradients = [
        torch.autograd.grad(value.square().sum(), inputs)
        for value in (actual, expected)
    ]
    for index, pair in enumerate(zip(*gradients)):
        _compare(
            *pair,
            "SO2 fused CUDA compiled backward",
            representation_axes=(-2,) if index < 2 else (-2, -1),
        )

