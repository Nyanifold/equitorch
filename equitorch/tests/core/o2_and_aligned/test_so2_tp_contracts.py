"""SO(2) 张量积的独立复数代数、布局、权重和高阶导数契约。

输入、输出、输入梯度及 Hessian 两端按各自频率旋转。基础副本、独立通道、
权重和采样轴不变，样本置换作用于前导批次轴。旋转检查使用不变平方范数损失。
数值依据是独立 torch.complex 乘法与共轭乘法，当前无 QHNetV2 来源实现可对拍。
特征误差保留表示轴 L2，参数误差保留全部权重坐标的 Frobenius 范数。
"""

import copy
import pytest
import torch
from equitorch import ChanneledIrreps
from equitorch import SO2RealIrreps
from equitorch import SO2TensorProduct
from equitorch import SO2FullTensorProduct
from equitorch.tests.utils.metrics import _compare
from equitorch.tests.utils.so2_tensor_product_helpers import _complex_reference as _complex_reference
from equitorch.tests.utils.phase3.so2_tensor_product import device as device
from equitorch.tests.utils.phase3.so2_tensor_product import dtype as dtype

@pytest.mark.contract
@pytest.mark.parametrize("mode", ["uuu", "u1u", "uu1"])
@pytest.mark.parametrize("explicit_single_channel", [False, True])
def test_sparse_paths_empty_domains_and_current_state(
    mode, explicit_single_channel, dtype, device
):
    bases = [
        SO2RealIrreps("2x0+1x2"),
        SO2RealIrreps("1x0+2x2"),
        SO2RealIrreps("3x0+1x2+1x4"),
    ]
    channels = (2, 1 if mode == "u1u" else 2, 1 if mode == "uu1" else 2)
    specs = [
        ChanneledIrreps(base, C) if C > 1 or explicit_single_channel else base
        for base, C in zip(bases, channels)
    ]
    selected = [(2, 1, 1, "dot"), (2, 2, 2, "cross"), (0, 1, 3, "product")]
    module = SO2TensorProduct(*specs, mode=mode, copy_paths=selected).to(
        device=device, dtype=dtype
    )
    assert module.weight_paths == tuple(sorted(selected))
    assert module.weight_numel == 6
    assert set(module.state_dict()) == {"weights"}
    a = torch.randn(4, bases[0].dim, channels[0], device=device, dtype=dtype)
    b = torch.randn(4, bases[1].dim, channels[1], device=device, dtype=dtype)
    if not module.input_layouts[1].channeled:
        b = b.squeeze(-1)
    observed = module(a, b)
    _compare(
        observed,
        _complex_reference(module, a, b, module.weights),
        "SO2 sparse weights",
        representation_axes=(-2,) if module.output_layout.channeled else (-1,),
    )
    moved = copy.deepcopy(module).float().to(dtype=dtype)
    moved.load_state_dict(module.state_dict())
    _compare(
        observed,
        moved(a, b),
        "SO2 copied execution",
        representation_axes=(-2,) if module.output_layout.channeled else (-1,),
    )
    empty_a, empty_b = a[:0].requires_grad_(), b[:0].requires_grad_()
    weight = module.weights.detach().requires_grad_()
    value = module(empty_a, empty_b, weight)
    assert value.shape == observed[:0].shape
    gradient = torch.autograd.grad(
        value.square().sum(), (empty_a, empty_b, weight), create_graph=True
    )
    hessian = torch.autograd.grad(
        sum(g.sum() for g in gradient), (empty_a, empty_b, weight)
    )
    assert all(torch.isfinite(g).all() for g in (*gradient, *hessian))


@pytest.mark.contract
@pytest.mark.parametrize(
    "options",
    [
        {"copy_paths": [(0, 0, 0, "dot"), (0, 0, 0, "dot")]},
        {"copy_paths": [(0, 0, 0, "difference")]},
        {"copy_paths": [(1, 0, 0, "dot")]},
        {"copy_paths": [(True, 0, 0, "dot")]},
        {"paths": [(0, 0, 0, "sum")]},
        {"paths": []},
        {"irrep_normalization": "invalid"},
        {"path_normalization": "invalid"},
    ],
)
def test_invalid_paths_reject_before_execution(options):
    with pytest.raises(ValueError):
        SO2TensorProduct("1x1", "1x1", "1x0", **options)


@pytest.mark.contract
@pytest.mark.parametrize("value", [True, -1, "1", object()])
def test_invalid_output_filter(value):
    with pytest.raises(ValueError):
        SO2FullTensorProduct("1x0+1x1", "1x1", irreps_out_filter=[value])


@pytest.mark.contract
def test_invalid_channel_declarations_and_weight_shapes():
    base = SO2RealIrreps("2x0+1x1")
    with pytest.raises(ValueError):
        SO2TensorProduct(ChanneledIrreps(base, 2), ChanneledIrreps(base, 3))
    with pytest.raises(ValueError):
        SO2TensorProduct(
            ChanneledIrreps(base, 2), base, ChanneledIrreps(base, 3), mode="u1u"
        )
    with pytest.raises(ValueError):
        SO2TensorProduct(base, base, copy_paths=[(0, 0, 0, "product")])
    with pytest.raises(ValueError):
        SO2TensorProduct(base, base, base, irreps_out_filter=[0])
    module = SO2TensorProduct(base, base, internal_weights=False)
    x = torch.randn(2, base.dim)
    with pytest.raises(ValueError):
        module(x, x)
    with pytest.raises(ValueError):
        module(x, x, torch.ones(module.weight_numel))


@pytest.mark.contract
def test_single_channel_operand_keeps_its_storage(dtype, device):
    first = ChanneledIrreps(SO2RealIrreps("2x0+1x1"), 3)
    second = SO2RealIrreps("1x0+1x1")
    module = SO2TensorProduct(first, second, mode="u1u").to(device=device, dtype=dtype)
    a = torch.randn(5, first.irreps.dim, 3, device=device, dtype=dtype)
    b = torch.randn(5, second.dim, device=device, dtype=dtype)
    observed = []

    def inspect(child, args):
        value = args[0][2]
        assert args[0][0].shape == (1, module.weight_numel)
        observed.append((value.shape, value.untyped_storage().data_ptr()))

    handle = module.backend.register_forward_pre_hook(inspect)
    try:
        module(a, b)
    finally:
        handle.remove()
    assert observed == [(b.shape, b.untyped_storage().data_ptr())]

