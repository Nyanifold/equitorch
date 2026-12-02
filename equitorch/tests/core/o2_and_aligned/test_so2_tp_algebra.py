"""SO(2) 张量积的独立复数代数、布局、权重和高阶导数契约。

输入、输出、输入梯度及 Hessian 两端按各自频率旋转。基础副本、独立通道、
权重和采样轴不变，样本置换作用于前导批次轴。旋转检查使用不变平方范数损失。
数值依据是独立 torch.complex 乘法与共轭乘法，当前无 QHNetV2 来源实现可对拍。
特征误差保留表示轴 L2，参数误差保留全部权重坐标的 Frobenius 范数。
"""

from itertools import product
import pytest
import torch
from equitorch import ChanneledIrreps
from equitorch import SO2Irrep
from equitorch import SO2RealIrreps
from equitorch import SO2TensorProduct
from equitorch import SO2FullTensorProduct
from equitorch.irreps import SO2TensorProductPlan
from equitorch.irreps import so2_couplings
from equitorch.tests.utils.metrics import _compare
from equitorch.tests.utils.so2_tensor_product_helpers import _complex_reference as _complex_reference
from equitorch.tests.utils.phase3.so2_tensor_product import device as device
from equitorch.tests.utils.phase3.so2_tensor_product import dtype as dtype

@pytest.mark.unit
@pytest.mark.parametrize("m,n", list(product(range(4), repeat=2)))
def test_all_frequency_pairs_have_exact_independent_branches(m, n):
    couplings = so2_couplings(SO2Irrep(m), SO2Irrep(n))
    expected = 1 if m == 0 or n == 0 else (3 if m == n else 2)
    assert len(couplings) == expected
    first, second = SO2RealIrreps([(2, m)]), SO2RealIrreps([(3, n)])
    plan = SO2TensorProductPlan(first, second)
    assert len(plan.copy_paths) == 6 * expected
    assert plan.irreps_out.dim == first.dim * second.dim
    if m == n and m > 0:
        assert {path.branch for path in plan.copy_paths} == {"sum", "dot", "cross"}
        assert plan.irreps_out.get_mul(0) == 12
    assert len(set(plan.weight_paths)) == len(plan.weight_paths)


@pytest.mark.unit
@pytest.mark.parametrize("m,n", [(0, 0), (0, 2), (3, 0), (1, 3), (3, 1), (2, 2)])
def test_complete_product_is_an_orthogonal_real_decomposition(m, n, dtype, device):
    first, second = SO2RealIrreps([(1, m)]), SO2RealIrreps([(1, n)])
    module = SO2FullTensorProduct(first, second).to(device=device, dtype=dtype)
    a = torch.eye(first.dim, dtype=dtype, device=device).repeat_interleave(
        second.dim, 0
    )
    b = torch.eye(second.dim, dtype=dtype, device=device).repeat(first.dim, 1)
    matrix = module(a, b)
    _compare(
        matrix @ matrix.T,
        torch.eye(first.dim * second.dim, dtype=dtype, device=device),
        "SO2 orthogonal decomposition",
        representation_axes=(-2, -1),
    )
    _compare(
        matrix,
        _complex_reference(module, a, b),
        "SO2 branch complex formulas",
        representation_axes=(-1,),
    )


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["uuu", "u1u", "uu1"])
@pytest.mark.parametrize("normalization", ["component", "none"])
@pytest.mark.parametrize("path_normalization", ["element", "none"])
def test_nonuniform_input_output_copies_and_weight_derivatives(
    mode, normalization, path_normalization, dtype, device
):
    torch.manual_seed(461)
    bases = [
        SO2RealIrreps(text)
        for text in (
            "2x0+1x1+2x3",
            "1x0+2x1+1x2",
            "1x0+2x1+1x2+2x3+1x4",
        )
    ]
    channels = (3, 1 if mode == "u1u" else 3, 1 if mode == "uu1" else 3)
    specs = [ChanneledIrreps(base, C) for base, C in zip(bases, channels)]
    module = SO2TensorProduct(
        *specs,
        mode=mode,
        internal_weights=False,
        irrep_normalization=normalization,
        path_normalization=path_normalization,
    ).to(device=device, dtype=dtype)
    a = (
        torch.randn(4, bases[0].dim, channels[0], device=device, dtype=dtype) * 0.2
    ).requires_grad_()
    b = (
        torch.randn(4, bases[1].dim, channels[1], device=device, dtype=dtype) * 0.2
    ).requires_grad_()
    w = (
        torch.randn(4, module.C, len(module.weight_paths), device=device, dtype=dtype)
        * 0.2
    ).requires_grad_()
    actual, expected = module(a, b, w), _complex_reference(module, a, b, w)
    _compare(actual, expected, "SO2 nonuniform weighted TP", representation_axes=(-2,))
    probe = torch.randn_like(actual)

    def loss(value):
        return ((value * probe).sum() * 0.03).sin() + value.square().sum() * 0.01

    variables = (a, b, w)
    gradients = [
        torch.autograd.grad(loss(value), variables, create_graph=True)
        for value in (actual, expected)
    ]
    for i, pair in enumerate(zip(*gradients)):
        _compare(
            *pair,
            "SO2 joint gradients",
            representation_axes=(-2,) if i < 2 else (-2, -1),
        )
    for _ in range(3):
        tangents = tuple(torch.randn_like(value) for value in variables)
        hvps = [
            torch.autograd.grad(
                sum((g * t).sum() for g, t in zip(gradient, tangents)),
                variables,
                retain_graph=True,
            )
            for gradient in gradients
        ]
        for i, pair in enumerate(zip(*hvps)):
            _compare(
                *pair,
                "SO2 joint 3HVP",
                second=True,
                representation_axes=(-2,) if i < 2 else (-2, -1),
            )


@pytest.mark.unit
def test_scalar_branch_and_independent_equal_frequency_weights():
    assert so2_couplings(SO2Irrep(0), SO2Irrep(2)) == ((SO2Irrep(2), "product"),)
    module = SO2TensorProduct(
        "1x1",
        "1x1",
        "1x0",
        internal_weights=False,
        irrep_normalization="none",
        path_normalization="none",
    ).double()
    assert len(module.weight_paths) == 2
    a, b = (
        torch.tensor([[1.0, 2.0]], dtype=torch.float64),
        torch.tensor([[3.0, 4.0]], dtype=torch.float64),
    )
    for branch, expected in (("dot", 11.0), ("cross", -2.0)):
        w = torch.zeros(1, 2, dtype=torch.float64)
        w[0, module.weight_paths.index((0, 0, 0, branch))] = 1
        _compare(
            module(a, b, w),
            a.new_tensor([[expected]]),
            branch,
            representation_axes=(-1,),
        )


@pytest.mark.unit
def test_internal_weights_filtered_output_and_broadcast(dtype, device):
    spec = ChanneledIrreps(SO2RealIrreps("2x0+1x1+1x3"), 3)
    module = SO2TensorProduct(spec, spec, irreps_out_filter=[0, SO2Irrep(1)]).to(
        device=device, dtype=dtype
    )
    assert module.irreps_out.ms == [0, 1]
    a = torch.randn(
        2, 1, spec.irreps.dim, 3, dtype=dtype, device=device
    ).requires_grad_()
    b = torch.randn(
        1, 3, spec.irreps.dim, 3, dtype=dtype, device=device
    ).requires_grad_()
    actual, expected = module(a, b), _complex_reference(module, a, b, module.weights)
    _compare(actual, expected, "SO2 filtered internal TP", representation_axes=(-2,))
    variables = (a, b, module.weights)
    gradients = [
        torch.autograd.grad(value.square().sum(), variables)
        for value in (actual, expected)
    ]
    for i, pair in enumerate(zip(*gradients)):
        _compare(
            *pair,
            "SO2 internal gradients",
            representation_axes=(-2,) if i < 2 else (-2, -1),
        )

