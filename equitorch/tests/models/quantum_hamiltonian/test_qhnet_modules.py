"""QHNet 官方模块与原生组合的前向及高阶导数对照。

特征的分量轴按 SO(3) 表示变换，基础副本、独立通道与外部权重坐标不变。
Hamiltonian 输出携带两端轨道表示。权重梯度与 HVP 保留完整参数坐标，
特征及矩阵差异分别使用表示轴 L2 和 Frobenius 范数。
"""
import pytest

import torch
from e3nn import o3
from torch_geometric.data import Data

from equitorch.irreps import Irreps, ChanneledIrreps
from equitorch.irreps.layout import TransposeIrrepsLayout
from equitorch.nn.gating import IrrepsNormGate
from equitorch.nn.readouts.hamiltonian import OrbitalExpansion
from equitorch.convert.models.qhnet import _norm, OrbitalExpansionConversionPlan, from_reference
from equitorch.convert.base.session import ConversionSession
from equitorch.tests.utils.qhnet import reference_module
from equitorch.tests.utils.allegro import default_dtype
from equitorch.tests.utils import symmetry
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.model
@pytest.mark.parity
def test_original_norm_gate_zero_higher_orders(dtype, device):
    """零高阶系数保持来源的一阶导数及非有限二阶边界。"""
    original = reference_module()
    source_ir = o3.Irreps("3x0e+3x1e+3x2e")
    with default_dtype(dtype):
        source = original.NormGate(source_ir).to(device)
        target = IrrepsNormGate(
            ChanneledIrreps(Irreps("1x0+1x1+1x2"), 3)
        ).to(device)
    session = ConversionSession(source, target)
    _norm(session, source, target)
    session.finish(
        source_constant=lambda _: "Fixed source norm and gate definition",
        target_constant=lambda _: "Fixed native norm and gate definition",
    )
    order = TransposeIrrepsLayout(Irreps(str(source_ir))).to(device)
    x = torch.zeros(2, source_ir.dim, dtype=dtype, device=device, requires_grad=True)
    outputs = (order.mul_ir_to_ir_mul(source(order(x))), target(x))
    _compare(*outputs, "zero higher orders forward", representation_axes=(-1,))
    gradients = [
        torch.autograd.grad(y.square().sum(), x, create_graph=True)[0]
        for y in outputs
    ]
    _compare(*gradients, "zero higher orders gradient", representation_axes=(-1,))
    direction = torch.randn_like(x)
    hessians = [
        torch.autograd.grad((g * direction).sum(), x)[0] for g in gradients
    ]
    assert not torch.isfinite(hessians[0]).all()
    assert torch.equal(torch.isfinite(hessians[0]), torch.isfinite(hessians[1]))


@pytest.mark.model
@pytest.mark.parity
def test_original_norm_gate(dtype, device):
    torch.manual_seed(197)
    original = reference_module()
    source_ir = o3.Irreps("3x0e+3x1e+3x2e")
    with default_dtype(dtype):
        source = original.NormGate(source_ir).to(device)
        target = IrrepsNormGate(ChanneledIrreps(Irreps("1x0+1x1+1x2"), 3)).to(device)
    session = ConversionSession(source, target)
    _norm(session, source, target)
    report = session.finish(
        source_constant=lambda _: "Actual e3nn fixed norm/gate coefficients",
        target_constant=lambda _: "Native fixed norm/gate plan",
    )
    assert report.complete
    order = TransposeIrrepsLayout(Irreps(str(source_ir))).to(device)
    x = (
        torch.randn(4, source_ir.dim, dtype=dtype, device=device) * 0.2
    ).requires_grad_()
    a = order.mul_ir_to_ir_mul(source(order(x)))
    b = target(x)
    _compare(a, b, "QHNet norm gate", representation_axes=(-1,))
    gradients = [
        torch.autograd.grad(y.square().sum(), x, create_graph=True)[0] for y in (a, b)
    ]
    _compare(*gradients, "QHNet norm gate gradient", representation_axes=(-1,))
    for _ in range(3):
        direction = torch.randn_like(x)
        h = [
            torch.autograd.grad((g * direction).sum(), x, retain_graph=True)[0]
            for g in gradients
        ]
        _compare(*h, "QHNet norm gate HVP", second=True, representation_axes=(-1,))


@pytest.mark.model
@pytest.mark.parity
def test_original_orbital_expansion(dtype, device):
    torch.manual_seed(712)
    original = reference_module()
    source_ir = o3.Irreps("2x0e+2x1e+2x2e+2x3e+2x4e")
    orbitals = o3.Irreps("3x0e+2x1e+1x2e")
    with default_dtype(dtype):
        source = original.Expansion(source_ir, orbitals, orbitals).to(device)
        target = OrbitalExpansion(
            ChanneledIrreps(Irreps("1x0+1x1+1x2+1x3+1x4"), 2),
            Irreps("3x0+2x1+1x2"),
            Irreps("3x0+2x1+1x2"),
        ).to(device)
        plan = OrbitalExpansionConversionPlan(source, target)
        order = TransposeIrrepsLayout(Irreps(str(source_ir))).to(device)
        x = (
            torch.randn(3, source_ir.dim, dtype=dtype, device=device) * 0.2
        ).requires_grad_()
        w = (
            torch.randn(3, source.num_path_weight, dtype=dtype, device=device) * 0.2
        ).requires_grad_()
        b = (
            torch.randn(3, source.num_bias, dtype=dtype, device=device) * 0.2
        ).requires_grad_()
        expected = source(order(x), w, b)
        actual = target(x, plan.weight(w), plan.bias(b))
        _compare(
            expected, actual, "QHNet orbital expansion", representation_axes=(-2, -1)
        )
        variables = (x, w, b)
        gradients = [
            torch.autograd.grad(value.square().sum(), variables, create_graph=True)
            for value in (expected, actual)
        ]
        for pair in zip(*gradients):
            _compare(*pair, "QHNet expansion gradient", representation_axes=(-1,))
        for _ in range(3):
            directions = [torch.randn_like(v) for v in variables]
            hvps = [
                torch.autograd.grad(
                    sum((g * d).sum() for g, d in zip(gradient, directions)),
                    variables,
                    retain_graph=True,
                )
                for gradient in gradients
            ]
            for pair in zip(*hvps):
                _compare(
                    *pair, "QHNet expansion HVP", second=True, representation_axes=(-1,)
                )


@pytest.mark.model
@pytest.mark.parity
def test_original_node_and_pair_blocks(dtype, device):
    torch.manual_seed(122)
    original = reference_module()
    with default_dtype(dtype):
        source = original.QHNet(
            hidden_size=2, bottle_hidden_size=2, num_gnn_layers=4, radius_embed_dim=3
        ).to(device)
        target, report = from_reference(source)
        assert report.complete
        index = torch.tensor([[0, 1, 2, 1], [1, 2, 0, 0]], device=device)
        radial = torch.randn(4, 3, device=device, dtype=dtype) * 0.1
        harmonics = torch.randn(4, 25, device=device, dtype=dtype) * 0.1
        data = Data(
            edge_index=index,
            edge_attr=radial,
            edge_sh=harmonics,
            full_edge_index=index,
            full_edge_attr=radial,
        )
        for i in range(4):
            reference = source.e3_gnn_layer[i]
            input_order = TransposeIrrepsLayout(
                Irreps(str(reference.irrep_in_node))
            ).to(device)
            output_order = TransposeIrrepsLayout(Irreps(str(reference.irrep_out))).to(
                device
            )
            x = (
                torch.randn(3, reference.irrep_in_node.dim, device=device, dtype=dtype)
                * 0.2
            ).requires_grad_()
            a = output_order.mul_ir_to_ir_mul(reference(data, input_order(x)))
            b = target.e3_gnn_layer[i](x, index.flip(0), radial, harmonics)
            _compare(a, b, f"QHNet conv {i}", representation_axes=(-1,))
            gradients = [
                torch.autograd.grad(value.square().sum(), x, create_graph=True)[0]
                for value in (a, b)
            ]
            _compare(*gradients, "QHNet conv gradient", representation_axes=(-1,))
            tangent = torch.randn_like(x)
            h = [torch.autograd.grad((g * tangent).sum(), x)[0] for g in gradients]
            _compare(*h, "QHNet conv HVP", second=True, representation_axes=(-1,))
        order = TransposeIrrepsLayout(Irreps(str(source.hidden_irrep_base))).to(device)
        for reference, native, pair in [
            (source.e3_gnn_node_layer[0], target.e3_gnn_node_layer[0], False),
            (source.e3_gnn_node_pair_layer[0], target.e3_gnn_node_pair_layer[0], True),
        ]:
            x = (torch.randn(3, 50, device=device, dtype=dtype) * 0.1).requires_grad_()
            if pair:
                a = reference(data, order(x))
                b = native(x, index.flip(0), radial)
            else:
                a = reference(data, order(x), None)
                b = native(x)
            a = order.mul_ir_to_ir_mul(a)
            _compare(a, b, "QHNet pair/self", representation_axes=(-1,))
            gradients = [
                torch.autograd.grad(value.square().sum(), x, create_graph=True)[0]
                for value in (a, b)
            ]
            _compare(*gradients, "QHNet pair/self gradient", representation_axes=(-1,))
            tangent = torch.randn_like(x)
            h = [torch.autograd.grad((g * tangent).sum(), x)[0] for g in gradients]
            _compare(*h, "QHNet pair/self HVP", second=True, representation_axes=(-1,))
