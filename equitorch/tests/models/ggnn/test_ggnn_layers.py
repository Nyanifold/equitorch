"""GGNN EquFlash 层对拍（自底向上）。"""

from __future__ import annotations
import pytest

import torch
from e3nn.o3 import Irreps as EIrreps
from e3nn.o3 import Linear as ELinear

from equitorch.convert.modules.linear import LinearConversionPlan
from equitorch.convert.modules.tensor_product import ChannelwiseTPConversionPlan
from equitorch.irreps.o3 import Irrep, Irreps
from equitorch.nn.models.ggnn import (
    BesselBasis,
    EdgeEmbedding,
    EquivariantGate,
    IntegratedConv,
    Linear,
    OneHotNodeEmbedding,
    PolynomialCutoff,
    SphericalEncoding,
    XPLORCutoff,
)


from equitorch.tests.utils.ggnn_layers_helpers import (
    _ref_to_eqt as _ref_to_eqt,
)

@pytest.mark.model
@pytest.mark.parity
def test_bessel_polynomial_xplor_parity():
    import importlib

    from equitorch.tests.utils.ggnn import import_reference_equflash

    import_reference_equflash()
    ref_edge = importlib.import_module("GGNN.model.EquFlash.nn.edge_embedding")
    torch.manual_seed(0)

    for r_cut in (5.0, 6.0):
        r_ = torch.rand(23) * r_cut * 0.9 + 0.1
        r_.requires_grad_(True)
        ref = ref_edge.BesselBasis(r_cut, bessel_basis_num=8)
        eq = BesselBasis(r_cut, bessel_basis_num=8)
        eq.coeffs.data.copy_(ref.coeffs.data)
        assert torch.allclose(ref(r_), eq(r_), atol=1e-6)
        ref = ref_edge.PolynomialCutoff(r_cut, poly_cut_p_value=6)
        eq = PolynomialCutoff(r_cut, poly_cut_p_value=6)
        assert torch.allclose(ref(r_), eq(r_), atol=1e-6)
        ref = ref_edge.XPLORCutoff(r_cut, cutoff_on=4.5)
        eq = XPLORCutoff(r_cut, cutoff_on=4.5)
        assert torch.allclose(ref(r_), eq(r_), atol=1e-6)


@pytest.mark.model
@pytest.mark.parity
def test_spherical_encoding_parity():
    import importlib

    from equitorch.tests.utils.ggnn import import_reference_equflash

    import_reference_equflash()
    RefSphericalEncoding = importlib.import_module(
        "GGNN.model.EquFlash.nn.edge_embedding"
    ).SphericalEncoding

    torch.manual_seed(0)
    r = torch.randn(13, 3)
    for use_parity in (True, False):
        parity = -1 if use_parity else 1
        ref = RefSphericalEncoding(3, parity, normalize=True)
        eq = SphericalEncoding(3, -1 if use_parity else None, normalize=True)
        assert torch.allclose(ref(r), eq(r), atol=1e-6, rtol=1e-6)
        expected = Irreps.spherical(3) if use_parity else Irreps(3)
        assert eq.irreps_out == expected


@pytest.mark.model
@pytest.mark.parity
def test_edge_embedding_parity():
    import importlib

    from equitorch.tests.utils.ggnn import import_reference_equflash

    import_reference_equflash()
    RefEdgeEmbedding = importlib.import_module(
        "GGNN.model.EquFlash.nn.edge_embedding"
    ).EdgeEmbedding

    torch.manual_seed(0)
    rvec = torch.randn(9, 3)
    cfg = dict(
        cutoff=5.0,
        envelop_dct={"cutoff_function_name": "XPLOR", "cutoff_on": 4.5},
        rbf_dct={"radial_basis_name": "bessel", "bessel_basis_num": 8},
        lmax=3,
        use_parity=True,
        normalize_sph=True,
    )
    ref = RefEdgeEmbedding(
        cfg["cutoff"], cfg["envelop_dct"], cfg["rbf_dct"],
        cfg["lmax"], cfg["use_parity"], cfg["normalize_sph"],
    )
    eq = EdgeEmbedding(
        cfg["cutoff"], cfg["envelop_dct"], cfg["rbf_dct"],
        cfg["lmax"], cfg["use_parity"], cfg["normalize_sph"],
    )
    eq.basis_function.coeffs.data.copy_(ref.basis_function.coeffs.data)
    d_ref = {"edge_vec": rvec}
    d_eq = {"edge_vec": rvec.clone()}
    ref(d_ref)
    eq(d_eq)
    assert torch.allclose(d_ref["edge_embedding"], d_eq["edge_embedding"], atol=1e-6)
    assert torch.allclose(d_ref["edge_attr"], d_eq["edge_attr"], atol=1e-5, rtol=1e-5)


@pytest.mark.model
@pytest.mark.parity
def test_onehot_node_embedding_parity():
    import importlib

    from equitorch.tests.utils.ggnn import import_reference_equflash

    import_reference_equflash()
    RefOneHot = importlib.import_module(
        "GGNN.model.EquFlash.nn.node_embedding"
    ).OneHotNodeEmbedding

    torch.manual_seed(0)
    type_map = {1: 0, 6: 1, 7: 2, 8: 3}
    irreps_out = Irreps("8x0e+8x1o+8x2e")
    ref = RefOneHot(4, EIrreps(str(irreps_out)), False, type_map)
    eq = OneHotNodeEmbedding(4, irreps_out, False, type_map)
    # 迁移 e3nn Linear 权重
    w_eqt = LinearConversionPlan(ref.input_linear,eq.input_linear.linear)(ref.input_linear.weight.detach())
    with torch.no_grad():
        eq.input_linear.linear.weights.copy_(w_eqt)
    z = torch.tensor([1, 6, 7, 8, 1])
    d_ref = {"atomic_numbers": z}
    d_eq = {"atom_types": eq.species.encode(z)}
    ref(d_ref)
    eq(d_eq)
    # 参考输出 mul_ir；equitorch 输出 ir_mul。转参考布局后比较。
    ref_eq_layout = _ref_to_eqt(d_ref["x"], list(Irreps(irreps_out)))
    assert torch.allclose(ref_eq_layout, d_eq["x"], atol=1e-6, rtol=1e-6)


@pytest.mark.model
@pytest.mark.parity
def test_linear_wrapper_parity():
    torch.manual_seed(0)
    cases = [
        (EIrreps("8x0e"), EIrreps("8x0e+8x1o+8x2e")),
        (EIrreps("8x0e+8x1o+8x2e"), EIrreps("8x0e")),
        (EIrreps("8x0e"), EIrreps("24x0e+8x1o+8x2e")),
    ]
    for ref_in, ref_out in cases:
        ref = ELinear(ref_in, ref_out, biases=False)
        eq_in = Irreps(str(ref_in))
        eq_out = Irreps(str(ref_out))
        eq = Linear(eq_in, eq_out, biases=False)
        w_eqt = LinearConversionPlan(ref,eq.linear)(ref.weight.detach())
        with torch.no_grad():
            eq.linear.weights.copy_(w_eqt)
        x = torch.randn(4, ref_in.dim)
        y_ref_eq = _ref_to_eqt(ref(x), list(eq_out))
        assert torch.allclose(y_ref_eq, eq(x), atol=1e-6, rtol=1e-6)


@pytest.mark.model
@pytest.mark.parity
def test_equivariant_gate_parity():
    from e3nn.nn import Gate as EGate

    torch.manual_seed(0)
    ir = EIrreps("8x0e+8x1o+8x2e")
    act_scalar = {"e": torch.nn.functional.silu, "o": torch.tanh}
    act_gate = {"e": torch.nn.functional.silu, "o": torch.tanh}
    parity_mapper = {"e": 1, "o": -1}
    act_scalar_p = {parity_mapper[k]: v for k, v in act_scalar.items()}
    act_gate_p = {parity_mapper[k]: v for k, v in act_gate.items()}

    irreps_gated_elem, irreps_scalars_elem = [], []
    for mul, irr in ir:
        if irr.l > 0:
            irreps_gated_elem.append((mul, irr))
        else:
            irreps_scalars_elem.append((mul, irr))
    irreps_scalars = EIrreps(irreps_scalars_elem)
    irreps_gated = EIrreps(irreps_gated_elem)
    gate_parity = 1 if "0e" in irreps_scalars else -1
    irreps_gates = EIrreps([(mul, (0, gate_parity)) for mul, _ in irreps_gated])
    ref = EGate(
        irreps_scalars,
        [act_scalar_p[p] for _, (_, p) in irreps_scalars],
        irreps_gates,
        [act_gate_p[p] for _, (_, p) in irreps_gates],
        irreps_gated,
    )
    eq = EquivariantGate(Irreps("8x0e+8x1o+8x2e"), act_scalar, act_gate)
    gate_in_blocks = [(24, Irrep(0, 1)), (8, Irrep(1, -1)), (8, Irrep(2, 1))]
    out_blocks = [(8, Irrep(0, 1)), (8, Irrep(1, -1)), (8, Irrep(2, 1))]
    x_ref = torch.randn(4, ref.irreps_in.dim)
    x_eq = _ref_to_eqt(x_ref, gate_in_blocks)
    y_ref_eq = _ref_to_eqt(ref(x_ref), out_blocks)
    assert torch.allclose(y_ref_eq, eq(x_eq), atol=1e-6, rtol=1e-6)


@pytest.mark.model
@pytest.mark.parity
def test_integrated_conv_parity():
    import importlib

    from equitorch.tests.utils.ggnn import import_reference_equflash

    import_reference_equflash()
    RefIntegratedConv = importlib.import_module(
        "GGNN.model.EquFlash.nn.convolution"
    ).IntegratedConv

    torch.manual_seed(0)
    ir_x_e = EIrreps("7x0e+7x1o+7x2e")
    ir_f_e = EIrreps("1x0e+1x1o+1x2e")
    # 参考层（e3nn 后端）
    ref = RefIntegratedConv(
        irreps_x=ir_x_e,
        irreps_filter=ir_f_e,
        irreps_out=EIrreps("7x0e+7x1o+7x2e"),
        weight_layer_input_to_hidden=[8, 16, 16],
        weight_layer_act=torch.nn.functional.silu,
        denominator=2.0,
        train_denominator=False,
        conv_type="e3nn",
    )
    eq = IntegratedConv(
        irreps_x=Irreps("7x0e+7x1o+7x2e"),
        irreps_filter=Irreps("1x0e+1x1o+1x2e"),
        irreps_out=Irreps("7x0e+7x1o+7x2e"),
        weight_layer_input_to_hidden=[8, 16, 16],
        weight_layer_act=torch.nn.functional.silu,
        denominator=2.0,
        train_denominator=False,
        conv_type="e3nn",
    )
    # 按实际来源指令迁移径向输出列。
    mapping = ChannelwiseTPConversionPlan(ref.convolution, eq.tp_scatter)
    with torch.no_grad():
        for i in range(3):
            ref_w = ref.weight_nn.get_submodule(f"layer{i}").weight
            eq_w = eq.weight_nn.get_submodule(f"layer{i}").weight
            eq_w.copy_(mapping(ref_w) if i == 2 else ref_w)
        eq.denominator.copy_(ref.denominator)

    N, E = 6, 12
    x = torch.randn(N, ir_x_e.dim)
    x_eq = _ref_to_eqt(x, list(Irreps(str(ir_x_e))))
    edge_attr = torch.randn(E, ir_f_e.dim)
    edge_index = torch.randint(0, N, (2, E))
    edge_embedding = torch.randn(E, 8)
    y_ref = ref(x, edge_index, edge_embedding, edge_attr)
    y_eq = eq(x_eq, edge_index, edge_embedding, edge_attr)
    # 参考 conv 输出 irreps = self_interaction_2 输入；此处用 FTP 过滤后的
    # 简化块序。对于 7x0e+7x1o+7x2e target，输出为
    # 21x0e + 28x1o + 28x2e（见 IntegratedConv 内部）。手工转换比较。
    out_blocks = [(21, Irrep(0, 1)), (28, Irrep(1, -1)), (28, Irrep(2, 1))]
    y_ref_eq = _ref_to_eqt(y_ref, out_blocks)
    assert torch.allclose(y_ref_eq, y_eq, atol=1e-5, rtol=1e-5)


@pytest.mark.model
@pytest.mark.parity
def test_generate_irreps_parity():
    from equitorch.nn.models.ggnn import generate_irreps
    from equitorch.tests.utils.ggnn import import_reference_equflash

    ref_mod = import_reference_equflash()
    for channel, lmax, n, parity in [(8, 3, 3, True), (8, 2, 2, False)]:
        ref = ref_mod.generate_irreps(channel, lmax, n, parity)
        eq = generate_irreps(channel, lmax, n, parity)
        expected = [
            Irreps([(mul, (ir.l, ir.p if parity else None)) for mul, ir in layer])
            for layer in ref
        ]
        assert eq == expected
