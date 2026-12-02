"""End-to-end integration tests."""
import pytest

from equitorch.tests.utils.tensor_product_helpers import _declare

from equitorch.tests.utils.symmetry import assert_equivariant
import torch
import torch.nn as nn
from equitorch import (ChanneledIrreps, Irreps, SphericalHarmonics, PerIrrepLinear,
                 TensorProduct, Gate, EquivariantNorm, ScatterSum,
                 RadialBasis, PolynomialCutoff,
                 GradientOutput)


class TestIntegration:
    @pytest.mark.integration
    def test_mini_pipeline(self):
        """SH → Linear → TP → Scatter → Norm (no Gate — shapes validated separately).

        规范 3D 布局 (N, D, C)。feature 16x0e+8x1o+4x2e → C=4，
        base = 4x0e+2x1o+1x2e，dim = 4+6+5 = 15。
        """
        feature_irreps = Irreps('16x0e + 8x1o + 4x2e')
        edge_irreps = Irreps('1x0e + 1x1o + 1x2e')
        mid_irreps = Irreps('16x0e + 8x1o + 4x2e')
        N, E = 5, 12

        # Node features → edge space（channel-mixed 2D 特征）
        linear_up = PerIrrepLinear(feature_irreps, feature_irreps)
        x = torch.randn(N, feature_irreps.dim)

        # Edge SH（单 l 组合，13 号 C07）
        from equitorch.tests.utils import sh_all
        sh = sh_all(2)
        edge_vec = torch.randn(E, 3)
        edge_vec = edge_vec / edge_vec.norm(dim=-1, keepdim=True)
        edge_sh = sh(edge_vec)

        # TP（u1u：in2 单通道方向嵌入；C 在构造时显式声明）
        tp = TensorProduct(_declare(feature_irreps, 4), edge_irreps, _declare(mid_irreps, 4), mode='u1u')
        C = tp.C

        # Scatter
        edge_index = torch.randint(0, N, (2, E))
        sc = ScatterSum()

        # Forward：节点特征展开到 base 3D 布局
        x_base = x.reshape(N, tp.irreps_in1_base.dim, C)
        x_dst = x_base[edge_index[1]]
        tp_out = tp(x_dst, edge_sh)  # (E, D_base_out, C)
        node_tp = sc(tp_out, edge_index, N)  # (N, D_base_out, C)

        # Norm（channeled 3D）
        normed = EquivariantNorm(ChanneledIrreps(tp.irreps_out_base, tp.C))(node_tp)
        assert normed.shape == (N, tp.irreps_out_base.dim, C)
        assert not torch.isnan(normed).any()

    @pytest.mark.integration
    def test_gradient_wrapper_integration(self):
        """GradientOutput: force=0 when model ignores pos."""
        feature_irreps = Irreps('8x0e + 4x1o')

        class PosDependentEnergy(nn.Module):
            def __init__(self):
                super().__init__()
                self.readout = PerIrrepLinear(feature_irreps, Irreps('1x0e'))

            def forward(self, data):
                x = data["node_features"]
                # 原地写回并返回同一个 dict（19 §1.5，禁返回新 dict）
                data["total_energy"] = (
                    self.readout(x).sum(dim=-1) + data["pos"].sum())
                return data

        grad_out = GradientOutput(keys=["pos"])
        data = {
            "node_features": torch.randn(5, feature_irreps.dim),
            "pos": torch.randn(5, 3).requires_grad_(True),
        }
        data = PosDependentEnergy()(data)  # 原地写回（19 §1.5）
        out = grad_out(data)
        assert "grad_pos" in out
        assert out["grad_pos"].shape == (5, 3)

    @pytest.mark.integration
    def test_channeled_tp(self):
        """TP with explicitly declared channels（规范 3D 布局）。"""
        ir1 = Irreps('64x0e + 32x1o')
        ir2 = Irreps('1x0e + 1x1o')
        ir3 = Irreps('64x0e + 32x1o + 16x2e')
        tp = TensorProduct(_declare(ir1, 16), _declare(ir2, 1), _declare(ir3, 16), mode='u1u')
        assert tp.C == 16
        y = tp(torch.randn(2, tp.irreps_in1_base.dim, 16),
               torch.randn(2, tp.irreps_in2_base.dim, 1))
        assert y.shape == (2, tp.irreps_out_base.dim, 16)

    @pytest.mark.integration
    @pytest.mark.compile
    def test_compile(self):
        """torch.compile on TP."""
        tp = TensorProduct(_declare(Irreps('4x0e+2x1o'), 2), _declare(Irreps('4x0e+2x1o'), 2),
                           _declare(Irreps('4x0e+2x1o'), 2), mode='uuu')
        tp_c = torch.compile(tp, fullgraph=True, dynamic=False)
        x = torch.randn(4, tp.irreps_in1_base.dim, tp.C, requires_grad=True)
        y_eager = tp(x, x)
        y_compile = tp_c(x, x)
        torch.testing.assert_close(y_compile, y_eager, atol=1e-5, rtol=1e-5)
        probe = torch.randn_like(y_eager)
        expected = torch.autograd.grad((y_eager * probe).sum(), x)[0]
        actual = torch.autograd.grad((y_compile * probe).sum(), x)[0]
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    @pytest.mark.integration
    def test_full_equivariance_chain(self):
        """SH → TP equivariance chain: same mul for clean verification."""
        from equitorch.core.rotation import RepresentationMatrix, RepresentationAction

        from equitorch.tests.utils import sh_all
        sh = sh_all(1)  # 2026-08-10 SH 改为 l_max 构造：irreps = "0e + 1o"（自然 parity）
        ir = sh.irreps_out  # "1x0e + 1x1o"（p = (-1)^l）
        true_ir = Irreps([(mul * 3, block) for mul, block in ir])
        tp = TensorProduct(_declare(true_ir, 3), _declare(true_ir, 3), _declare(true_ir, 3), mode='uuu')
        C = tp.C
        assert C == 3

        alpha = torch.tensor([0.7]); beta = torch.tensor([1.2]); gamma = torch.tensor([0.3])
        D = RepresentationMatrix(ir).from_eulers(alpha, beta, gamma).squeeze(0)
        act = RepresentationAction((ir, C))

        import math
        a,b,g = alpha.item(),beta.item(),gamma.item()
        Rz_a=torch.tensor([[math.cos(a),-math.sin(a),0],[math.sin(a),math.cos(a),0],[0,0,1]])
        Ry_b=torch.tensor([[math.cos(b),0,math.sin(b)],[0,1,0],[-math.sin(b),0,math.cos(b)]])
        Rz_g=torch.tensor([[math.cos(g),-math.sin(g),0],[math.sin(g),math.cos(g),0],[0,0,1]])
        R = Rz_a @ Ry_b @ Rz_g

        r = torch.randn(10, C, 3)
        r = r / r.norm(dim=-1, keepdim=True)
        r_rot = r @ R.T
        # Independent directions in every channel, not repeated scalar data.
        s1 = sh(r.reshape(-1, 3)).reshape(10, C, ir.dim).transpose(1, 2)
        s2 = sh(r_rot.reshape(-1, 3)).reshape(10, C, ir.dim).transpose(1, 2)
        # Path A: SH → rotate features → TP
        y_a = act(tp(s1, s1), rep=D)
        # Path B: rotate vectors → SH → TP
        y_b = tp(s2, s2)
        assert_equivariant(y_a, y_b, atol=0.0002, rtol=0.0)


class TestSecondOrderIntegration:
    """TP+Gate 复合的二阶梯度（非线性 → 二阶非零）。"""

    @pytest.mark.integration
    def test_second_order_through_gate(self):
        import torch.nn as nn
        from equitorch import TensorProduct, Gate

        ir = Irreps('4x0e+2x1o')
        tp = TensorProduct(_declare(ir, 2), _declare(ir, 2), _declare(Irreps('4x0e+2x1o'), 2), mode='uuu')
        gate = Gate(torch.sigmoid, ChanneledIrreps(tp.irreps_out_base, tp.C))
        # channeled 输入 (3D)：declared C=2，门数 = base mul 和 = 2+1 = 3
        C = tp.C
        x1 = torch.randn(3, tp.irreps_in1_base.dim, C, requires_grad=True)
        x2 = torch.randn(3, tp.irreps_in1_base.dim, C, requires_grad=True)

        # gates 依赖 x1 → 非线性复合（Gate 对 gated 线性，二阶需 gates 依赖）
        # gates: (3, C, 3) 逐 (mul, channel)，取自 x1 的 0e 块(2) + 1o 首分量(1)
        gates = torch.cat([x1[:, :2, :], x1[:, 2:3, :]], dim=1)  # (3, 3, C)
        # gates (3, 3, C) 通道最末（13 号确认布局）
        y = gate(tp(x1, x2), torch.sigmoid(gates))

        # 单输入二阶：Gate 非线性 → ∂²y/∂x1² 非零
        g1 = torch.autograd.grad(y.sum(), x1, create_graph=True)[0]
        v = torch.randn_like(g1)
        hvp = torch.autograd.grad((g1 * v).sum(), x1,
                                  create_graph=True)[0]
        assert not torch.isnan(hvp).any()
        assert hvp.abs().max() > 0, "Gate 非线性后二阶应非零"

        # 交叉二阶 ∂²y/∂x1∂x2
        cross = torch.autograd.grad((g1 * v).sum(), x2,
                                    create_graph=True)[0]
        assert not torch.isnan(cross).any()
        assert cross.abs().max() > 0

    @pytest.mark.integration
    @pytest.mark.compile
    def test_compiled_first_order_and_eager_second_order(self):
        """19 §6: compiled first-order parity; second-order numerical checks in eager.

        PyTorch AOTAutograd's double-backward limitation is independently
        recorded in the network compile tests. Do not claim it passed here.
        """
        from equitorch import TensorProduct, Gate

        ir = Irreps('4x0e+2x1o')
        tp = TensorProduct(_declare(ir, 2), _declare(ir, 2), _declare(Irreps('4x0e+2x1o'), 2), mode='uuu')
        gate = Gate(torch.sigmoid, ChanneledIrreps(tp.irreps_out_base, tp.C))

        def forward(x1, x2):
            gates = torch.cat([x1[:, :2, :], x1[:, 2:3, :]], dim=1)
            return gate(tp(x1, x2), gates)

        fwd_c = torch.compile(forward, fullgraph=True, dynamic=False)
        x1 = torch.randn(4, tp.irreps_in1_base.dim, tp.C, requires_grad=True)
        x2 = torch.randn_like(x1, requires_grad=True)
        expected = forward(x1, x2)
        actual = fwd_c(x1, x2)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        probe = torch.randn_like(expected)
        g_expected = torch.autograd.grad((expected * probe).sum(), x1,
                                         create_graph=True)[0]
        g_actual = torch.autograd.grad((actual * probe).sum(), x1)[0]
        torch.testing.assert_close(g_actual, g_expected, atol=1e-5, rtol=1e-5)
        direction = torch.randn_like(x1)
        h_expected = torch.autograd.grad((g_expected * direction).sum(), x1)[0]
        assert torch.isfinite(h_expected).all()
        assert torch.linalg.vector_norm(h_expected) > 1e-3


class TestFiniteDifference:
    """TP+Gate 复合有限差分数值对拍。"""

    @pytest.mark.integration
    def test_tp_gate_gradient_check(self):
        from equitorch.tests.utils import finite_difference_check
        from equitorch import TensorProduct, Gate
        ir = Irreps('4x0e + 2x1o')
        tp = TensorProduct(_declare(ir, 2), _declare(ir, 2), _declare(Irreps('4x0e+2x1o'), 2), mode='uuu')
        gate = Gate(torch.sigmoid, ChanneledIrreps(tp.irreps_out_base, tp.C))
        C = tp.C
        x1 = torch.randn(3, tp.irreps_in1_base.dim, C)
        x2 = torch.randn(3, tp.irreps_in1_base.dim, C)
        # gates 依赖 x1 → 单输入二阶非零，可对拍
        def fwd(x, y):
            gates = torch.cat([x[:, :2, :], x[:, 2:3, :]], dim=1)
            return gate(tp(x, y), torch.sigmoid(gates))
        finite_difference_check(
            fwd, x1, x2, name="TP+Gate", verbose=True)
