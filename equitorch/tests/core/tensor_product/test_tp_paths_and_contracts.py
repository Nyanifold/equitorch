"""Tests for TensorProduct (规范 3D 布局 (N, D_base, C) + 正确 mode 语义).

规范依据: dev-docs/15-design-revision-20260806.md §6.1,
00-conventions.md §4.3, dev-docs/18-tensor-product-backend.md.

mode 语义（2026-08-08 确认）：equitorch channel = e3nn/cuet mul、
base mul = e3nn 块重复（副本）。uuu ↔ e3nn uuu、u1u ↔ uvu(v=1)、
uu1 ↔ uuw(w=1)。数值对拍 = e3nn TensorProduct 指令（非 FCTP！）。
"""

from equitorch.tests.utils.symmetry import assert_equivariant
import torch
import pytest
from equitorch import Irreps
from equitorch import TensorProduct
from equitorch.core.rotation import RepresentationMatrix
from equitorch.core.rotation import RepresentationAction
from equitorch.tests.utils.tensor_product_helpers import _declare as _declare
from equitorch.tests.utils.phase3.tensor_product import _e3nn_ref
from equitorch.tests.utils.phase3.tensor_product import _e3nn_to_eqt
from equitorch.tests.utils.phase3.tensor_product import _eqt_to_e3nn
from equitorch import ChanneledIrreps
from equitorch.tests.utils.phase3.tp_nontrivial import C
from equitorch.tests.utils.phase3.tp_nontrivial import D_BASE
from equitorch.tests.utils.phase3.tp_nontrivial import IR
from equitorch.tests.utils.phase3.tp_nontrivial import _cg_contains
from equitorch.tests.utils.phase3.tp_nontrivial import _ch

class TestTensorProductModes:




    @pytest.mark.contract
    def test_no_so3_o3_mixing(self):
        with pytest.raises(ValueError):
            TensorProduct(Irreps('1x0e'), Irreps('1x0'), Irreps('1x0e'))

    @pytest.mark.contract
    def test_external_weights(self):
        tp = TensorProduct(Irreps('2x0e+1x1o'), Irreps('2x0e+1x1o'),
                           Irreps('2x0e+1x1o'), mode='uuu',
                           internal_weights=False)
        assert tp.weights is None
        assert "weights" not in tp.state_dict()
        w = torch.randn(tp.C, len(tp._expand_paths))
        y = tp(torch.randn(1, 5, 1), torch.randn(1, 5, 1), weight=w)
        assert y.shape == (1, 5, 1)


class TestPerSampleWeights:
    """逐样本权重（NequIP/MACE 逐边权重语义，TP 必有权重）。"""

    @pytest.mark.contract
    def test_per_sample_uuu(self):
        """逐样本权重 (N, C, |P|) vs 逐样本 e3nn uuu 参考（shared=False）。"""
        import e3nn.o3
        torch.manual_seed(0)
        ir = Irreps('4x0e+2x1o')
        tp = TensorProduct(_declare(ir, 2), _declare(ir, 2), _declare(ir, 2), mode='uuu',
                           internal_weights=False)
        C, b = tp.C, tp.irreps_in1_base
        s = '+'.join([f'{C}x{ir}' for mul, ir in b for _ in range(mul)])
        # shared_weights=False 需构造时指定（逐样本权重）
        instr = []
        for i1, (m1, irA) in enumerate(e3nn.o3.Irreps(s)):
            for i2, (m2, irB) in enumerate(e3nn.o3.Irreps(s)):
                for i3, (m3, irC) in enumerate(e3nn.o3.Irreps(s)):
                    if irC in irA * irB:
                        instr.append((i1, i2, i3, 'uuu', True))
        ref = e3nn.o3.TensorProduct(s, s, s, instr,
                                    irrep_normalization="component",
                                    path_normalization="element",
                                    shared_weights=False,
                                    internal_weights=False)
        N = 3
        x1 = torch.randn(N, b.dim, C)
        x2 = torch.randn(N, b.dim, C)
        w = torch.randn(N, C, len(tp._expand_paths))  # 逐样本
        y = tp(x1, x2, weight=w)
        # 逐样本参考：第 n 行权重 = w[n]（(C, |P|) → path 主 channel 内）
        y_ref = ref(_eqt_to_e3nn(x1, b, C, N), _eqt_to_e3nn(x2, b, C, N),
                    w.permute(0, 2, 1).reshape(N, -1))
        assert (y - _e3nn_to_eqt(y_ref, b, C, N)).abs().max() < 2e-6

    @pytest.mark.contract
    def test_shared_external_uu1(self):
        """共享外部权重 uu1 vs e3nn uuw。"""
        import e3nn.o3
        torch.manual_seed(0)
        ir1 = Irreps('4x0e+2x1o')
        ir3 = Irreps('1x0e')
        tp = TensorProduct(_declare(ir1, 2), _declare(ir1, 2), ir3, mode='uu1',
                           internal_weights=False)
        C, b1 = tp.C, tp.irreps_in1_base
        s1 = '+'.join([f'{C}x{ir}' for mul, ir in b1 for _ in range(mul)])
        ref = _e3nn_ref(e3nn.o3.Irreps(s1), e3nn.o3.Irreps(s1),
                        e3nn.o3.Irreps('1x0e'), 'uuw')
        N = 3
        x1 = torch.randn(N, b1.dim, C)
        x2 = torch.randn(N, b1.dim, C)
        w = torch.randn(C, len(tp._expand_paths))  # 共享
        y = tp(x1, x2, weight=w)
        y_ref = ref(_eqt_to_e3nn(x1, b1, C, N), _eqt_to_e3nn(x2, b1, C, N),
                    w.t().reshape(-1))
        assert (y - y_ref).abs().max() < 2e-6


class TestCustomPaths:
    @pytest.mark.contract
    def test_subset_paths(self):
        """只保留 (0,0,0) base path：输出仅 0e 块。"""
        ir = Irreps('2x0e+1x1o')
        tp = TensorProduct(ir, ir, ir, mode='uuu', paths=[(0, 0, 0)])
        assert tp.num_paths == 1
        # 展开后 (0,0,0) 副本组合：2·2·2 = 8 条 path（C=1 时 μ=2）
        assert len(tp._expand_paths) == 8
        x1 = torch.randn(3, 5, 1)
        x2 = torch.randn(3, 5, 1)
        y = tp(x1, x2)
        assert y.shape == (3, 5, 1)
        l1_block = y[:, 2:5, :]
        assert l1_block.abs().max() < 1e-6

    @pytest.mark.contract
    def test_scalar_only_subset_boundary(self):
        """Scalar-path boundary; nontrivial subsets live in contracts tests."""
        ir = Irreps('2x0e+1x1o')
        tp = TensorProduct(ir, ir, ir, mode='uuu', paths=[(0, 0, 0)])
        D = RepresentationMatrix(ir).from_eulers(
            torch.tensor([0.4]), torch.tensor([1.1]), torch.tensor([0.2])).squeeze(0)
        act = RepresentationAction((ir, 1))
        x1 = torch.randn(3, 5, 1)
        x2 = torch.randn(3, 5, 1)
        path1 = act(tp(x1, x2), rep=D)
        path2 = tp(act(x1, rep=D), act(x2, rep=D))
        assert_equivariant(path1, path2, atol=0.0002, rtol=0.0)


class TestTPNontrivialSemantic:
    """语意：weight_numel、paths 子集、外部权重、显式 C、mode 校验。"""

    @pytest.mark.contract
    def test_weight_numel_uuu(self):
        tp = TensorProduct(_ch(), _ch(), _ch(), mode='uuu')
        b = tp.irreps_in1_base
        # 默认全合法三元组：Σ_{合法 (a,b,c)} μ_a·μ_b·μ_c × C
        legal = 0
        for i1, (m1, ir1) in enumerate(b):
            for i2, (m2, ir2) in enumerate(b):
                for i3, (m3, ir3) in enumerate(b):
                    if _cg_contains(ir1, ir2, ir3):
                        legal += m1 * m2 * m3
        assert tp.weight_numel == C * legal

    @pytest.mark.contract
    def test_explicit_channel_not_overridden(self):
        """显式 ChanneledIrreps C 优先于 gcd 推断（2026-08-08 修复）。"""
        tp = TensorProduct(_ch(), _ch(), _ch(), mode='uuu')
        assert tp.C == 128
        assert str(tp.irreps_in1_base).replace(' ', '') == IR

    @pytest.mark.contract
    def test_paths_subset(self):
        """自定义 paths 子集：仅 (0,0,0)（l=0 自耦合 → 0）。"""
        torch.manual_seed(0)
        tp = TensorProduct(_ch(), _ch(), _ch(), mode='uuu', paths=[(0, 0, 0)])
        y = tp(torch.randn(3, D_BASE, C), torch.randn(3, D_BASE, C))
        # 仅 0e 输出非零：base_out 块 0 = l=0
        assert y.shape[1] == D_BASE
        # 输出 l>0 块应为零（无 path 贡献）
        assert y[:, 4:, :].abs().max() == 0

    @pytest.mark.contract
    def test_external_weights(self):
        torch.manual_seed(0)
        tp = TensorProduct(_ch(), _ch(), _ch(), mode='uuu',
                           internal_weights=False)
        w = torch.randn(2, tp.C, tp.backend.weight_numel // tp.C)
        y = tp(torch.randn(2, D_BASE, C), torch.randn(2, D_BASE, C), weight=w)
        assert y.shape == (2, D_BASE, C)
        with pytest.raises(ValueError):
            tp(torch.randn(2, D_BASE, C), torch.randn(2, D_BASE, C))

    @pytest.mark.contract
    def test_mode_validation(self):
        # u1u：in2 base μ≠1 报错（channeled μ=2）
        with pytest.raises(ValueError):
            TensorProduct(_ch(), ChanneledIrreps('2x0+1x1+1x2+1x3+1x4', C),
                          _ch(), mode='u1u')
        # uu1：out base μ≠1 报错
        with pytest.raises(ValueError):
            TensorProduct(_ch(), _ch(), ChanneledIrreps('2x0', C),
                          mode='uu1')
        with pytest.raises(ValueError):
            TensorProduct(_ch(), _ch(), _ch(), mode='uvw')  # 未知 mode

    @pytest.mark.contract
    def test_no_so3_o3_mix(self):
        from equitorch import Irreps as I
        ch_o3 = ChanneledIrreps('4x0e+2x1o', C)
        with pytest.raises(ValueError):
            TensorProduct(_ch(), ch_o3, _ch(), mode='uuu')

