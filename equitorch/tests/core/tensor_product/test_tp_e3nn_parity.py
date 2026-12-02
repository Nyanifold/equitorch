"""Tests for TensorProduct (规范 3D 布局 (N, D_base, C) + 正确 mode 语义).

规范依据: dev-docs/15-design-revision-20260806.md §6.1,
00-conventions.md §4.3, dev-docs/18-tensor-product-backend.md.

mode 语义（2026-08-08 确认）：equitorch channel = e3nn/cuet mul、
base mul = e3nn 块重复（副本）。uuu ↔ e3nn uuu、u1u ↔ uvu(v=1)、
uu1 ↔ uuw(w=1)。数值对拍 = e3nn TensorProduct 指令（非 FCTP！）。
"""

import torch
import pytest
from equitorch import Irreps
from equitorch import TensorProduct
from equitorch.tests.utils.tensor_product_helpers import _declare as _declare
from equitorch.tests.utils.phase3.tensor_product import _e3nn_ref
from equitorch.tests.utils.phase3.tensor_product import _e3nn_to_eqt
from equitorch.tests.utils.phase3.tensor_product import _eqt_to_e3nn
from equitorch import ChanneledIrreps
from equitorch import FullTensorProduct
from equitorch.tests.utils.phase3.tp_nontrivial import C
from equitorch.tests.utils.phase3.tp_nontrivial import D_BASE
from equitorch.tests.utils.phase3.tp_nontrivial import _ch
from equitorch.tests.utils.phase3.tp_nontrivial import _e3nn_ref_subset
from equitorch.tests.utils.phase3.tp_nontrivial import _e3nn_to_eqt_seg
from equitorch.tests.utils.phase3.tp_nontrivial import _eq_weight_for

class TestNumericalVsE3nn:
    """数值对拍：equitorch TP vs e3nn TensorProduct 指令（uuu/uvu/uuw），全部 mode。"""

    def _e3nn_fulltp_ref(self, b1, b2, C, mode):
        """e3nn 参考：NequIP 式三重循环 instructions，副本展开 irreps。"""
        import e3nn.o3
        s1 = '+'.join([f'{C}x{ir}' for mul, ir in b1 for _ in range(mul)])
        s2 = '+'.join([f'{C}x{ir}' for mul, ir in b2 for _ in range(mul)])
        ir1 = e3nn.o3.Irreps(s1)
        ir2 = e3nn.o3.Irreps(s2)
        instr = []
        for i1, (m1, irA) in enumerate(ir1):
            for i2, (m2, irB) in enumerate(ir2):
                for irC in irA * irB:
                    instr.append((i1, i2, len(instr), mode, False))
        out_e = e3nn.o3.Irreps(
            [(C, irC)
             for _, (_, irA) in enumerate(ir1)
             for _, (_, irB) in enumerate(ir2)
             for irC in irA * irB])
        return e3nn.o3.TensorProduct(ir1, ir2, out_e, instr,
                                     irrep_normalization="component",
                                     path_normalization="element",
                                     shared_weights=True,
                                     internal_weights=True)

    @pytest.mark.parity
    def test_uuu_vs_e3nn(self):
        import e3nn.o3
        torch.manual_seed(0)
        ir = Irreps('4x0e+2x1o')
        tp = TensorProduct(_declare(ir, 2), _declare(ir, 2), _declare(ir, 2), mode='uuu')
        C, b = tp.C, tp.irreps_in1_base
        s = '+'.join([f'{C}x{ir}' for mul, ir in b for _ in range(mul)])
        ref = _e3nn_ref(e3nn.o3.Irreps(s), e3nn.o3.Irreps(s),
                        e3nn.o3.Irreps(s), 'uuu')
        assert ref.weight_numel == tp.weight_numel
        N = 3
        x1 = torch.randn(N, b.dim, C)
        x2 = torch.randn(N, b.dim, C)
        y = tp(x1, x2)
        y_ref = ref(_eqt_to_e3nn(x1, b, C, N), _eqt_to_e3nn(x2, b, C, N),
                    tp.weights.t().reshape(-1))
        assert (y - _e3nn_to_eqt(y_ref, b, C, N)).abs().max() < 2e-6

    @pytest.mark.parity
    def test_u1u_vs_e3nn(self):
        import e3nn.o3
        torch.manual_seed(0)
        ir1 = Irreps('4x0e+2x1o')
        ir2 = Irreps('1x0e+1x1o')
        ir3 = Irreps('4x0e+2x1o')
        tp = TensorProduct(_declare(ir1, 2), _declare(ir2, 1), _declare(ir3, 2), mode='u1u')
        C, b1, b2 = tp.C, tp.irreps_in1_base, tp.irreps_in2_base
        s1 = '+'.join([f'{C}x{ir}' for mul, ir in b1 for _ in range(mul)])
        s2 = str(b2)  # in2 mul=1（无副本展开）
        ref = _e3nn_ref(e3nn.o3.Irreps(s1), e3nn.o3.Irreps(s2),
                        e3nn.o3.Irreps(s1), 'uvu')
        assert ref.weight_numel == tp.weight_numel
        N = 3
        x1 = torch.randn(N, b1.dim, C)
        x2 = torch.randn(N, b2.dim, 1)
        y = tp(x1, x2)
        y_ref = ref(_eqt_to_e3nn(x1, b1, C, N), x2[..., 0],
                    tp.weights.t().reshape(-1))
        assert (y - _e3nn_to_eqt(y_ref, b1, C, N)).abs().max() < 2e-6

    @pytest.mark.parity
    def test_uu1_vs_e3nn(self):
        import e3nn.o3
        torch.manual_seed(0)
        ir1 = Irreps('4x0e+2x1o')
        ir3 = Irreps('1x0e')
        tp = TensorProduct(_declare(ir1, 2), _declare(ir1, 2), ir3, mode='uu1')
        C, b1 = tp.C, tp.irreps_in1_base
        s1 = '+'.join([f'{C}x{ir}' for mul, ir in b1 for _ in range(mul)])
        ref = _e3nn_ref(e3nn.o3.Irreps(s1), e3nn.o3.Irreps(s1),
                        e3nn.o3.Irreps('1x0e'), 'uuw')
        assert ref.weight_numel == tp.weight_numel
        N = 3
        x1 = torch.randn(N, b1.dim, C)
        x2 = torch.randn(N, b1.dim, C)
        y = tp(x1, x2)
        y_ref = ref(_eqt_to_e3nn(x1, b1, C, N), _eqt_to_e3nn(x2, b1, C, N),
                    tp.weights.t().reshape(-1))
        assert (y - y_ref).abs().max() < 2e-6

    @pytest.mark.parity
    def test_full_uuu_vs_e3nn(self):
        """FullTensorProduct（无权重）uuu vs e3nn NequIP 式 instructions。"""
        import e3nn.o3
        from equitorch.core.tensor_product import FullTensorProduct
        torch.manual_seed(0)
        ir = Irreps('2x0e+1x1o')
        ftp = FullTensorProduct(ir, ir, mode='uuu')
        C, b1 = ftp.C, ftp.irreps_in1_base
        s1 = '+'.join([f'{C}x{irr}' for mul, irr in b1 for _ in range(mul)])
        ir_e = e3nn.o3.Irreps(s1)
        out_e = e3nn.o3.Irreps(
            [(C, str(ir_out)) for (_, _, _, ir_out, _) in
             ftp._expand_paths])
        instr = [(I, J, k, 'uuu', False)
                 for (I, J, k, _, _) in ftp._expand_paths]
        ref = e3nn.o3.TensorProduct(ir_e, ir_e, out_e, instr,
                                    irrep_normalization="component",
                                    path_normalization="element",
                                    shared_weights=True,
                                    internal_weights=True)
        N = 3
        x1 = torch.randn(N, b1.dim, C)
        x2 = torch.randn(N, b1.dim, C)
        y = ftp(x1, x2)
        y_ref = ref(_eqt_to_e3nn(x1, b1, C, N),
                    _eqt_to_e3nn(x2, b1, C, N))
        # 输出 = ir_mul 合并布局（06 §1）：e3nn 段序输出经原语组内合并后比较
        y_ref_m = y_ref.reshape(N, -1, C)[:, ftp._merge_expand, :][..., 0]
        assert (y[..., 0] - y_ref_m).abs().max() < 2e-6

    @pytest.mark.parity
    def test_full_u1u_vs_e3nn(self):
        """FullTensorProduct（无权重）u1u vs e3nn uvu 无权重。"""
        import e3nn.o3
        from equitorch.core.tensor_product import FullTensorProduct
        torch.manual_seed(0)
        ir1 = Irreps('2x0e+1x1o')
        ir2 = Irreps('1x0e+1x1o')
        ftp = FullTensorProduct(ir1, _declare(ir2, 1), mode='u1u')
        C, b1 = ftp.C, ftp.irreps_in1_base
        s1 = '+'.join([f'{C}x{irr}' for mul, irr in b1 for _ in range(mul)])
        ir_e = e3nn.o3.Irreps(s1)
        ir2_e = e3nn.o3.Irreps(str(ir2))
        out_e = e3nn.o3.Irreps(
            [(C, str(ir_out)) for (_, _, _, ir_out, _) in
             ftp._expand_paths])
        instr = [(I, J, k, 'uvu', False)
                 for (I, J, k, _, _) in ftp._expand_paths]
        ref = e3nn.o3.TensorProduct(ir_e, ir2_e, out_e, instr,
                                    irrep_normalization="component",
                                    path_normalization="element",
                                    shared_weights=True,
                                    internal_weights=True)
        N = 3
        x1 = torch.randn(N, b1.dim, C)
        x2 = torch.randn(N, ir2.dim, 1)
        y = ftp(x1, x2)
        y_ref = ref(_eqt_to_e3nn(x1, b1, C, N), x2[..., 0])
        # 输出 = ir_mul 合并布局（06 §1）：e3nn 段序输出经原语组内合并后比较
        y_ref_m = y_ref.reshape(N, -1, C)[:, ftp._merge_expand, :][..., 0]
        assert (y[..., 0] - y_ref_m).abs().max() < 2e-6


class TestTPNontrivialVsE3nn:
    """对拍：e3nn 原始类三 mode（自定义 paths 子集，C=128 保持）。

    全连接段级指令爆炸不可构建；对拍用 base paths 子集验证布局桥接 +
    权重序 + 归一化链（非平凡 channel C=128 下）。全连接语义由
    TestTPNontrivialEquivariance（旋转两路径）与 weight_numel 公式覆盖。
    """

    # base 三元组子集（合法 CG 对：0⊗0→0、1⊗1→0/1/2、1⊗2→1/2/3、4⊗4→0..8 等）
    PATHS_UUU = [(0, 0, 0), (1, 1, 1), (1, 2, 1), (2, 1, 1), (4, 4, 0),
                 (4, 4, 1), (4, 4, 2), (4, 4, 3), (4, 4, 4)]

    @pytest.mark.parity
    def test_uuu(self):
        torch.manual_seed(0)
        tp = TensorProduct(_ch(), _ch(), _ch(), mode='uuu',
                           paths=self.PATHS_UUU)
        b = tp.irreps_in1_base
        ref = _e3nn_ref_subset(b, b, b, C, 'uuu', self.PATHS_UUU)
        assert ref.weight_numel == tp.backend.weight_numel
        N = 4
        x1 = torch.randn(N, D_BASE, C)
        x2 = torch.randn(N, D_BASE, C)
        y = tp(x1, x2)
        y_ref = ref(_eqt_to_e3nn(x1, b, C, N), _eqt_to_e3nn(x2, b, C, N),
                    _eq_weight_for(tp, self.PATHS_UUU))
        assert (y - _e3nn_to_eqt(y_ref, b, C, N)).abs().max() < 2e-6

    @pytest.mark.parity
    def test_u1u(self):
        torch.manual_seed(0)
        b2 = Irreps('1x0+1x1+1x2+1x3+1x4')
        paths = [(0, 0, 0), (1, 1, 1), (2, 2, 2), (3, 3, 3), (4, 4, 4),
                 (1, 2, 1), (2, 1, 1)]
        tp = TensorProduct(_ch(), ChanneledIrreps(b2, 1), _ch(), mode='u1u', paths=paths)
        b1 = tp.irreps_in1_base
        ref = _e3nn_ref_subset(b1, b2, b1, C, 'uvu', paths)
        N = 4
        x1 = torch.randn(N, D_BASE, C)
        x2 = torch.randn(N, 25, 1)
        y = tp(x1, x2)
        y_ref = ref(_eqt_to_e3nn(x1, b1, C, N), x2[..., 0],
                    _eq_weight_for(tp, paths))
        assert (y - _e3nn_to_eqt(y_ref, b1, C, N)).abs().max() < 2e-6

    @pytest.mark.parity
    def test_uu1(self):
        torch.manual_seed(0)
        b3 = Irreps('1x0')
        # 合法 CG：l⊗l → 0（l1⊗l2 含 l=0 仅当 l1==l2）
        paths = [(0, 0, 0), (1, 1, 0), (2, 2, 0), (3, 3, 0), (4, 4, 0)]
        tp = TensorProduct(_ch(), _ch(), b3, mode='uu1', paths=paths)
        b1 = tp.irreps_in1_base
        ref = _e3nn_ref_subset(b1, b1, b3, C, 'uuw', paths)
        N = 4
        x1 = torch.randn(N, D_BASE, C)
        x2 = torch.randn(N, D_BASE, C)
        y = tp(x1, x2)
        y_ref = ref(_eqt_to_e3nn(x1, b1, C, N), _eqt_to_e3nn(x2, b1, C, N),
                    _eq_weight_for(tp, paths))
        assert (y - y_ref).abs().max() < 2e-6

    @pytest.mark.parity
    def test_full_uuu(self):
        """FullTensorProduct（无权重）uuu vs e3nn NequIP 式指令 TP。

        FTP 的 path = base 块级 (a,b,irC)，输出段 = **每 (path, I, J) 独立**
        （段数 = Σ_paths μ_a·μ_b，与 _out_dims 一致）；e3nn 参考 = 逐 path
        展开副本段指令、每 (I,J) 独立输出段（NequIP 式 instructions，
        2026-08-08 用户确认：mode 从 uvu 改为 uuu/u1u/uu1 任选）。
        """
        import e3nn.o3
        torch.manual_seed(0)
        ir_t = Irreps('512x0+256x1+128x2+128x3+128x4')
        ftp = FullTensorProduct(_ch(), _ch(), mode='uuu')
        C_ = ftp.C
        b1, b2 = ftp.irreps_in1_base, ftp.irreps_in2_base
        s1 = '+'.join([f'{C_}x{ir}e' for mul, ir in b1 for _ in range(mul)])
        s2 = '+'.join([f'{C_}x{ir}e' for mul, ir in b2 for _ in range(mul)])
        ir1 = e3nn.o3.Irreps(s1)
        ir2 = e3nn.o3.Irreps(s2)
        from equitorch.irreps.tensor_product import cg_couplings
        # 指令从 _expand_paths 动态构造（段序 = FullTP (l,p) 有序，
        # 2026-08-12；K 每 (I,J) 独立递增，段数与 _out_dims 一致）
        instr = []
        out_ir = []
        for (I, J, K, ir_out, _) in ftp._expand_paths:
            instr.append((I, J, K, 'uuu', False))
            out_ir.append(ir_out)
        out_e = e3nn.o3.Irreps(
            '+'.join([f'{C_}x{irC.l}e' for irC in out_ir]))
        ref = e3nn.o3.TensorProduct(ir1, ir2, out_e, instr,
                                    irrep_normalization="component",
                                    path_normalization="element",
                                    shared_weights=True,
                                    internal_weights=True)
        # FTP 输出段序应与参考一致（每 (path, I, J) 一段）
        out_dims = [path.irreps[2].dim for path in ftp.plan.copy_paths]
        assert len(out_ir) == len(out_dims), \
            f"段数 {len(out_ir)} vs {len(out_dims)}"
        assert sum(out_dims) == ftp.irreps_out.dim
        N = 4
        x1 = torch.randn(N, D_BASE, C_)
        x2 = torch.randn(N, D_BASE, C_)
        y = ftp(x1, x2)
        y_ref = ref(_eqt_to_e3nn(x1, b1, C_, N),
                    _eqt_to_e3nn(x2, b2, C_, N))
        y_ref_eqt = _e3nn_to_eqt_seg(y_ref, N, C_, out_ir)  # 段序
        # 输出 = ir_mul 合并布局：段序组内合并后与 y 比较
        y_ref_merged = y_ref_eqt[:, ftp._merge_expand, :]
        assert (y - y_ref_merged).abs().max() < 2e-6

