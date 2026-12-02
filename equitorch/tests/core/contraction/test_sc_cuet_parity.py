"""C05 SymmetricContraction 非平凡 case 四验证（#133-#136）。

本文件保留参考 cuet 数值对拍；CPU/CUDA、精度、阶数、块序和
非均匀副本的直接等变参数矩阵见 test_equivariance_contracts.py。

- 数值（#133）：N=1024 非平凡前向+反向+交叉二阶；与 cuet 原始类逐位对拍
- 语意（#134）：weight_numel、共享/外部权重、逐原子权重语义
- 等变（#135）：旋转两路径（输出按 (1, ir) 块旋转）
- 对拍（#136）：cuet.SymmetricContraction 原始类（同构造 + 权重表 + indices）
"""

import torch
import pytest
from equitorch.tests.utils.phase3.symmetric_contraction import _build

class TestSCVsCuet:
    """#136 对拍：cuet.SymmetricContraction 原始类。

    转换：equitorch 权重 (N, P_total·C)（共享广播）→ cuet 表 (N, P_total, C) +
    indices=arange(N)；布局 (N, D, C) → cuet (N, D·C)（ir_mul 展平）。
    """

    @pytest.mark.parity
    def test_forward_backward(self):
        import cuequivariance as cue
        from cuequivariance_torch.operations.symmetric_contraction import \
            SymmetricContraction as CuetSC
        torch.manual_seed(0)
        C_ = 8
        sc = _build(C=C_, correlation=3)
        ir_in = cue.Irreps(
            'SO3', '+'.join(f'{C_}x{ir.l}' for _, ir in sc.irreps_in))
        ir_out = cue.Irreps(
            'SO3', '+'.join(f'{C_}x{ir.l}' for _, ir in sc.irreps_out))
        ref = CuetSC(ir_in, ir_out, contraction_degree=3,
                     num_elements=8, layout=cue.ir_mul,
                     dtype=torch.get_default_dtype(), method='naive')
        N = 8
        x = torch.randn(N, 9, C_)
        y = sc(x)
        # 参考：权重表 = equitorch 共享权重广播 (N, P_total, C) + indices=arange
        w_tbl = sc.weights.detach().reshape(1, -1).expand(N, -1) \
            .reshape(N, sc.num_paths, C_)
        with torch.no_grad():
            ref.weight.copy_(w_tbl)
        y_ref = ref(x.reshape(N, -1),
                    torch.arange(N, dtype=torch.int32))
        # cuet 输出 (N, Σ d·C) 逐块 (m, C)（ir_mul 块主序）→ (N, Σ o, C)
        # （2026-08-10 修复：旧 ``reshape(N, C, -1).permute(0,2,1)`` 将
        # (m, C) 平铺误读为 (C, m)，多块时 m 与 C 混淆——与 equitorch SC 输出
        # 布局修复同步，见 dev-docs/20 号 MACE 节）。
        y_ref = y_ref.reshape(N, -1, C_)
        # fp32 下 num_elements=1 后端（构造期急切构建，compile 兼容，
        # 2026-08-10）与 num_elements=N 的 naive einsum 路径存在
        # ~1e-5 累加噪声（00 §1.1 fp32 前向容差 1e-4 内）
        assert (y - y_ref).abs().max() < 5e-5

        # 反向
        g = torch.autograd.grad(y.sum(), sc.weights)[0]
        g_ref = torch.autograd.grad(y_ref.sum(), ref.weight)[0]
        # 梯度映射：共享权重 broadcast → 参考表各原子梯度求和
        assert (g - g_ref.sum(0).reshape(-1)).abs().max() < 1e-5

