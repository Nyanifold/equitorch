r"""Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE.txt file in this directory.

局部m_block系数的逐边逆向矩阵作用。

先重排为l_major，再应用传入的三个角动量矩阵块。
"""

from __future__ import annotations

import torch


@torch.compiler.allow_in_graph
class PermuteWignerInvEdgeToNodeFunction(torch.autograd.Function):
    r"""局部m_block系数的逐边逆向矩阵作用。

    先重排为l_major，再应用传入的三个角动量矩阵块。

    Shape:
        输入(E,9,C)与矩阵(E,9,9)，返回逐边全局值(E,9,C)及重排辅助值。

    Note:
        普通即时一阶VJP使用融合内核及前向辅助值。记录导数图或编译反向
        从原始输入重建可微规则，JVP同时处理特征和矩阵切向量。
        完整布局、CUDA/精度及通道域由_aligned_execution包装检查。
    """

    generate_vmap_rule = True

    @staticmethod
    def forward(
        x: torch.Tensor,
        wigner: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""执行融合前向并返回计算辅助值。

        Args:
            x (torch.Tensor): m_block局部值(E,9,C)。
            wigner (torch.Tensor): 传入的逆向矩阵(E,9,9)。

        Returns:
            tuple[torch.Tensor, torch.Tensor]: l_major结果与重排辅助值，形状均为(E,9,C)。辅助值标为不可微。
        """

        # Allocation VISIBLE to torch.compile (can be optimized)
        out = torch.empty_like(x)
        x_l = torch.empty_like(x)

        # 确保输入在传入 Triton 前连续存储
        x = x.contiguous()

        # ONLY kernel launch is opaque (via custom_op with mutates_args)
        torch.ops.eqt_wigner._kernel_permute_wigner_inv_edge_to_node(x, wigner, out, x_l)

        return out, x_l

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, wigner = inputs
        _, x_l = output
        ctx.mark_non_differentiable(x_l)
        ctx.save_for_backward(x, x_l, wigner)
        ctx.save_for_forward(x, wigner)

    @staticmethod
    def jvp(ctx, tangent_x, tangent_wigner):
        from .differentiable import inverse_jvp
        x, wigner = ctx.saved_tensors
        return inverse_jvp(x, wigner, tangent_x, tangent_wigner), None

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor, _grad_aux=None) -> tuple[torch.Tensor, torch.Tensor]:
        r"""按实际导数调用选择融合或连续伴随规则。

        Args:
            grad_out (torch.Tensor): l_major上游伴随(E,9,C)。
            _grad_aux: 不可微辅助输出的空伴随。

        Returns:
            tuple: 局部值伴随(E,9,C)与矩阵伴随(E,9,9)。
        """
        original_x, x_l, wigner = ctx.saved_tensors
        num_edges = grad_out.shape[0]

        # 确保传入 Triton 前连续存储（empty_like 创建的 x_l 始终连续）
        if torch.is_grad_enabled() or torch.compiler.is_compiling():
            from .differentiable import inverse_vjp
            return inverse_vjp(original_x, wigner, grad_out)

        grad_out = grad_out.contiguous()

        # Allocation VISIBLE to torch.compile
        grad_x = torch.empty_like(grad_out)

        # ONLY kernel launch is opaque
        torch.ops.eqt_wigner._kernel_permute_wigner_inv_edge_to_node_bwd_dx(
            grad_out, wigner, grad_x
        )

        # Allocation VISIBLE to torch.compile (zeros for off-diagonal blocks)
        grad_wigner_flat = torch.zeros(
            (num_edges, 81),
            dtype=grad_out.dtype,
            device=grad_out.device,
        )

        # ONLY kernel launch is opaque
        torch.ops.eqt_wigner._kernel_permute_wigner_inv_edge_to_node_bwd_dw(
            grad_out, x_l, grad_wigner_flat
        )

        grad_wigner = grad_wigner_flat.reshape(num_edges, 9, 9)

        return grad_x, grad_wigner
