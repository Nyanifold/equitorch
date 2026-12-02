r"""Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE.txt file in this directory.

两端节点读取、分块Wigner作用和固定局部置换。

source和target沿通道拼接，按三个角动量块旋转并排列为m_block。
"""

from __future__ import annotations

import torch

from equitorch.core._triton_wigner.constants import M_TO_L_GATHER_IDX


def _permute_m_to_l(x: torch.Tensor) -> torch.Tensor:
    r"""将m主序系数置换为l主序。

    用于矩阵伴随计算，将上游梯度还原为l主序。

    Args:
        x (torch.Tensor): 形状(E,9,C)或(E,9,2*C)的m主序张量，系数轴为dim=1。

    Returns:
        torch.Tensor: 前导边轴及通道轴保持的l主序张量。
    """
    return x[:, M_TO_L_GATHER_IDX, :]


@torch.compiler.allow_in_graph
class NodeToEdgeWignerPermuteFunction(torch.autograd.Function):
    r"""两端节点读取、分块Wigner作用和固定局部置换。

    source和target沿通道拼接，按三个角动量块旋转并排列为m_block。

    Shape:
        节点(N,9,C)、端点(2,E)与矩阵(E,9,9)，返回两份(E,9,2*C)张量。

    Note:
        普通即时一阶VJP使用融合内核及前向辅助值。记录导数图或编译反向
        从原始输入重建可微规则，JVP同时处理特征和矩阵切向量。
        完整布局、CUDA/精度及通道域由_aligned_execution包装检查。
    """

    generate_vmap_rule = True

    @staticmethod
    def forward(
        x: torch.Tensor,
        edge_index: torch.Tensor,
        wigner: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""执行融合前向并返回计算辅助值。

        Args:
            x (torch.Tensor): l_major节点值(N,9,C)。
            edge_index (torch.Tensor): 固定端点(2,E)，source在前。
            wigner (torch.Tensor): 逐边矩阵(E,9,9)。

        Returns:
            tuple[torch.Tensor, torch.Tensor]: m_block结果与旋转前端点辅助值，均为(E,9,2*C)。辅助值标为不可微。
        """
        num_edges = edge_index.shape[1]
        sphere_channels = x.shape[2]

        # Allocation VISIBLE to torch.compile (can be optimized)
        out = torch.empty(
            (num_edges, 9, sphere_channels * 2),
            dtype=x.dtype,
            device=x.device,
        )
        x_edge = torch.empty(
            (num_edges, 9, sphere_channels * 2),
            dtype=x.dtype,
            device=x.device,
        )

        # 确保输入在传入 Triton 前连续存储
        x = x.contiguous()

        # ONLY kernel launch is opaque (via custom_op with mutates_args)
        torch.ops.eqt_wigner._kernel_node_to_edge_wigner_permute(
            x, edge_index, wigner, out, x_edge
        )

        return out, x_edge

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, edge_index, wigner = inputs
        _, x_edge = output
        ctx.mark_non_differentiable(x_edge)
        ctx.save_for_backward(x, x_edge, edge_index, wigner)
        ctx.save_for_forward(x, edge_index, wigner)
        ctx.num_nodes = x.shape[0]

    @staticmethod
    def jvp(ctx, tangent_x, _tangent_index, tangent_wigner):
        from .differentiable import gather_jvp
        x, edge_index, wigner = ctx.saved_tensors
        return gather_jvp(x, edge_index, wigner, tangent_x, tangent_wigner), None

    @staticmethod
    def backward(
        ctx, grad_out: torch.Tensor, _grad_aux=None
    ) -> tuple[torch.Tensor, None, torch.Tensor]:
        r"""按实际导数调用选择融合或连续伴随规则。

        Args:
            grad_out (torch.Tensor): m_block上游伴随(E,9,2*C)。
            _grad_aux: 不可微辅助输出的空伴随。

        Returns:
            tuple: 节点伴随(N,9,C)、离散端点的None及矩阵伴随(E,9,9)。
        """
        original_x, x_edge, edge_index, wigner = ctx.saved_tensors
        num_edges = edge_index.shape[1]
        sphere_channels = grad_out.shape[2] // 2

        # 确保 grad_out 连续存储
        if torch.is_grad_enabled() or torch.compiler.is_compiling():
            from .differentiable import gather_vjp
            grad_x, grad_wigner = gather_vjp(original_x, edge_index, wigner, grad_out)
            return grad_x, None, grad_wigner

        grad_out = grad_out.contiguous()

        # Allocation VISIBLE to torch.compile
        grad_edge = torch.empty(
            (num_edges, 9, sphere_channels * 2),
            dtype=grad_out.dtype,
            device=grad_out.device,
        )

        # ONLY kernel launch is opaque
        torch.ops.eqt_wigner._kernel_node_to_edge_wigner_permute_bwd_dx(
            grad_out, wigner, grad_edge
        )

        # Scatter (VISIBLE to torch.compile)
        grad_x = torch.zeros(
            (ctx.num_nodes, 9, sphere_channels),
            dtype=grad_out.dtype,
            device=grad_out.device,
        )

        # Slice: grad_edge [E, 9, 2C] -> src at [:C], tgt at [C:]
        grad_src = grad_edge[:, :, :sphere_channels].reshape(
            num_edges, 9 * sphere_channels
        )
        grad_tgt = grad_edge[:, :, sphere_channels:].reshape(
            num_edges, 9 * sphere_channels
        )

        src_idx = edge_index[0]
        tgt_idx = edge_index[1]

        grad_x_flat = grad_x.view(ctx.num_nodes, 9 * sphere_channels)
        grad_x_flat.index_add_(0, src_idx, grad_src)
        grad_x_flat.index_add_(0, tgt_idx, grad_tgt)

        # grad_wigner = dy @ x^T using block-sparse structure
        # Convert grad to L-major for outer product
        grad_l = _permute_m_to_l(grad_out)  # [E, 9, 2C]

        E = x_edge.shape[0]
        grad_wigner = torch.zeros(E, 9, 9, device=wigner.device, dtype=wigner.dtype)

        # L=0 block (1x1)
        grad_wigner[:, 0, 0] = (grad_l[:, 0, :] * x_edge[:, 0, :]).sum(dim=-1)

        # L=1 block (3x3)
        grad_wigner[:, 1:4, 1:4] = torch.bmm(
            grad_l[:, 1:4, :], x_edge[:, 1:4, :].transpose(1, 2)
        )

        # L=2 block (5x5)
        grad_wigner[:, 4:9, 4:9] = torch.bmm(
            grad_l[:, 4:9, :], x_edge[:, 4:9, :].transpose(1, 2)
        )

        return grad_x, None, grad_wigner
