r"""Copyright (c) Meta Platforms, Inc. and affiliates.

This source code is licensed under the MIT license found in the
LICENSE.txt file in this directory.

以torch.library.triton_op注册融合块作用及其一阶内核。

eqt_wigner命名空间组织端点读取、逆向作用和对应VJP内核。
张量分配由上层函数完成，内核在声明的输出缓冲区写入结果，
编译图可以观察外围的张量与内存操作。
"""

from __future__ import annotations

from torch import (
    Tensor,  # noqa: TCH002 - needed at runtime for triton_op schema inference
)
from torch.library import triton_op, wrap_triton

from equitorch.core._triton_wigner.constants import BLOCK_C, GRID_E_STRIDE
from equitorch.core._triton_wigner.kernels import (
    node_to_edge_wigner_permute_bwd_dx_kernel,
    node_to_edge_wigner_permute_kernel,
    permute_wigner_inv_edge_to_node_bwd_dw_kernel,
    permute_wigner_inv_edge_to_node_bwd_dx_kernel,
    permute_wigner_inv_edge_to_node_kernel,
)

# =============================================================================
# node_to_edge_wigner_permute 的前向内核封装
# =============================================================================


@triton_op(
    "eqt_wigner::_kernel_node_to_edge_wigner_permute",
    mutates_args=("out", "x_edge"),
)
def _kernel_node_to_edge_wigner_permute(
    x: Tensor,
    edge_index: Tensor,
    wigner: Tensor,
    out: Tensor,
    x_edge: Tensor,
) -> None:
    r"""仅封装Triton内核启动，原位写入out和x_edge。

    out为m主序边结果，x_edge为旋转前的端点拼接值，两者形状均为(E,9,2*C)。
    内核启动由此封装承接；缓冲区由外层分配，外围张量与内存操作仍可由torch.compile观察。
    """
    num_edges = edge_index.shape[1]
    sphere_channels = x.shape[2]

    # 将 Wigner 张量展平后传入内核
    wigner_flat = wigner.reshape(num_edges, 81)

    # Grid: (num_edges, channel_blocks)
    num_c_blocks = (sphere_channels + BLOCK_C - 1) // BLOCK_C
    grid = (GRID_E_STRIDE, num_c_blocks)

    wrap_triton(node_to_edge_wigner_permute_kernel)[grid](
        x,
        edge_index,
        wigner_flat,
        out,
        x_edge,
        num_edges,
        sphere_channels,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        edge_index.stride(0),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        x_edge.stride(0),
        x_edge.stride(1),
        x_edge.stride(2),
        BLOCK_C=BLOCK_C,
        GRID_E_STRIDE=GRID_E_STRIDE,
        num_warps=1,
    )


# =============================================================================
# permute_wigner_inv_edge_to_node 的前向内核封装
# =============================================================================


@triton_op(
    "eqt_wigner::_kernel_permute_wigner_inv_edge_to_node",
    mutates_args=("out", "x_l"),
)
def _kernel_permute_wigner_inv_edge_to_node(
    x: Tensor,
    wigner: Tensor,
    out: Tensor,
    x_l: Tensor,
) -> None:
    r"""仅封装Triton内核启动，原位写入out和x_l。

    输入x为m主序；out为传入矩阵作用后的l主序结果，x_l保存作用前的l主序值，
    两者形状均为(E,9,C)。内核启动由此封装承接；缓冲区由外层分配，
    外围张量与内存操作仍可由torch.compile观察。
    """
    E, num_coeffs, C = x.shape
    num_c_blocks = (C + BLOCK_C - 1) // BLOCK_C

    wrap_triton(permute_wigner_inv_edge_to_node_kernel)[(GRID_E_STRIDE, num_c_blocks)](
        x,
        wigner,
        out,
        x_l,
        E,
        C,
        BLOCK_C=BLOCK_C,
        GRID_E_STRIDE=GRID_E_STRIDE,
        num_warps=1,
    )


# =============================================================================
# node_to_edge_wigner_permute 的反向内核封装（bwd_dx）
# =============================================================================


@triton_op(
    "eqt_wigner::_kernel_node_to_edge_wigner_permute_bwd_dx",
    mutates_args=("grad_edge",),
)
def _kernel_node_to_edge_wigner_permute_bwd_dx(
    grad_out: Tensor,
    wigner: Tensor,
    grad_edge: Tensor,
) -> None:
    r"""执行特征伴随：先将m主序梯度还原为l主序，再施加W转置。

    结果原位写入grad_edge，形状为(E,9,2*C)，仍为逐边端点伴随。
    本封装不向节点归约；节点scatter由调用方单独完成。
    """
    num_edges = grad_out.shape[0]
    sphere_channels = grad_out.shape[2] // 2

    assert (sphere_channels & (sphere_channels - 1)) == 0
    assert sphere_channels >= 1

    # Flatten wigner for kernel (wigner already contiguous from escn_md source)
    wigner_flat = wigner.reshape(num_edges, 81)

    grid = (GRID_E_STRIDE,)

    wrap_triton(node_to_edge_wigner_permute_bwd_dx_kernel)[grid](
        grad_out,
        wigner_flat,
        grad_edge,
        num_edges,
        sphere_channels,
        grad_out.stride(0),
        grad_out.stride(1),
        grad_out.stride(2),
        grad_edge.stride(0),
        grad_edge.stride(1),
        grad_edge.stride(2),
        BLOCK_C=sphere_channels,  # Process all channels
        GRID_E_STRIDE=GRID_E_STRIDE,
        num_warps=1,
    )


# =============================================================================
# permute_wigner_inv_edge_to_node 的反向内核封装
# =============================================================================


@triton_op(
    "eqt_wigner::_kernel_permute_wigner_inv_edge_to_node_bwd_dx",
    mutates_args=("grad_x",),
)
def _kernel_permute_wigner_inv_edge_to_node_bwd_dx(
    grad_out: Tensor,
    wigner: Tensor,
    grad_x: Tensor,
) -> None:
    r"""执行特征伴随：先施加W转置，再由l主序恢复m主序。

    结果原位写入grad_x，形状为(E,9,C)。此处仅计算逐边特征伴随。
    """
    E, num_coeffs, C = grad_out.shape
    num_c_blocks = (C + BLOCK_C - 1) // BLOCK_C

    wrap_triton(permute_wigner_inv_edge_to_node_bwd_dx_kernel)[
        (GRID_E_STRIDE, num_c_blocks)
    ](
        grad_out,
        wigner,
        grad_x,
        E,
        C,
        BLOCK_C=BLOCK_C,
        GRID_E_STRIDE=GRID_E_STRIDE,
        num_warps=1,
    )


@triton_op(
    "eqt_wigner::_kernel_permute_wigner_inv_edge_to_node_bwd_dw",
    mutates_args=("grad_wigner_flat",),
)
def _kernel_permute_wigner_inv_edge_to_node_bwd_dw(
    grad_out: Tensor,
    x_l: Tensor,
    grad_wigner_flat: Tensor,
) -> None:
    r"""执行矩阵伴随，对各边计算dy与x_l的逐通道外积归约。

    结果原位写入grad_wigner_flat，形状为(E,81)；仅写入l=0、1、2的
    1乘1、3乘3和5乘5对角块，非对角块由调用方初始化。
    """
    num_edges = grad_out.shape[0]
    sphere_channels = grad_out.shape[2]

    assert sphere_channels & (sphere_channels - 1) == 0
    assert sphere_channels >= 1

    grid = (GRID_E_STRIDE,)

    wrap_triton(permute_wigner_inv_edge_to_node_bwd_dw_kernel)[grid](
        grad_out,
        x_l,
        grad_wigner_flat,
        num_edges,
        sphere_channels,
        GRID_E_STRIDE=GRID_E_STRIDE,
        num_warps=1,
    )
