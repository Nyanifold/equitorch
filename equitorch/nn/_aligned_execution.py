r"""按既有对齐计划执行两端节点读取及逐边逆向矩阵作用。
"""

import torch
from ..core._indexing import gather_axis


def validate_aligned_execution(align, mode):
    r"""在构造阶段核对对齐布局并注册所需执行算子。

    Args:
        align: 具有明确表示、通道和矩阵格式的对齐模块。
        mode (str): torch或triton_l2。

    Raises:
        ValueError: triton_l2的计划不是每阶单副本的L=M=2、显式通道、
            dense矩阵及m_block局部序，或声明通道数不是正的二的幂。

    Note:
        torch路线使用所给通用对齐计划。triton_l2的设备、dtype与端点域
        在实际输入进入执行函数时继续检查。
    """
    if mode not in ("torch", "triton_l2"):
        raise ValueError("aligned_execution must be torch or triton_l2")
    if mode == "torch":
        return
    if (
        not align.feature_layout.channeled
        or align.mmax != 2
        or align.matrix_format != "dense"
        or align.layout.order != "m_block"
    ):
        raise ValueError(
            "triton_l2 requires explicit channels, L=M=2 dense m_block matrices"
        )
    if tuple((mu, ir.l) for mu, ir in align.so3_irreps) != ((1, 0), (1, 1), (1, 2)):
        raise ValueError("triton_l2 requires one base copy for each l=0,1,2")
    if align.num_channels < 1 or align.num_channels & (align.num_channels - 1):
        raise ValueError("triton_l2 backward requires power-of-two channels")
    # 注册发生在构造阶段，而不是第一次编译前向时。
    from ..core import _triton_wigner  # noqa: F401


def _inputs(value, matrix):
    if not value.is_cuda or not matrix.is_cuda or value.device != matrix.device:
        raise ValueError("triton_l2 requires CUDA inputs and matrices on one device")
    if value.dtype not in (torch.float32, torch.float64) or value.dtype != matrix.dtype:
        raise ValueError("triton_l2 declares matching fp32/fp64 inputs and matrices")
    if (
        value.ndim != 3
        or value.shape[1] != 9
        or matrix.ndim != 3
        or matrix.shape[-2:] != (9, 9)
    ):
        raise ValueError("triton_l2 requires (rows,9,C) features and (E,9,9) matrices")


def gather_aligned_pair(align, nodes, edges, matrix, *, execution):
    r"""读取两端节点并按同一局部矩阵对齐。

    Args:
        align: 通道拼接后的SO3ToSO2Aligned计划。
        nodes (torch.Tensor): 节点特征，triton_l2使用(N,9,C)。
        edges (torch.Tensor): 同设备INT32/INT64端点(2,E)，source在前。
        matrix (torch.Tensor): 逐边对齐矩阵，triton_l2使用(E,9,9)。
        execution (str): torch或triton_l2。

    Returns:
        torch.Tensor: 逐边局部端点特征，triton_l2为(E,9,2*C)，
            前C通道为source，后C通道为target。

    Note:
        triton_l2要求匹配FP32/FP64、同一CUDA设备及正二幂通道，
        共享包装负责范围及连续存储要求。梯度沿特征和矩阵同时传播。
    """
    if execution not in ("torch", "triton_l2"):
        raise ValueError("aligned_execution must be torch or triton_l2")
    if (
        edges.shape != (2, matrix.shape[0])
        or edges.dtype not in (torch.int32, torch.int64)
        or edges.device != nodes.device
    ):
        raise ValueError("Aligned gather requires integer (2,E) edges on the node device")
    torch._assert_async(
        ((edges >= 0) & (edges < nodes.shape[0])).all(),
        "Aligned gather node index outside domain",
    )
    if execution == "torch":
        source = gather_axis(nodes, edges[0], dim=0, accumulation="advanced")
        target = gather_axis(nodes, edges[1], dim=0, accumulation="advanced")
        return align(torch.cat((source, target), dim=-1), matrix)
    _inputs(nodes, matrix)
    if nodes.shape[-1] * 2 != align.num_channels:
        raise ValueError(
            "Fused gather channels/edge domain disagrees with the declared layout"
        )
    if nodes.shape[-1] < 1 or nodes.shape[-1] & (nodes.shape[-1] - 1):
        raise ValueError("Fused gather node channels must be a power of two")
    from ..core._triton_wigner import (
        NodeToEdgeWignerPermuteFunction,
    )

    return NodeToEdgeWignerPermuteFunction.apply(
        nodes, edges.contiguous(), matrix.contiguous()
    )[0]


def inverse_aligned_edges(align, features, matrix, *, execution):
    r"""按传入逆向算子将局部系数恢复为逐边全局值。

    Args:
        align: SO2AlignedToSO3计划。
        features (torch.Tensor): 逐边局部值，triton_l2为(E,9,C)。
        matrix (torch.Tensor): 传入的逆向算子，triton_l2为(E,9,9)。
        execution (str): torch或triton_l2。

    Returns:
        torch.Tensor: 逐边全局值，triton_l2为(E,9,C)，
            节点归约由后续scatter组合执行。

    Note:
        矩阵可以已包含包络或缩放，其数值和导数直接参与作用。
    """
    if execution not in ("torch", "triton_l2"):
        raise ValueError("aligned_execution must be torch or triton_l2")
    if execution == "torch":
        return align(features, matrix)
    _inputs(features, matrix)
    if features.shape != (matrix.shape[0], 9, align.num_channels):
        raise ValueError(
            "Fused inverse channels/edge domain disagrees with the declared layout"
        )
    from ..core._triton_wigner import (
        PermuteWignerInvEdgeToNodeFunction,
    )

    return PermuteWignerInvEdgeToNodeFunction.apply(
        features.contiguous(), matrix.contiguous()
    )[0]
