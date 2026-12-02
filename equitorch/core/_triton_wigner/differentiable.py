r"""同一L=2块作用的连续VJP及JVP。

导数图使用原始特征与矩阵求值，保留矩阵和特征的混合项。
固定置换与端点索引沿相同计划应用，端点伴随通过共享分组求和回到节点。
"""

import torch

from ..segment import segment_sum
from .constants import M_TO_L_GATHER_IDX


def _blocks():
    return ((0, 1), (1, 4), (4, 9))


def _outer(left, right):
    result = left.new_zeros((left.shape[0], 9, 9))
    for start, stop in _blocks():
        result[:, start:stop, start:stop] = torch.bmm(
            left[:, start:stop], right[:, start:stop].transpose(1, 2)
        )
    return result


def _transpose_action(matrix, gradient):
    return torch.cat(
        [
            torch.bmm(matrix[:, a:b, a:b].transpose(1, 2), gradient[:, a:b])
            for a, b in _blocks()
        ],
        dim=1,
    )


def gather_vjp(nodes, edges, matrix, gradient):
    r"""计算融合端点读取对节点及矩阵的伴随。

    Args:
        nodes (torch.Tensor): 原始节点特征(N,9,C)。
        edges (torch.Tensor): 固定两端索引(2,E)。
        matrix (torch.Tensor): 原始矩阵(E,9,9)。
        gradient (torch.Tensor): m_block输出伴随(E,9,2*C)。

    Returns:
        tuple[torch.Tensor, torch.Tensor]: 节点伴随(N,9,C)和矩阵伴随(E,9,9)，
            后者仅各角动量对角块具有贡献。
    """
    grad_l = gradient[:, M_TO_L_GATHER_IDX]
    gathered = torch.cat((nodes[edges[0]], nodes[edges[1]]), dim=-1)
    grad_edge = _transpose_action(matrix, grad_l)
    C = nodes.shape[-1]
    grad_nodes = segment_sum(
        torch.cat((grad_edge[:, :, :C], grad_edge[:, :, C:]), dim=0),
        edges.flatten(),
        nodes.shape[0],
    )
    return grad_nodes, _outer(grad_l, gathered)


def inverse_vjp(features, matrix, gradient):
    r"""计算逐边逆向作用对局部值和矩阵的伴随。

    Args:
        features (torch.Tensor): 原始m_block局部系数(E,9,C)。
        matrix (torch.Tensor): 传入逆向算子(E,9,9)。
        gradient (torch.Tensor): l_major全局输出伴随(E,9,C)。

    Returns:
        tuple[torch.Tensor, torch.Tensor]: 原始局部布局伴随及分块矩阵伴随。
    """
    local_l = features[:, M_TO_L_GATHER_IDX]
    grad_l = _transpose_action(matrix, gradient)
    # Inverse of M_TO_L_GATHER_IDX, also the declared full L->M plan.
    grad_m = grad_l[:, [0, 2, 6, 3, 7, 1, 5, 8, 4]]
    return grad_m, _outer(gradient, local_l)


def block_action(matrix, features):
    r"""逐角动量应用1×1、3×3、5×5矩阵块。

    Args:
        matrix (torch.Tensor): 逐边矩阵(E,9,9)。
        features (torch.Tensor): l_major逐边系数(E,9,C)。

    Returns:
        torch.Tensor: 同形l_major结果，矩阵块外元素不参与所声明作用。
    """
    return torch.cat(
        [torch.bmm(matrix[:, a:b, a:b], features[:, a:b]) for a, b in _blocks()], dim=1
    )


def gather_jvp(nodes, edges, matrix, tangent_nodes, tangent_matrix):
    r"""计算端点读取中节点与矩阵切向量的共同贡献。

    Args:
        nodes: 原始节点值(N,9,C)。
        edges: 固定端点(2,E)。
        matrix: 原始矩阵(E,9,9)。
        tangent_nodes: 可选节点切向量，同nodes形状。
        tangent_matrix: 可选矩阵切向量，同matrix形状。

    Returns:
        torch.Tensor: m_block输出切向量(E,9,2*C)，包含两个连续输入的贡献。
    """
    gathered = torch.cat((nodes[edges[0]], nodes[edges[1]]), dim=-1)
    result = torch.zeros_like(gathered)
    if tangent_nodes is not None:
        tangent = torch.cat((tangent_nodes[edges[0]], tangent_nodes[edges[1]]), dim=-1)
        result = result + block_action(matrix, tangent)
    if tangent_matrix is not None:
        result = result + block_action(tangent_matrix, gathered)
    return result[:, [0, 2, 6, 3, 7, 1, 5, 8, 4]]


def inverse_jvp(features, matrix, tangent_features, tangent_matrix):
    r"""计算逐边逆向作用对局部值及矩阵的JVP。

    Args:
        features: 原始m_block局部值(E,9,C)。
        matrix: 传入的逆向算子(E,9,9)。
        tangent_features: 可选局部值切向量，同features形状。
        tangent_matrix: 可选矩阵切向量，同matrix形状。

    Returns:
        torch.Tensor: l_major输出切向量(E,9,C)。
    """
    result = torch.zeros_like(features)
    if tangent_features is not None:
        result = result + block_action(matrix, tangent_features[:, M_TO_L_GATHER_IDX])
    if tangent_matrix is not None:
        result = result + block_action(tangent_matrix, features[:, M_TO_L_GATHER_IDX])
    return result
