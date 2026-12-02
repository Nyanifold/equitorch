"""固定图归属下的对称应变几何。"""

import torch

from ..core._indexing import gather_axis


def symmetric_strain(displacement):
    r"""从图级位移矩阵取对称部分。

    Args:
        displacement (torch.Tensor): 图级 (B,3,3) 矩阵。

    Returns:
        torch.Tensor: 同形的对称应变。
    """
    return (displacement + displacement.transpose(-1, -2)) * 0.5


def apply_graph_strain(pos, displacement, batch=None, *, cell=None):
    r"""在同一图应变下对位置与可选晶胞施加右乘位移。

    Args:
        pos (torch.Tensor): 节点位置 (N,3)。
        displacement (torch.Tensor): 图级位移矩阵 (B,3,3)，内部取其对称部分。
        batch (torch.Tensor | None): 节点到图的 int64 (N,) 索引，None 声明单图。
        cell (torch.Tensor | None): 可选逐图晶胞 (B,3,3)，晶格向量按行存放。

    Returns:
        tuple: 形变后的 (pos,cell)，两者均保留实际 AD 连接。
    """
    strain = symmetric_strain(displacement)
    if batch is None:
        shift = torch.sum(pos.reshape(-1, 3, 1) * strain[0], dim=1)
    else:
        shift = torch.bmm(pos.unsqueeze(-2), gather_axis(strain, batch, dim=0)).squeeze(
            -2
        )
    return pos + shift, None if cell is None else cell + torch.bmm(cell, strain)
