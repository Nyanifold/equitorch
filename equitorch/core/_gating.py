r"""按基础副本展开不变实门并复用共享轴选择。

公共Gate准备表示及形状契约，组号计划确定每个存储分量读取的门值。
重复门读取的伴随沿相应共享分量归约。
"""

import torch
from ._indexing import gather_axis


def gate_copy_groups(num_copies, groups):
    r"""验证每个基础副本的连续门组编号。

    Args:
        num_copies (int): 基础副本数。
        groups (typing.Sequence[int] | None): 逐副本非负整数组号。
            None令每个副本使用独立组，显式组号须完整覆盖0至最大编号。

    Returns:
        tuple[int, ...]: 与基础副本数相同长度的门组编号。
    """
    groups = tuple(range(num_copies)) if groups is None else tuple(groups)
    if (
        len(groups) != num_copies
        or any(isinstance(g, bool) or not isinstance(g, int) or g < 0 for g in groups)
        or (groups and set(groups) != set(range(max(groups) + 1)))
    ):
        raise ValueError(
            "gate_groups must assign every copy to contiguous scalar groups"
        )
    return groups


def multiply_by_copy(
    features: torch.Tensor,
    gates: torch.Tensor,
    indices: torch.Tensor,
    *,
    channeled: bool,
    accumulation="wide",
) -> torch.Tensor:
    r"""按存储分量的门组索引展开实标量并相乘。

    Args:
        features (torch.Tensor): 普通(...,D)或显式通道(...,D,C)特征。
        gates (torch.Tensor): 匹配的(...,G)或(...,G,C)不变门值。
        indices (torch.Tensor): 逐存储分量读取的门组索引。
        channeled (bool): 是否具有末尾独立通道轴。
        accumulation (str): 重复门索引的共享读取与反向归约策略。

    Returns:
        torch.Tensor: 与features同形的乘积，门伴随沿共享位置累加。

    Note:
        公共Gate负责前导轴、通道和表示校验，并在调用前应用门激活。
    """
    return features * gather_axis(
        gates, indices, dim=-2 if channeled else -1, accumulation=accumulation
    )
