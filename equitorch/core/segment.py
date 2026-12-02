"""带显式分组索引和空组取值的共享分段归约。"""

from __future__ import annotations
import math
import torch


def destination_indices(edge_index: torch.Tensor) -> torch.Tensor:
    r"""从分组编号或规范边索引读取接收组编号。

    Args:
        edge_index (torch.Tensor): INT32 或 INT64 的 (E,) 或 [src,dst] 形式 (2,E)。

    Returns:
        torch.Tensor: 相同设备的 INT64 编号 (E,)。
    """
    if edge_index.dtype not in (torch.int32, torch.int64):
        raise ValueError("Group indices must be integer tensors")
    if edge_index.ndim == 1:
        return edge_index.to(dtype=torch.long)
    if edge_index.ndim == 2 and edge_index.shape[0] == 2:
        return edge_index[1].to(dtype=torch.long)
    raise ValueError("Group indices must have shape (E,) or (2,E)")


def number_of_groups(index: torch.Tensor, num_nodes):
    r"""解析显式组数或从索引推导组数。

    Args:
        index (torch.Tensor): 一维非负组编号。
        num_nodes (int | None): 显式组数，None 时由最大编号加一推导。

    Returns:
        int | torch.Tensor: 显式组数或推导的标量，空索引推导为零。
    """
    if num_nodes is not None:
        return num_nodes
    return index.max() + 1 if index.numel() else 0


def segment_sum(x: torch.Tensor, index: torch.Tensor, num_nodes) -> torch.Tensor:
    r"""将首轴上的同组值累加。

    $$
     y_i=\sum_{e:t(e)=i}x_e.
    $$

    Args:
        x (torch.Tensor): 值 (E,...)。
        index (torch.Tensor): 相同设备的 INT64 组编号 (E,)。
        num_nodes (int): 输出组数 N，须覆盖所有索引。

    Returns:
        torch.Tensor: 归约值 (N,...)，空组为零，空输入保留梯度连接。
    """
    if x.ndim < 1 or index.ndim != 1 or x.shape[0] != index.shape[0]:
        raise ValueError("Segment sum values and indices have incompatible shapes")
    indices = index.reshape(-1, *([1] * (x.ndim - 1))).expand_as(x)
    output = x.new_zeros((num_nodes, *x.shape[1:]))
    return output.scatter_add(0, indices, x)


def segment_extrema(
    x: torch.Tensor, index: torch.Tensor, num_nodes, *, reduce="amax", empty_value=None
) -> torch.Tensor:
    r"""对组内不变标量通道求极值，并声明空组取值。

    $$
     y_i=\max_{e:t(e)=i}x_e\quad\text{或}\quad
     y_i=\min_{e:t(e)=i}x_e.
    $$

    Args:
        x (torch.Tensor): 不变标量通道 (E,...)。
        index (torch.Tensor): 相同设备的 INT64 接收组编号 (E,)。
        num_nodes (int): 输出组数 N。
        reduce (str): amax 或 amin。
        empty_value (float | None): 空组值，None 对 amax/amin 分别使用负/正无穷。

    Returns:
        torch.Tensor: 标量极值 (N,...)，非空组只使用实际输入元素。
    """
    if reduce not in ("amax", "amin"):
        raise ValueError("Expected amax or amin")
    if x.ndim < 1 or index.ndim != 1 or x.shape[0] != index.shape[0]:
        raise ValueError("Segment extrema shapes differ")
    if empty_value is None:
        empty_value = -math.inf if reduce == "amax" else math.inf
    target = x.new_full((num_nodes, *x.shape[1:]), empty_value)
    indices = index.reshape(-1, *([1] * (x.ndim - 1))).expand_as(x)
    return target.scatter_reduce(0, indices, x, reduce=reduce, include_self=False)


def edge_multiplier(value: torch.Tensor, x: torch.Tensor, dim: int) -> torch.Tensor:
    r"""将标量、逐边或逐通道乘数广播到显式边轴。

    Args:
        value (torch.Tensor): 标量、(E,)、(E,1) 或与 x 可广播的权重。
        x (torch.Tensor): 目标形状张量。
        dim (int): 长度为 E 的边轴，调用方须提供非负合法轴编号。

    Returns:
        torch.Tensor: 与 x 同形状的广播视图。
    """
    if (
        value.ndim == 1
        and value.shape[0] == x.shape[dim]
        or value.ndim == 2
        and value.shape == (x.shape[dim], 1)
    ):
        shape = [1] * x.ndim
        shape[dim] = x.shape[dim]
        value = value.reshape(shape)
    try:
        return torch.broadcast_to(value, x.shape)
    except RuntimeError as error:
        raise ValueError(
            "Edge multiplier cannot broadcast to declared features"
        ) from error
