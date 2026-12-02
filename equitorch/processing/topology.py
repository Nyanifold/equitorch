"""离散图域、原子对及有向边行匹配。"""

import torch


def validate_edge_domain(edge_index, batch, shifts=None):
    """校验同图端点及对应周期镜像。

    Args:
        edge_index (torch.Tensor): 同设备 int64 (2,E) 端点。
        batch (torch.Tensor): 每个节点所属的图 (N,)。
        shifts (torch.Tensor | None): 可选整数值晶格平移 (E,3)，缺省视为零。

    Raises:
        ValueError: 端点、周期平移或图归属无效。零平移自环属于 onsite 域。
    """
    if (
        edge_index.ndim != 2
        or edge_index.shape[0] != 2
        or edge_index.dtype != torch.long
        or edge_index.device != batch.device
    ):
        raise ValueError("Graph indices and shifts have inconsistent domains")
    if ((edge_index < 0) | (edge_index >= batch.numel())).any():
        raise ValueError("Graph indices are outside their domain")
    src, dst = edge_index
    if not torch.equal(batch[src], batch[dst]):
        raise ValueError("Edges cannot cross graph ownership")
    onsite = src == dst
    if shifts is not None:
        if shifts.shape != (edge_index.shape[1], 3) or shifts.device != batch.device:
            raise ValueError("Graph indices and shifts have inconsistent domains")
        if (
            shifts.dtype == torch.bool
            or shifts.is_complex()
            or not torch.isfinite(shifts).all()
            or (shifts.is_floating_point() and not torch.equal(shifts, shifts.round()))
        ):
            raise ValueError(
                "Hamiltonian unit shifts must have integer lattice coordinates"
            )
        onsite = onsite & (shifts == 0).all(-1)
    if onsite.any():
        raise ValueError("Zero-shift onsite pairs belong to the onsite domain")


def molecular_pairs(batch):
    """枚举同图的全部有向非对角端点，按发送端再接收端编号。

    Args:
        batch (torch.Tensor): 每节点的图归属 (N,)。

    Returns:
        torch.Tensor: 同设备的 int64 (2,P) 端点，第一行为发送端。
    """
    if batch.ndim != 1 or batch.dtype != torch.long:
        raise ValueError("Molecular pairs require one int64 graph id per node")
    nodes = torch.arange(batch.numel(), device=batch.device)
    src, dst = torch.meshgrid(nodes, nodes, indexing="ij")
    keep = (src != dst) & (batch[src] == batch[dst])
    return torch.stack((src[keep], dst[keep]))


def _edge_keys(index, shifts):
    if index.ndim != 2 or index.shape[0] != 2 or index.dtype != torch.long:
        raise ValueError("Edge matching requires int64 endpoints (2,E)")
    endpoints = index.T.cpu().tolist()
    if shifts is None:
        return [(src, dst, 0, 0, 0) for src, dst in endpoints]
    if shifts.shape != (index.shape[1], 3) or shifts.device != index.device:
        raise ValueError("Edge matching requires one lattice translation per row")
    return [
        (src, dst, *shift)
        for (src, dst), shift in zip(endpoints, shifts.cpu().tolist(), strict=True)
    ]


def match_edge_rows(
    reference, query, *, reference_shifts=None, query_shifts=None, reverse=False
):
    """由端点和晶格平移将查询边映射到另一边域。

    Args:
        reference (torch.Tensor): 待查找的端点 (2,E)，边身份必须唯一。
        query (torch.Tensor): 待匹配的端点 (2,P)，与 reference 同设备。
        reference_shifts (torch.Tensor | None): 可选整数值晶格平移 (E,3)，缺省为零。
        query_shifts (torch.Tensor | None): 可选整数值晶格平移 (P,3)，缺省为零。
        reverse (bool): 是否同时交换查询端点并反转其晶格平移。

    Returns:
        torch.Tensor: int64 (P,) 行索引。缺失匹配时抛出 ValueError。
    """
    if reference.device != query.device:
        raise ValueError("Edge domains must use the same device")
    keys = _edge_keys(reference, reference_shifts)
    lookup = {key: row for row, key in enumerate(keys)}
    if len(lookup) != len(keys):
        raise ValueError("Duplicate edges with the same periodic shift")
    requested = (
        keys
        if reference is query and reference_shifts is query_shifts
        else _edge_keys(query, query_shifts)
    )
    if reverse:
        requested = [(t, s, -x, -y, -z) for s, t, x, y, z in requested]
    try:
        rows = [lookup[key] for key in requested]
    except KeyError as error:
        mode = "reverse periodic edge" if reverse else "edge"
        raise ValueError(f"Missing matching {mode}: {error.args[0]}") from error
    return query.new_tensor(rows)


def reverse_edge_rows(edge_index, shifts=None):
    """为每条边计算其反向行号，同时反转端点和周期平移。

    Args:
        edge_index (torch.Tensor): 有向端点 (2,E)，边身份必须唯一。
        shifts (torch.Tensor | None): 可选整数值平移 (E,3)，缺省为零。

    Returns:
        torch.Tensor: 同设备的 int64 (E,) 反向索引。
    """
    return match_edge_rows(
        edge_index,
        edge_index,
        reference_shifts=shifts,
        query_shifts=shifts,
        reverse=True,
    )


def contiguous_batch(num_nodes, *, device, batch=None, ptr=None):
    """准备按图连续的非空批次，返回同设备 int64 `(batch, ptr)`。"""
    device = torch.device(device)
    if num_nodes < 1:
        raise ValueError("Molecular batches require at least one node")
    if batch is None:
        batch = torch.zeros(num_nodes, dtype=torch.long, device=device)
    if (
        batch.shape != (num_nodes,)
        or batch.dtype != torch.long
        or batch.device != device
    ):
        raise ValueError("Molecular batch requires same-device int64 graph ids (N,)")
    cpu_batch = batch.detach().cpu()
    if ptr is None:
        if (cpu_batch < 0).any() or (cpu_batch >= num_nodes).any():
            raise ValueError("Molecular graph ids are outside the node domain")
        counts = torch.bincount(cpu_batch)
        ptr = torch.cat((counts.new_zeros(1), counts.cumsum(0))).to(device)
    if ptr.dtype != torch.long or ptr.device != device:
        raise ValueError("Molecular ptr requires same-device int64 graph boundaries")
    cpu_ptr = ptr.detach().cpu()
    if (
        cpu_ptr.ndim != 1
        or cpu_ptr.numel() < 2
        or cpu_ptr[0] != 0
        or cpu_ptr[-1] != num_nodes
        or (cpu_ptr[1:] <= cpu_ptr[:-1]).any()
    ):
        raise ValueError("Molecular ptr requires contiguous nonempty graph segments")
    sizes = cpu_ptr[1:] - cpu_ptr[:-1]
    expected = torch.repeat_interleave(torch.arange(sizes.numel(), device="cpu"), sizes)
    if not torch.equal(cpu_batch, expected):
        raise ValueError("Molecular batch and ptr describe different graph domains")
    return batch, ptr
