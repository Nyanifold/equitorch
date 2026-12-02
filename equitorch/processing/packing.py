"""变长块张量的裁剪、拼接、打包与标签拆解。

支持以 `[B, ...]` 同型填充张量为计算态、以总长 `sum_i nnz_i` 的一维
`packed` 视图或按图重排整矩阵为紧致态的双向映射。
"""

from __future__ import annotations

import torch


def _normalize_axis_masks(
    shape: tuple[int, ...],
    batch_size: int,
    *,
    device: torch.device,
    prefix_lengths: torch.Tensor | None = None,
    axis_masks: torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor] | None = None,
    full_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """将 5 种有效元素声明规范化为 `bool[B, *shape]` 同型遮罩。"""
    mask = torch.ones((batch_size, *shape), dtype=torch.bool, device=device)

    if prefix_lengths is not None:
        lengths = torch.as_tensor(prefix_lengths, dtype=torch.long, device=device)
        if len(shape) == 1:
            if lengths.shape != (batch_size,):
                raise ValueError(
                    f"1D prefix_lengths must have shape ({batch_size},), got {tuple(lengths.shape)}"
                )
            lengths = lengths.unsqueeze(-1)
        elif lengths.shape != (batch_size, len(shape)):
            raise ValueError(
                f"prefix_lengths must have shape ({batch_size}, {len(shape)}), got {tuple(lengths.shape)}"
            )
        for axis, width in enumerate(shape):
            k = lengths[:, axis]
            if bool(((k < 0) | (k > width)).any()):
                raise ValueError(f"prefix_lengths on axis {axis} out of range [0, {width}]")
            idx = torch.arange(width, device=device)
            axis_m = idx.unsqueeze(0) < k.unsqueeze(1)
            view_shape = [batch_size] + [width if j == axis else 1 for j in range(len(shape))]
            mask = mask & axis_m.reshape(view_shape)

    if axis_masks is not None:
        if isinstance(axis_masks, torch.Tensor):
            masks_seq = (axis_masks,)
        else:
            masks_seq = tuple(axis_masks)
        if len(masks_seq) != len(shape):
            raise ValueError(
                f"Expected {len(shape)} axis masks, got {len(masks_seq)}"
            )
        for axis, (width, am) in enumerate(zip(shape, masks_seq)):
            am_t = torch.as_tensor(am, dtype=torch.bool, device=device)
            if am_t.shape != (batch_size, width):
                raise ValueError(
                    f"axis_masks[{axis}] must have shape ({batch_size}, {width}), got {tuple(am_t.shape)}"
                )
            view_shape = [batch_size] + [width if j == axis else 1 for j in range(len(shape))]
            mask = mask & am_t.reshape(view_shape)

    if full_mask is not None:
        fm = torch.as_tensor(full_mask, dtype=torch.bool, device=device)
        if fm.shape != (batch_size, *shape):
            raise ValueError(
                f"full_mask must have shape {(batch_size, *shape)}, got {tuple(fm.shape)}"
            )
        mask = mask & fm

    return mask


def block_tensor_indices(
    batch_size: int,
    block_shape: tuple[int, ...] | int,
    *,
    device: torch.device | str = "cpu",
    ptr: torch.Tensor | None = None,
    prefix_lengths: torch.Tensor | None = None,
    axis_masks: torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor] | None = None,
    full_mask: torch.Tensor | None = None,
    layout: str = "packed",
) -> dict[str, torch.Tensor | tuple[int, ...] | str | bool]:
    """为同型 `[B, *block_shape]` 张量构造 `packed` 或 `padded` 裁剪拼接索引。

    支持 5 种有效元素生成方式：1D 前缀 `int[B]`、1D 遮罩 `bool[B, d]`、
    多维逐轴前缀 `int[B, r]`、多维逐轴遮罩外积 `(bool[B, d_0], ...)`、
    以及全维度同型遮罩 `bool[B, *block_shape]`。

    Args:
        batch_size (int): batch 样本数 `B`。
        block_shape (tuple[int, ...] | int): 局部同型张量形状 `...`。
        device (torch.device | str): 索引张量所在设备。
        ptr (torch.Tensor | None): 可选批边界 `(G+1,)`；`layout="padded"` 时用于按样本分组。
        prefix_lengths: 方式 1/3 的前缀长度声明。
        axis_masks: 方式 2/4 的逐轴布尔遮罩。
        full_mask: 方式 5 的全维度同型布尔遮罩。
        layout (str): `"packed"`（总长 `sum_i nnz_i` 一维摊平向量）或 `"padded"`。

    Returns:
        dict: 包含 `gather_index`、`valid_mask`、`nnz`、`offsets`、`block_shape`、
            `batch_size`、`is_full`、`layout`（以及 `ptr`）的索引字典。
    """
    if isinstance(block_shape, int):
        shape = (block_shape,)
    else:
        shape = tuple(int(s) for s in block_shape)
    if not shape or any(s < 1 for s in shape):
        raise ValueError("block_shape must contain positive integers")
    if layout not in ("packed", "padded"):
        raise ValueError(f"Unsupported block_tensor_indices layout: {layout}")

    dev = torch.device(device)
    valid_mask = _normalize_axis_masks(
        shape,
        batch_size,
        device=dev,
        prefix_lengths=prefix_lengths,
        axis_masks=axis_masks,
        full_mask=full_mask,
    )
    flat_mask = valid_mask.reshape(batch_size, -1)
    nnz = flat_mask.sum(dim=-1, dtype=torch.long)
    offsets = torch.cat((nnz.new_zeros(1), nnz.cumsum(0)))
    gather_index = torch.nonzero(valid_mask.reshape(-1), as_tuple=False).flatten()
    is_full = bool(valid_mask.all().item())
    result: dict[str, torch.Tensor | tuple[int, ...] | str | bool] = {
        "layout": layout,
        "batch_size": batch_size,
        "block_shape": shape,
        "valid_mask": valid_mask,
        "nnz": nnz,
        "offsets": offsets,
        "gather_index": gather_index,
        "is_full": is_full,
    }
    if ptr is not None:
        result["ptr"] = ptr.to(device=dev, dtype=torch.long)
    return result


def pack_block_tensor(
    blocks: torch.Tensor,
    indices: dict[str, torch.Tensor | tuple[int, ...] | str | bool],
) -> torch.Tensor:
    """将规则同型张量 `[B, *block_shape]` 裁剪并拼接为 `packed` 一维向量。

    当所有样本满宽无裁剪且输入连续时，走零拷贝 `reshape(-1)` 快速路径。
    """
    batch_size = int(indices["batch_size"])  # type: ignore[arg-type]
    shape = tuple(indices["block_shape"])  # type: ignore[arg-type]
    if blocks.shape != (batch_size, *shape):
        raise ValueError(
            f"Expected blocks of shape {(batch_size, *shape)}, got {tuple(blocks.shape)}"
        )
    if indices["layout"] == "packed":
        if bool(indices["is_full"]):
            return blocks.reshape(-1)
        gather_index = indices["gather_index"]
        assert isinstance(gather_index, torch.Tensor)
        return blocks.reshape(-1).index_select(0, gather_index)
    # padded layout: return masked blocks
    valid_mask = indices["valid_mask"]
    assert isinstance(valid_mask, torch.Tensor)
    return blocks * valid_mask.to(dtype=blocks.dtype)


def unpack_block_tensor(
    compact: torch.Tensor,
    indices: dict[str, torch.Tensor | tuple[int, ...] | str | bool],
) -> tuple[torch.Tensor, torch.Tensor]:
    """将紧致 `packed` 向量逆向散射回规则 `[B, *block_shape]`，并附带 `valid_mask`。"""
    batch_size = int(indices["batch_size"])  # type: ignore[arg-type]
    shape = tuple(indices["block_shape"])  # type: ignore[arg-type]
    valid_mask = indices["valid_mask"]
    assert isinstance(valid_mask, torch.Tensor)
    if indices["layout"] == "padded":
        if compact.shape != (batch_size, *shape):
            raise ValueError(
                f"Expected padded tensor {(batch_size, *shape)}, got {tuple(compact.shape)}"
            )
        return compact * valid_mask.to(dtype=compact.dtype), valid_mask

    gather_index = indices["gather_index"]
    assert isinstance(gather_index, torch.Tensor)
    if compact.shape != (gather_index.numel(),):
        raise ValueError(
            f"Expected packed vector of length {gather_index.numel()}, got {tuple(compact.shape)}"
        )
    if bool(indices["is_full"]):
        return compact.reshape(batch_size, *shape), valid_mask
    out = compact.new_zeros((batch_size, *shape)).reshape(-1)
    out = out.scatter(0, gather_index, compact)
    return out.reshape(batch_size, *shape), valid_mask


def _resolve_node_slots(
    num_nodes: int,
    block_width: int,
    *,
    node_slots=None,
    node_mask: torch.Tensor | None = None,
    prefix_lengths: torch.Tensor | None = None,
) -> list[tuple[int, ...]]:
    """将节点槽位、节点布尔遮罩或前缀长度统一解析为每节点有效槽号序列。"""
    if node_slots is not None:
        slots_list = [tuple(int(s) for s in row) for row in node_slots]
        if len(slots_list) != num_nodes:
            raise ValueError("node_slots length must match num_nodes")
        if any(
            not row or len(set(row)) != len(row) or any(not 0 <= s < block_width for s in row)
            for row in slots_list
        ):
            raise ValueError("Each node requires distinct in-range slots")
        return slots_list
    if node_mask is not None:
        m = torch.as_tensor(node_mask, dtype=torch.bool)
        if m.shape != (num_nodes, block_width):
            raise ValueError(
                f"node_mask must have shape ({num_nodes}, {block_width}), got {tuple(m.shape)}"
            )
        return [
            tuple(torch.nonzero(m[i], as_tuple=False).flatten().cpu().tolist())
            for i in range(num_nodes)
        ]
    if prefix_lengths is not None:
        k = torch.as_tensor(prefix_lengths, dtype=torch.long)
        if k.shape != (num_nodes,):
            raise ValueError(
                f"prefix_lengths must have shape ({num_nodes},), got {tuple(k.shape)}"
            )
        if bool(((k < 1) | (k > block_width)).any()):
            raise ValueError(f"prefix_lengths must be in [1, {block_width}]")
        return [tuple(range(int(v))) for v in k.detach().cpu().tolist()]
    return [tuple(range(block_width)) for _ in range(num_nodes)]


def pair_matrix_indices(
    pair_index: torch.Tensor,
    ptr: torch.Tensor,
    *,
    block_width: int,
    node_slots=None,
    node_mask: torch.Tensor | None = None,
    prefix_lengths: torch.Tensor | None = None,
    layout: str = "stack",
) -> dict[str, object]:
    """为无自环 `offsite (E, d, d)` 与 `onsite (N, d, d)` 构造联合裁剪拼接索引。

    支持 `layout="stack"`（等维批 `(G, D, D)`）、`"flat"`（异构图首尾拼接）、
    `"padded"`（补零 `(G, D_max, D_max)`）及 `"packed"`（逐块 `(N+E)` 变长拼接）。
    """
    if layout not in ("stack", "flat", "padded", "packed"):
        raise ValueError(f"Unsupported pair_matrix layout: {layout}")
    boundaries = ptr.detach().cpu().tolist()
    num_nodes = boundaries[-1]
    if block_width < 1:
        raise ValueError("block_width must be positive")
    slots_list = _resolve_node_slots(
        num_nodes,
        block_width,
        node_slots=node_slots,
        node_mask=node_mask,
        prefix_lengths=prefix_lengths,
    )
    sizes = [
        sum(len(slots_list[node]) for node in range(first, last))
        for first, last in zip(boundaries[:-1], boundaries[1:])
    ]
    dev = pair_index.device

    if layout == "packed":
        slot_mask = torch.zeros((num_nodes, block_width), dtype=torch.bool, device=dev)
        for i, row in enumerate(slots_list):
            if row:
                slot_mask[i, list(row)] = True
        src, dst = pair_index[0], pair_index[1]
        row_mask = torch.cat((slot_mask, slot_mask[dst]), dim=0)
        col_mask = torch.cat((slot_mask, slot_mask[src]), dim=0)
        return block_tensor_indices(
            num_nodes + pair_index.shape[1],
            (block_width, block_width),
            device=dev,
            ptr=ptr,
            axis_masks=(row_mask, col_mask),
            layout="packed",
        )

    if layout == "stack" and len(set(sizes)) != 1:
        raise ValueError(
            f"layout='stack' requires equal per-graph matrix sizes, got {sizes}; use 'flat' or 'padded'"
        )

    src, dst = pair_index.cpu()
    blocks = torch.full((num_nodes, num_nodes), -1, dtype=torch.long, device="cpu")
    nodes = torch.arange(num_nodes, device="cpu")
    blocks[nodes, nodes] = nodes
    blocks[dst, src] = num_nodes + torch.arange(src.numel(), device="cpu")

    per_graph_indices = []
    for first, last in zip(boundaries[:-1], boundaries[1:]):
        owners, slots = [], []
        for node in range(first, last):
            owners.extend([node] * len(slots_list[node]))
            slots.extend(slots_list[node])
        owner = torch.tensor(owners, dtype=torch.long, device="cpu")
        slot = torch.tensor(slots, dtype=torch.long, device="cpu")
        selected = blocks[owner[:, None], owner[None, :]]
        if (selected < 0).any():
            raise ValueError("Hamiltonian pairs must cover every off-diagonal block")
        per_graph_indices.append(
            (selected * block_width**2 + slot[:, None] * block_width + slot[None, :]).to(dev)
        )

    num_graphs = len(sizes)
    if layout == "stack":
        d_mol = sizes[0]
        gather_index = torch.stack(per_graph_indices).flatten()
        return {
            "layout": "stack",
            "gather_index": gather_index,
            "matrix_shape": (num_graphs, d_mol, d_mol),
            "graph_sizes": tuple(sizes),
            "num_nodes": num_nodes,
            "num_edges": int(pair_index.shape[1]),
            "block_width": block_width,
        }
    if layout == "flat":
        flat_parts = [idx.flatten() for idx in per_graph_indices]
        gather_index = torch.cat(flat_parts) if flat_parts else pair_index.new_empty(0)
        graph_numels = torch.tensor([s * s for s in sizes], dtype=torch.long, device=dev)
        graph_offsets = torch.cat((graph_numels.new_zeros(1), graph_numels.cumsum(0)))
        return {
            "layout": "flat",
            "gather_index": gather_index,
            "graph_sizes": tuple(sizes),
            "graph_offsets": graph_offsets,
            "num_nodes": num_nodes,
            "num_edges": int(pair_index.shape[1]),
            "block_width": block_width,
        }
    # layout == "padded"
    d_max = max(sizes)
    target_indices = []
    gather_parts = []
    valid_mask = torch.zeros((num_graphs, d_max, d_max), dtype=torch.bool, device=dev)
    for g, (s, idx) in enumerate(zip(sizes, per_graph_indices)):
        valid_mask[g, :s, :s] = True
        gather_parts.append(idx.flatten())
        r = torch.arange(s, device=dev)
        c = torch.arange(s, device=dev)
        target_indices.append(
            (g * d_max * d_max + r[:, None] * d_max + c[None, :]).flatten()
        )
    return {
        "layout": "padded",
        "gather_index": torch.cat(gather_parts) if gather_parts else pair_index.new_empty(0),
        "target_index": torch.cat(target_indices) if target_indices else pair_index.new_empty(0),
        "valid_mask": valid_mask,
        "matrix_shape": (num_graphs, d_max, d_max),
        "graph_sizes": tuple(sizes),
        "num_nodes": num_nodes,
        "num_edges": int(pair_index.shape[1]),
        "block_width": block_width,
    }


def pack_pair_matrix(
    onsite: torch.Tensor,
    offsite: torch.Tensor,
    pair_index: torch.Tensor,
    ptr: torch.Tensor,
    *,
    node_slots=None,
    node_mask: torch.Tensor | None = None,
    prefix_lengths: torch.Tensor | None = None,
    layout: str = "stack",
    indices: dict[str, object] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """将 `onsite (N, d, d)` 与无自环 `offsite (E, d, d)` 联合裁剪并拼接。

    Args:
        onsite (torch.Tensor): 节点对角块 `(N, d, d)`。
        offsite (torch.Tensor): 无自环有向边块 `(E, d, d)`。
        pair_index (torch.Tensor): 有向 pair `(2, E)`，`[src, dst]`。
        ptr (torch.Tensor): 连续分子边界 `(G+1,)`。
        node_slots (typing.Sequence[typing.Sequence[int]] | None): 每节点有效槽位序列。
        node_mask (torch.Tensor | None): 节点布尔掩码 `bool[N, d]`。
        prefix_lengths (torch.Tensor | None): 节点前缀长度 `int[N]`。
        layout (str): `"stack"`、`"flat"`、`"padded"` 或 `"packed"`。
        indices (dict | None): 可选预计算的 `pair_matrix_indices` 字典。

    Returns:
        `layout="padded"` 返回 `(matrix, valid_mask)`，其余返回拼接张量。
    """
    if onsite.ndim != 3 or offsite.ndim != 3 or onsite.shape[1:] != offsite.shape[1:]:
        raise ValueError("onsite and offsite must be (N, d, d) and (E, d, d)")
    if onsite.shape[1] != onsite.shape[2]:
        raise ValueError("onsite blocks must be square (N, d, d)")
    block_width = onsite.shape[1]
    plan = (
        indices
        if indices is not None
        else pair_matrix_indices(
            pair_index,
            ptr,
            block_width=block_width,
            node_slots=node_slots,
            node_mask=node_mask,
            prefix_lengths=prefix_lengths,
            layout=layout,
        )
    )
    pool = torch.cat((onsite, offsite), dim=0)
    if plan["layout"] == "packed":
        return pack_block_tensor(pool, plan)  # type: ignore[arg-type]
    gather_index = plan["gather_index"]
    assert isinstance(gather_index, torch.Tensor)
    gathered = pool.reshape(-1).index_select(0, gather_index)
    if plan["layout"] == "stack":
        return gathered.reshape(plan["matrix_shape"])  # type: ignore[arg-type]
    if plan["layout"] == "flat":
        return gathered
    # padded
    target_index = plan["target_index"]
    valid_mask = plan["valid_mask"]
    assert isinstance(target_index, torch.Tensor) and isinstance(valid_mask, torch.Tensor)
    out = pool.new_zeros(plan["matrix_shape"]).reshape(-1)  # type: ignore[arg-type]
    out = out.scatter(0, target_index, gathered)
    return out.reshape(plan["matrix_shape"]), valid_mask  # type: ignore[arg-type]


def unpack_pair_matrix(
    compact: torch.Tensor,
    pair_index: torch.Tensor,
    ptr: torch.Tensor,
    *,
    block_width: int,
    node_slots=None,
    node_mask: torch.Tensor | None = None,
    prefix_lengths: torch.Tensor | None = None,
    layout: str = "stack",
    indices: dict[str, object] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """将紧致整矩阵或 `packed` 标签逆向拆解为 `(onsite, offsite, onsite_mask, offsite_mask)`。"""
    plan = (
        indices
        if indices is not None
        else pair_matrix_indices(
            pair_index,
            ptr,
            block_width=block_width,
            node_slots=node_slots,
            node_mask=node_mask,
            prefix_lengths=prefix_lengths,
            layout=layout,
        )
    )
    num_nodes = int(ptr[-1].item())
    num_edges = int(pair_index.shape[1])
    if plan["layout"] == "packed":
        pool, valid_mask = unpack_block_tensor(compact, plan)  # type: ignore[arg-type]
        assert isinstance(valid_mask, torch.Tensor)
        return (
            pool[:num_nodes],
            pool[num_nodes:],
            valid_mask[:num_nodes],
            valid_mask[num_nodes:],
        )

    gather_index = plan["gather_index"]
    assert isinstance(gather_index, torch.Tensor)
    if plan["layout"] == "stack":
        values = compact.reshape(-1)
    elif plan["layout"] == "flat":
        values = compact
    else:
        target_index = plan["target_index"]
        assert isinstance(target_index, torch.Tensor)
        values = compact.reshape(-1).index_select(0, target_index)

    if values.shape != (gather_index.numel(),):
        raise ValueError(
            f"Compact matrix size {values.numel()} does not match expected {gather_index.numel()}"
        )
    pool_flat = compact.new_zeros((num_nodes + num_edges, block_width, block_width)).reshape(-1)
    pool_flat = pool_flat.scatter(0, gather_index, values)
    mask_flat = torch.zeros_like(pool_flat, dtype=torch.bool)
    mask_flat.scatter_(0, gather_index, True)
    pool = pool_flat.reshape(num_nodes + num_edges, block_width, block_width)
    mask = mask_flat.reshape(num_nodes + num_edges, block_width, block_width)
    return pool[:num_nodes], pool[num_nodes:], mask[:num_nodes], mask[num_nodes:]


def spin_matrix_to_irreps(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    r"""将自旋展开矩阵 `(..., 2*O_L, 2*O_R)` 精确正交投影为实数 `0⊕1` 系数 `(real, imag)`。

    使用与 `equitorch` 实向量顺序 `(y, z, x)` 对齐的 Pauli 算子基
    $\{I, \sigma_y, \sigma_z, \sigma_x\}$，按
    $T_q = \frac{1}{2}\operatorname{Tr}(H\,\sigma_q)$ 分解：

    - `q=0` ($I$): $\frac{1}{2}(H_{\uparrow\uparrow} + H_{\downarrow\downarrow})$
    - `q=1` ($\sigma_y$): $\frac{i}{2}(H_{\uparrow\downarrow} - H_{\downarrow\uparrow})$
    - `q=2` ($\sigma_z$): $\frac{1}{2}(H_{\uparrow\uparrow} - H_{\downarrow\downarrow})$
    - `q=3` ($\sigma_x$): $\frac{1}{2}(H_{\uparrow\downarrow} + H_{\downarrow\uparrow})$

    Args:
        matrix (torch.Tensor): 实数或复数自旋块矩阵 `(..., 2*O_L, 2*O_R)`，每个轨道按 `[↑, ↓]` 交错排列。

    Returns:
        tuple[torch.Tensor, torch.Tensor]: 实部与虚部张量 `(real, imag)`，形状均为 `(..., O_L, O_R, 4)`。

    Note:
        在 $O(3)$ 空间反演下，自旋算符 $\mathbf{S}\sim\boldsymbol{\sigma}$ 为轴矢量，
        且两自旋指标均来自同种费米子态（反演相因子相互抵消 $|\eta_P|^2=1$），
        故该 `0⊕1` 分解在 $O(3)$ 下严格对应 **`0e + 1e`**（真标量 + 赝矢量），
        与轨道耦合后可产生 `0o`、`1e`、`2o` 等非自然宇称块。
    """
    if matrix.ndim < 2 or matrix.shape[-2] % 2 != 0 or matrix.shape[-1] % 2 != 0:
        raise ValueError(
            f"Expected even-sized spin matrix (..., 2*O_L, 2*O_R), got {tuple(matrix.shape)}"
        )
    o_row = matrix.shape[-2] // 2
    o_col = matrix.shape[-1] // 2
    blocks = matrix.reshape(*matrix.shape[:-2], o_row, 2, o_col, 2)
    h_uu = blocks[..., 0, :, 0]
    h_ud = blocks[..., 0, :, 1]
    h_du = blocks[..., 1, :, 0]
    h_dd = blocks[..., 1, :, 1]

    t0 = 0.5 * (h_uu + h_dd)
    ty = 0.5j * (h_ud - h_du)
    tz = 0.5 * (h_uu - h_dd)
    tx = 0.5 * (h_ud + h_du)
    coeff = torch.stack((t0, ty, tz, tx), dim=-1)
    return coeff.real, coeff.imag


def irreps_to_spin_matrix(
    real: torch.Tensor, imag: torch.Tensor | None = None
) -> torch.Tensor:
    r"""由 `0⊕1` 实数系数 `(..., O_L, O_R, 4)` 精确还原自旋块矩阵 `(..., 2*O_L, 2*O_R)`。

    为 `spin_matrix_to_irreps` 的严格逆变换：
    $H = \sum_{q=0}^3 (T_{\mathrm{real}, q} + i\,T_{\mathrm{imag}, q})\,\sigma_q$。

    Args:
        real (torch.Tensor): 实部系数 `(..., O_L, O_R, 4)`，末轴对应 `(I, σ_y, σ_z, σ_x)`。
        imag (torch.Tensor | None): 可选虚部系数 `(..., O_L, O_R, 4)`，缺省为零。

    Returns:
        torch.Tensor: 复数自旋块矩阵 `(..., 2*O_L, 2*O_R)`。
    """
    if real.ndim < 3 or real.shape[-1] != 4:
        raise ValueError(
            f"Expected spin irreps coefficients of shape (..., O_L, O_R, 4), got {tuple(real.shape)}"
        )
    if imag is not None and imag.shape != real.shape:
        raise ValueError(
            f"imag shape {tuple(imag.shape)} must match real shape {tuple(real.shape)}"
        )
    coeff = real if imag is None else torch.complex(real, imag)
    t0, ty, tz, tx = coeff.unbind(dim=-1)
    h_uu = t0 + tz
    h_dd = t0 - tz
    h_ud = tx - 1j * ty
    h_du = tx + 1j * ty
    top = torch.stack((h_uu, h_ud), dim=-1)
    bot = torch.stack((h_du, h_dd), dim=-1)
    o_row, o_col = real.shape[-3], real.shape[-2]
    # (..., O_row, O_col, 2_row, 2_col) -> (..., O_row, 2_row, O_col, 2_col) -> (..., 2*O_row, 2*O_col)
    return (
        torch.stack((top, bot), dim=-2)
        .movedim(-2, -3)
        .reshape(*real.shape[:-3], 2 * o_row, 2 * o_col)
    )
