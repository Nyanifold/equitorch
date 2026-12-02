"""共享的即时邻居搜索与可微规范边几何。"""

import torch
from ..core._indexing import gather_axis


def ase_neighborlist(pos, cutoff, cell=None, pbc=None):
    r"""构建规范有向边与 ASE 周期偏移。

    数学定义为

    $$
    \begin{gathered}
    \mathcal E=\{(i,j,\mathbf n):\mathbf n\in\Lambda_{\rm pbc},\ (i,j,\mathbf n)\ne(i,i,0),\ \|\mathbf r_j-\mathbf r_i+\mathbf n C\|<r_c\}
    \end{gathered}
    $$

    $\Lambda_{\rm pbc}$ 为整数晶格平移集合，非周期轴上的分量必须为零。

    Args:
        pos (torch.Tensor): 笛卡尔浮点位置 (N,3)。
        cutoff (float): 半径截断。
        cell (torch.Tensor | None): 可选晶胞 (3,3)。
        pbc (torch.Tensor | typing.Sequence[bool] | None): 可选周期轴标志 (3,)，默认全部关闭。

    Returns:
        tuple[torch.Tensor, torch.Tensor]: 位置设备上的边 (2,E) 与晶格单位平移
            (E,3)。笛卡尔位移为 pos[dst]-pos[src]+unit_shifts@cell。拓扑生成采用
            即时离散计算，edge_geometry 保留坐标导数。
    """
    if pos.ndim != 2 or pos.shape[1] != 3 or not pos.is_floating_point():
        raise ValueError("Positions must have floating shape (N,3)")
    if pos.shape[0] == 0:
        return torch.empty(2, 0, dtype=torch.long, device=pos.device), pos.new_empty(
            0, 3
        )
    import ase.neighborlist
    import numpy as np

    if pbc is None:
        pbc = torch.zeros(3, dtype=torch.bool)
    if isinstance(pbc, torch.Tensor):
        pbc = tuple(bool(x) for x in pbc.detach().cpu().tolist())
    pbc = tuple(pbc)
    pos_np = pos.detach().cpu().numpy().astype(np.float64)
    if cell is not None:
        cell_np = cell.detach().cpu().numpy().astype(np.float64)
    else:
        cell_np = np.zeros((3, 3), dtype=np.float64)
    # 非周期方向扩展晶胞，避免 ASE 在 pbc=False 时报错
    max_positions = np.max(np.abs(pos_np)) + 1
    identity = np.identity(3, dtype=np.float64)
    for d in range(3):
        if not pbc[d]:
            cell_np[d, :] = max_positions * 5 * float(cutoff) * identity[d, :]

    i, j, S = ase.neighborlist.primitive_neighbor_list(
        "ijS",
        pbc,
        cell_np,
        pos_np,
        cutoff=float(cutoff),
        self_interaction=False,
        use_scaled_positions=False,
    )
    edge_index = torch.tensor(np.array([i, j]), dtype=torch.long, device=pos.device)
    shifts = torch.tensor(S, dtype=pos.dtype, device=pos.device)
    return edge_index, shifts


def _cells(pos, cell, count):
    if cell is None:
        return pos.new_zeros(count, 3, 3)
    if cell.shape == (3, 3) and count == 1:
        cell = cell.unsqueeze(0)
    if cell.shape != (count, 3, 3):
        raise ValueError("Cell must have shape (B,3,3), or (3,3) for one graph")
    return cell.to(pos)


def radius_graph(pos, batch, num_graphs, cutoff, *, cell=None, pbc=None):
    r"""按显式图归属独立构建半径边，并保留节点编号。

    数学定义为

    $$
    \begin{gathered}
    \mathcal E=\bigcup_b\{(i,j,\mathbf n):b(i)=b(j)=b,\ \mathbf n\in\Lambda_b,\ (i,j,\mathbf n)\ne(i,i,0),\ \|\mathbf r_j-\mathbf r_i+\mathbf nC_b\|<r_c\}
    \end{gathered}
    $$

    $\Lambda_b$ 为第 $b$ 图允许的整数平移集合，非周期轴上的分量必须为零。

    字典接口

    - 必需读取 通过 `pos`、`batch`、`num_graphs`、`cutoff` 张量/标量参数传入几何与图归属。
    - 条件读取 可选 `cell`、`pbc` 控制周期搜索。
    - 写入与输出 `edge_index`、`unit_shifts`、`nedges`、`cell`、`pbc`。
    - 返回与副作用 返回仅含所列输出的新字典。
    - 字段命名 固定键名。

    Args:
        pos (torch.Tensor): 浮点位置 (N,3)。
        batch (torch.Tensor): int64 图归属 (N,)，支持交错节点顺序。
        num_graphs (int): 显式非负图数 B，保留空图。
        cutoff (float): 半径截断。
        cell (torch.Tensor | None): 可选晶胞 (B,3,3)，单图可为 (3,3)。
        pbc (torch.Tensor | None): 布尔周期标志 (B,3)，单图可为 (3,)，缺省为非周期。

    Returns:
        dict[str, torch.Tensor]: 规范 edge_index、unit_shifts、nedges、cell 与 pbc。
            无邻居图具有零条边，返回边按图排列并保留全局输入节点编号。
    """
    if pos.ndim != 2 or pos.shape[1] != 3 or not pos.is_floating_point():
        raise ValueError("Positions must have floating shape (N,3)")
    if (
        isinstance(num_graphs, bool)
        or not isinstance(num_graphs, int)
        or num_graphs < 0
    ):
        raise ValueError("Graph count must be an explicit nonnegative integer")
    if (
        batch.shape != (pos.shape[0],)
        or batch.dtype != torch.long
        or batch.device != pos.device
    ):
        raise ValueError("Batch must contain one int64 graph id per node on its device")
    if bool(((batch < 0) | (batch >= num_graphs)).any()):
        raise ValueError("Batch graph id is outside the declared graph count")
    if pbc is None:
        pbc = torch.zeros(num_graphs, 3, dtype=torch.bool, device=pos.device)
    elif pbc.shape == (3,) and num_graphs == 1:
        pbc = pbc.unsqueeze(0)
    if pbc.shape != (num_graphs, 3) or pbc.dtype != torch.bool:
        raise ValueError("PBC must have boolean shape (B,3)")
    pbc = pbc.to(device=pos.device)
    if cell is None and bool(pbc.any()):
        raise ValueError("Periodic graphs require explicit cell vectors")
    cells = _cells(pos, cell, num_graphs)
    edges, shifts, counts = [], [], []
    for graph in range(num_graphs):
        nodes = torch.nonzero(batch == graph, as_tuple=False).flatten()
        local, shift = ase_neighborlist(
            pos.index_select(0, nodes), cutoff, cells[graph], pbc[graph]
        )
        edges.append(nodes[local])
        shifts.append(shift)
        counts.append(local.shape[1])
    return {
        "edge_index": torch.cat(edges, dim=1) if edges else batch.new_empty(2, 0),
        "unit_shifts": torch.cat(shifts) if shifts else pos.new_empty(0, 3),
        "nedges": batch.new_tensor(counts),
        "cell": cells,
        "pbc": pbc,
    }


def edge_displacements(
    pos,
    edge_index,
    *,
    cartesian_shifts=None,
    unit_shifts=None,
    cell=None,
    batch=None,
    matrix_execution="einsum",
    lattice_dtype=None,
):
    r"""在固定图上计算有向笛卡尔位移。

    数学定义为

    $$
    \begin{gathered}
    \mathbf r_e=\mathbf r_{t(e)}-\mathbf r_{s(e)}+\boldsymbol\delta_e,\qquad\boldsymbol\delta_e=\mathbf n_eC_{b(s(e))}
    \end{gathered}
    $$

    提供 cartesian_shifts 时 delta 直接取该笛卡尔平移。未提供平移时 delta=0。

    Args:
        pos (torch.Tensor): 浮点位置 (N,3)。
        edge_index (torch.Tensor): int64 有向索引 (2,E)，位移为端点一减端点零，
            独立于模型消息方向。
        cartesian_shifts (torch.Tensor | None): 可选笛卡尔平移 (E,3)，与晶格偏移
            及晶胞声明互斥，可微平移保留自动微分连接。
        unit_shifts (torch.Tensor | None): 与 cell 配对的晶格坐标 (E,3)。整数坐标
            转为晶胞精度，浮点坐标保留实际精度及导数连接。
        cell (torch.Tensor | None): 晶格行矩阵 (B,3,3) 或单一 (3,3) 矩阵。
        batch (torch.Tensor | None): 节点到晶胞索引 (N,)，None 显式声明共享单晶胞。
        matrix_execution (str): einsum、sum、matmul 或 baddbmm 晶格应用策略，
            baddbmm 将位置差融合至矩阵运算，保留来源数值顺序与物理向量约定。
        lattice_dtype (torch.dtype | None): 收集晶胞后对平移及逐边晶胞应用的可选
            浮点精度，None 保留输入声明精度，位置差保留自身精度。

    Returns:
        torch.Tensor: 位移 (E,3)，保留位置、晶胞和偏移导数。

    Raises:
        ValueError: 输入形状、设备或平移声明不一致。
    """
    if pos.ndim != 2 or pos.shape[1] != 3 or not pos.is_floating_point():
        raise ValueError("Positions must have floating shape (N,3)")
    if (
        edge_index.ndim != 2
        or edge_index.shape[0] != 2
        or edge_index.dtype != torch.long
        or edge_index.device != pos.device
    ):
        raise ValueError(
            "Edge indices must have int64 shape (2,E) on the position device"
        )
    if (unit_shifts is None) != (cell is None):
        raise ValueError("Lattice shifts and cell must be declared together")
    if cartesian_shifts is not None and cell is not None:
        raise ValueError("Declare Cartesian or lattice shifts, not both")
    if cell is None and matrix_execution != "einsum":
        raise ValueError("Periodic matrix execution requires lattice shifts/cell")
    if cell is None and lattice_dtype is not None:
        raise ValueError("lattice_dtype requires cells")
    source, target = edge_index.unbind(0)
    vector = gather_axis(pos, target, dim=0) - gather_axis(pos, source, dim=0)
    if batch is not None and (
        batch.shape != (pos.shape[0],)
        or batch.dtype != torch.long
        or batch.device != pos.device
    ):
        raise ValueError("Batch must contain int64 node-to-cell ids (N,)")
    if cell is None:
        if cartesian_shifts is None:
            return vector
        if (
            cartesian_shifts.shape != vector.shape
            or not cartesian_shifts.is_floating_point()
            or cartesian_shifts.device != pos.device
        ):
            raise ValueError(
                "Cartesian shifts must have floating shape (E,3) on the position device"
            )
        return vector + cartesian_shifts
    return _lattice_displacement(
        edge_index, unit_shifts, cell, batch,
        matrix_execution=matrix_execution, lattice_dtype=lattice_dtype, vector=vector,
    )


def edge_periodic_shifts(
    edge_index, unit_shifts, cell, batch=None, *, matrix_execution="einsum", lattice_dtype=None
):
    r"""在固定边域上将晶格平移映射为可微的笛卡尔偏移。

    $$
    \boldsymbol\delta_e=\mathbf n_e C_{b(s(e))}.
    $$

    Args:
        edge_index (torch.Tensor): 同设备的 int64 端点 (2,E)，零号端点用于取图编号。
        unit_shifts (torch.Tensor): 对应各边的晶格平移 (E,3)。
        cell (torch.Tensor): 共享 (3,3) 或逐图 (B,3,3) 晶胞。
        batch (torch.Tensor | None): 节点到图的 int64 (N,) 索引，None 声明共享单晶胞。
        matrix_execution (str): 与 edge_displacements 相同的晶格乘法策略。
        lattice_dtype (torch.dtype | None): 晶格乘法的可选精度。

    Returns:
        torch.Tensor: 笛卡尔偏移 (E,3)，保留浮点位移及晶胞的导数。
    """
    if edge_index.ndim != 2 or edge_index.shape[0] != 2 or edge_index.dtype != torch.long:
        raise ValueError("Edge indices must have int64 shape (2,E)")
    if batch is not None and (
        batch.ndim != 1 or batch.dtype != torch.long or batch.device != edge_index.device
    ):
        raise ValueError("Batch must contain int64 node-to-cell ids (N,)")
    return _lattice_displacement(
        edge_index, unit_shifts, cell, batch,
        matrix_execution=matrix_execution, lattice_dtype=lattice_dtype,
    )


def _lattice_displacement(
    edge_index, unit_shifts, cell, batch, *, matrix_execution, lattice_dtype, vector=None
):
    if matrix_execution not in ("einsum", "sum", "matmul", "baddbmm"):
        raise ValueError("Unknown periodic matrix execution")
    if lattice_dtype is not None and lattice_dtype not in (
        torch.float16, torch.bfloat16, torch.float32, torch.float64
    ):
        raise ValueError("lattice_dtype requires a floating dtype")
    if (
        cell.ndim not in (2, 3)
        or cell.shape[-2:] != (3, 3)
        or not cell.is_floating_point()
        or cell.device != edge_index.device
    ):
        raise ValueError(
            "Cells must have floating shape (3,3)/(B,3,3) on the position device"
        )
    if (
        unit_shifts.shape != (edge_index.shape[1], 3)
        or unit_shifts.device != edge_index.device
        or unit_shifts.dtype
        not in (
            torch.int32,
            torch.int64,
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
        )
    ):
        raise ValueError(
            "Lattice shifts must have real shape (E,3) on the position device"
        )
    shifts = (
        unit_shifts
        if unit_shifts.is_floating_point()
        else unit_shifts.to(dtype=cell.dtype)
    )
    cells = cell.unsqueeze(0) if cell.ndim == 2 else cell
    if batch is None:
        if cells.shape[0] != 1:
            raise ValueError("Multiple cells require explicit node ownership")
        edge_cells = cells.expand(edge_index.shape[1], 3, 3)
    else:
        edge_cells = gather_axis(cells, batch.index_select(0, edge_index[0]), dim=0)
    if lattice_dtype is not None:
        shifts = shifts.to(dtype=lattice_dtype)
        edge_cells = edge_cells.to(dtype=lattice_dtype)
    if matrix_execution == "baddbmm":
        if vector is None:
            vector = shifts.new_zeros(edge_index.shape[1], 3)
        if shifts.dtype != vector.dtype or edge_cells.dtype != vector.dtype:
            raise ValueError("Fused displacement requires matching position/lattice dtypes")
        return torch.baddbmm(
            vector.unsqueeze(-2), shifts.unsqueeze(-2), edge_cells
        ).squeeze(-2)
    if matrix_execution == "sum":
        translation = (shifts.unsqueeze(-1) * edge_cells).sum(-2)
    elif matrix_execution == "matmul":
        translation = (
            shifts @ cells[0]
            if batch is None and lattice_dtype is None
            else torch.bmm(shifts.unsqueeze(-2), edge_cells).squeeze(-2)
        )
    else:
        translation = torch.einsum("ei,eij->ej", shifts, edge_cells)
    return translation if vector is None else vector + translation


def edge_geometry(pos, edge_index, unit_shifts, cell, batch, *, matrix_execution="einsum", lattice_dtype=None):
    r"""由保持计算图连接的位置和晶胞计算规范边向量及长度。

    数学定义为

    $$
    \begin{gathered}
    \mathbf r_e=\mathbf r_{t(e)}-\mathbf r_{s(e)}+\mathbf n_eC_{b(e)},\qquad d_e=\|\mathbf r_e\|
    \end{gathered}
    $$

    Args:
        pos (torch.Tensor): 笛卡尔位置 (N,3)。
        edge_index (torch.Tensor): 有向来源与目标索引 (2,E)。
        unit_shifts (torch.Tensor): 规范周期偏移 (E,3)。
        cell (torch.Tensor): 晶胞 (B,3,3)，单图可使用 (3,3)。
        batch (torch.Tensor): 逐节点图归属 (N,)。
        matrix_execution (str): 与 edge_displacements 相同的显式晶格应用策略。
        lattice_dtype (torch.dtype | None): 收集后可选晶格计算精度。

    Returns:
        tuple[torch.Tensor, torch.Tensor]: 向量 pos[dst]-pos[src]+shift@cell
            (E,3) 与长度 (E,)。图拓扑固定，位置、晶胞和平移的梯度及高阶导数保持
            连接，支持交错节点图归属。
    """
    if batch is None:
        raise ValueError("edge_geometry requires explicit node ownership")
    vector = edge_displacements(
        pos, edge_index, unit_shifts=unit_shifts.to(pos), cell=cell, batch=batch,
        matrix_execution=matrix_execution, lattice_dtype=lattice_dtype,
    )
    return vector, torch.linalg.vector_norm(vector, dim=-1)


def molecular_radius_graph(
    pos, batch, cutoff, *, max_num_neighbors=32, flow="target_to_source"
):
    """按指定半径、上限和方向返回非周期分子邻居，保留 torch_cluster 行序。"""
    import math
    from torch_cluster import radius_graph as _tc_radius_graph

    if not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("Molecular neighbor search requires a positive finite radius")
    return _tc_radius_graph(
        pos.detach().cpu(),
        cutoff,
        batch.detach().cpu(),
        max_num_neighbors=max_num_neighbors,
        flow=flow,
    ).to(pos.device)


def prepare_edge_domain(
    data,
    cutoff=None,
    *,
    edge_index_key="edge_index",
    shifts_key="unit_shifts",
    reverse_key=None,
    nedges_key=None,
    complete=False,
    self_loops=False,
    max_num_neighbors=None,
    flow="source_to_target",
    require_complete=False,
    allow_atoms_alias=True,
    contiguous=False,
):
    """统一准备周期与非周期体系的节点元数据及有向边/pair 域。

    Args:
        data (Mapping | object): 含 `pos`、`atomic_numbers`（可选 `atoms`），
            可选 `batch`、`ptr`、`cell`、`pbc` 及已有边字段。
        cutoff (float | None): 缺少边且 `complete=False` 时的正有限截断半径。
        edge_index_key (str): 消费或写入边索引的键名。
        shifts_key (str | None): 消费或写入晶格平移的键名，`None` 表示不写平移。
        reverse_key (str | None): 非 `None` 时计算并写入反向边索引。
        nedges_key (str | None): 非 `None` 时写入每图边数。
        complete (bool): `True` 时使用 `molecular_pairs` 生成非周期全连接对。
        self_loops (bool): `complete=True` 时是否额外包含 `(i, i)` 自环。
        max_num_neighbors (int | None): 非周期分子搜索时的单端邻居上限。
        flow (str): `"source_to_target"` 或 `"target_to_source"`。
        require_complete (bool): `True` 时校验边覆盖所有图内非对角 pair。
        allow_atoms_alias (bool): 是否允许将 `atoms` 解析为 `atomic_numbers`。
        contiguous (bool): 是否强制连续非空批并补写 `ptr`。

    Returns:
        dict: 输入浅副本，补齐标准化的节点/批次及所声明的边域字段。
    """
    from collections.abc import Mapping
    import math
    from .topology import (
        contiguous_batch,
        molecular_pairs,
        reverse_edge_rows,
        validate_edge_domain,
    )

    result = dict(data) if isinstance(data, Mapping) else dict(data.to_dict())
    pos = result["pos"]
    if (
        pos.ndim != 2
        or pos.shape[1] != 3
        or not pos.is_floating_point()
        or not torch.isfinite(pos).all()
    ):
        raise ValueError("Positions require finite floating (N,3) storage")
    n = pos.shape[0]

    numbers = result.get("atomic_numbers")
    if numbers is None and allow_atoms_alias:
        numbers = result.get("atoms")
    if numbers is None or numbers.numel() != n:
        raise ValueError("Graphs require one atomic number per position")
    if numbers.dtype not in (torch.int32, torch.int64) or (numbers < 1).any():
        raise ValueError("Atomic numbers require positive integer storage")
    result["atomic_numbers"] = numbers.reshape(-1).long().to(pos.device)

    if contiguous:
        batch, ptr = contiguous_batch(
            n, device=pos.device, batch=result.get("batch"), ptr=result.get("ptr")
        )
        result["batch"] = batch
        result["ptr"] = ptr
        num_graphs = int(ptr.numel() - 1)
    else:
        batch = result.get("batch", torch.zeros(n, dtype=torch.long, device=pos.device))
        if batch.shape != (n,) or batch.dtype != torch.long or batch.device != pos.device:
            raise ValueError("Batch requires int64 (N,) storage on the position device")
        if (batch < 0).any():
            raise ValueError("Negative graph ids are invalid")
        result["batch"] = batch
        num_graphs = int(batch.max().item()) + 1 if n else 0

    pbc = result.get("pbc")
    has_pbc = pbc is not None and bool(pbc.any())
    has_shifts_input = (
        shifts_key is not None
        and shifts_key in result
        and bool(result[shifts_key].any())
    )
    if (has_pbc or has_shifts_input) and "cell" not in result:
        raise ValueError("Periodic graphs require explicit cell vectors")

    if edge_index_key in result:
        edge = result[edge_index_key]
        shifts = (
            result.get(shifts_key, pos.new_zeros(edge.shape[1], 3))
            if shifts_key is not None
            else None
        )
        if shifts_key is not None:
            result[shifts_key] = shifts
        validate_edge_domain(edge, batch, shifts)
    elif complete:
        if has_pbc or has_shifts_input:
            raise ValueError("Complete molecular pairs require nonperiodic geometry")
        edge = molecular_pairs(batch)
        if self_loops and n > 0:
            diag = torch.arange(n, dtype=torch.long, device=pos.device)
            edge = torch.cat((torch.stack((diag, diag)), edge), dim=1)
        result[edge_index_key] = edge
        shifts = pos.new_zeros(edge.shape[1], 3) if shifts_key is not None else None
        if shifts_key is not None:
            result[shifts_key] = shifts
    else:
        if cutoff is None or not math.isfinite(cutoff) or cutoff <= 0:
            raise ValueError("Neighbor search requires a positive finite cutoff")
        if flow not in ("source_to_target", "target_to_source"):
            raise ValueError(f"Unsupported edge flow: {flow}")
        if not has_pbc and max_num_neighbors is not None:
            edge = molecular_radius_graph(
                pos,
                batch,
                cutoff,
                max_num_neighbors=max_num_neighbors,
                flow=flow,
            )
            result[edge_index_key] = edge
            shifts = pos.new_zeros(edge.shape[1], 3) if shifts_key is not None else None
            if shifts_key is not None:
                result[shifts_key] = shifts
        else:
            graph = radius_graph(
                pos,
                batch,
                num_graphs,
                cutoff,
                cell=result.get("cell"),
                pbc=pbc,
            )
            edge = graph["edge_index"]
            shifts = graph["unit_shifts"]
            if flow == "target_to_source":
                edge = edge.flip(0)
                shifts = -shifts
            result[edge_index_key] = edge
            if shifts_key is not None:
                result[shifts_key] = shifts
            if nedges_key is not None:
                result[nedges_key] = graph["nedges"]
            result.setdefault("cell", graph["cell"])
            result.setdefault("pbc", graph["pbc"])

    if nedges_key is not None and nedges_key not in result:
        counts = torch.bincount(batch[result[edge_index_key][0]], minlength=num_graphs)
        result[nedges_key] = counts

    edge = result[edge_index_key]
    shifts = result.get(shifts_key) if shifts_key is not None else None
    if require_complete:
        validate_edge_domain(edge, batch, shifts)
        sizes = torch.bincount(batch, minlength=num_graphs)
        expected = int((sizes * (sizes - 1)).sum().item())
        if edge.shape[1] != expected:
            raise ValueError("Hamiltonian pairs must cover every off-diagonal block")

    if reverse_key is not None:
        result[reverse_key] = reverse_edge_rows(edge, shifts)

    return result
