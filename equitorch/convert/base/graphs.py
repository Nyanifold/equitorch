"""带显式物种与设备契约的共享原子图拼接。"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F

from ...constants.elements import COVALENT_RADII
from ...data.species import SpeciesTable, validate_atomic_numbers
from ...data.conditions import _condition_specs, prepare_conditions


def _ocp_reference_data(data):
    r"""将规范预计算图组织为OCP/Fairchem的实际PyG字段。

    pos、atomic_numbers、batch、ptr、edge_index和cell保留实际张量引用。
    natoms由ptr差分，cell_offsets取unit_shifts负号，neighbors按第一端点图归属计数。
    """
    from torch_geometric.data import Data

    batch, edge, ptr = data["batch"], data["edge_index"], data["ptr"]
    return Data(
        pos=data["pos"],
        atomic_numbers=data["atomic_numbers"],
        batch=batch,
        ptr=ptr,
        natoms=ptr[1:] - ptr[:-1],
        edge_index=edge,
        cell=data["cell"],
        cell_offsets=-data["unit_shifts"],
        neighbors=torch.bincount(batch[edge[0]], minlength=ptr.shape[0] - 1),
    )


def _ocp_position_geometry(data, pos):
    r"""用实际OCP的FP32晶格乘积和传入位置重建规范几何。
    """
    from ...processing import edge_displacements
    from .verification import position_geometry

    if "unit_shifts" not in data or "cell" not in data:
        return position_geometry(data, pos)
    result = dict(data)
    result["pos"] = pos
    cell = result["cell"]
    shift = edge_displacements(
        torch.zeros_like(pos, dtype=torch.float32), result["edge_index"],
        unit_shifts=result["unit_shifts"], cell=cell,
        batch=None if cell.ndim == 2 else result["batch"], matrix_execution="matmul",
        lattice_dtype=torch.float32,
    )
    result["edge_cell_shift"] = shift.to(pos)
    vectors = edge_displacements(pos, result["edge_index"], cartesian_shifts=result["edge_cell_shift"])
    result["edge_vectors"] = vectors
    result["edge_lengths"] = vectors.norm(dim=-1, keepdim=True)
    return result



def _nequip_reference_input(data):
    r"""将规范图计数和晶格数据组织为NequIP来源工作字典。

    读取pos及可选ptr/batch，核对计数、设备和整数标签域，写num_atoms。
    移除edge_vectors/edge_lengths缓存。提供cell时，来源edge_cell_shift使用
    unit_shifts的晶格坐标值。返回新字典，连续位置与晶胞张量保持引用。
    """
    result = dict(data)
    result.pop("edge_vectors", None)
    result.pop("edge_lengths", None)
    pos = data["pos"]
    if "ptr" in data:
        ptr = data["ptr"]
        if (
            ptr.ndim != 1
            or ptr.dtype not in (torch.int32, torch.int64)
            or ptr.numel() < 1
        ):
            raise ValueError("Canonical ptr must be a nonempty integer vector")
        if ptr.device != pos.device:
            raise ValueError("Canonical ptr and positions must share a device")
        counts = ptr[1:] - ptr[:-1]
        torch._assert_async(
            (ptr[0] == 0) & (ptr[-1] == pos.shape[0]) & (counts >= 0).all(),
            "Canonical ptr must declare every node exactly once",
        )
        if "batch" not in data and counts.numel() != 1:
            raise ValueError("Unbatched source input must declare exactly one graph")
        result["num_atoms"] = counts.long()
    else:
        if "batch" in data:
            raise ValueError("Batched source input requires explicit canonical ptr")
        result["num_atoms"] = torch.tensor([pos.shape[0]], device=pos.device)
    if "batch" in data:
        batch = data["batch"]
        if batch.shape != (pos.shape[0],) or batch.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError("Source graph batch must be an integer node vector")
        if batch.device != pos.device:
            raise ValueError("Source graph labels and positions must share a device")
        counts = result["num_atoms"]
        torch._assert_async(
            ((batch >= 0) & (batch < counts.numel())).all(),
            "Batch indices exceed the declared source graph domain",
        )
        result["batch"] = batch.long()
        torch._assert_async(
            (torch.bincount(result["batch"], minlength=counts.numel()) == counts).all(),
            "Canonical ptr counts disagree with graph node ownership",
        )
    if "cell" in data:
        # 来源中的同名字段表示晶格偏移，而不是笛卡尔位移。
        result["edge_cell_shift"] = data["unit_shifts"].to(pos)
    return result


def atomic_geometries(
    source,
    *,
    r_max: float,
    neighborlist: Callable,
    dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    r"""逐帧构图并拼接按原子序数查表的规范几何。

    每帧位置非空、浮点(N_b,3)，位置设备一致。非周期帧缺少晶胞或晶胞行列式
    为零时使用单位晶胞，周期帧提供实际cell。离散邻居回调与后续连续位移分别执行。

    $$
     v_e=r_{edge[1,e]}-r_{edge[0,e]}+s_eA_{batch(edge[0,e])}.
    $$

    字典接口

    - 逐帧读取pos、atomic_numbers及可选cell、pbc。
    - 返回新字典，含pos、atomic_numbers、cell、pbc、batch、ptr、natoms、nedges。
    - 还写edge_index、unit_shifts、edge_cell_shift、edge_vectors、edge_lengths。
    - Torch几何转换与拼接保留实际AD连接，字段名固定。

    Args:
        source (dict | Iterable[dict]): 单帧或结构帧序列，每帧包含位置和原子序数。
        r_max: 与位置同单位的邻居半径。
        neighborlist: 接收(pos,r_max,cell=...,pbc=...)的回调。pos为(N_b,3)，
            cell为(3,3)，均使用几何dtype与同一设备，pbc为同设备(3,)布尔张量。
            返回位置设备的局部边(2,E_b)及晶格坐标平移(E_b,3)。
        dtype: 可选浮点几何精度，None使用第一帧位置dtype。

    Returns:
        dict[str,torch.Tensor]: 规范拼接图。位置(N,3)、原子序数(N,) int64、
            晶胞(B,3,3)、batch(N,)、ptr(B+1,)、edge_index(2,E)、
            三类位移(E,3)、长度(E,1)及图计数(B,)。unit_shifts在此入口采用几何浮点dtype。
    """
    frames = [source] if isinstance(source, dict) else list(source)
    if not frames:
        raise ValueError("At least one atomic structure is required")
    device = frames[0]["pos"].device
    dtype = frames[0]["pos"].dtype if dtype is None else dtype
    positions = []
    numbers = []
    cells = []
    pbcs = []
    edges = []
    shifts = []
    batches = []
    counts = []
    offset = 0
    for index, frame in enumerate(frames):
        pos = frame["pos"]
        if (
            pos.ndim != 2
            or pos.shape[1] != 3
            or not pos.shape[0]
            or not pos.is_floating_point()
        ):
            raise ValueError("pos must be a nonempty floating tensor of shape (N,3)")
        if pos.device != device:
            raise ValueError("Every structure must use the same device")
        pos = pos.to(dtype=dtype)
        z = frame["atomic_numbers"].to(device=device)
        if z.shape != (pos.shape[0],):
            raise ValueError(
                "atomic_numbers and positions must have matching node counts"
            )
        z = validate_atomic_numbers(z, num_embeddings=len(COVALENT_RADII))
        pbc = torch.as_tensor(frame.get("pbc", False), device=device, dtype=torch.bool)
        if pbc.numel() == 1:
            pbc = pbc.expand(3)
        if pbc.numel() != 3:
            raise ValueError("pbc must be a boolean or three flags")
        pbc = pbc.reshape(3)
        cell = frame.get("cell")
        if cell is None:
            if pbc.any():
                raise ValueError("Periodic structures require a cell")
            cell = torch.eye(3, dtype=dtype, device=device)
        else:
            cell = torch.as_tensor(cell, device=device, dtype=dtype)
            if cell.numel() != 9:
                raise ValueError("cell must have shape (3,3)")
            cell = cell.reshape(3, 3)
            if not bool(pbc.any()) and bool(torch.linalg.det(cell) == 0):
                cell = torch.eye(3, dtype=dtype, device=device)
        edge, shift = neighborlist(pos, r_max, cell=cell, pbc=pbc)
        positions.append(pos)
        numbers.append(z)
        cells.append(cell)
        pbcs.append(pbc)
        edges.append(edge + offset)
        shifts.append(shift.to(device=device, dtype=dtype))
        counts.append(pos.shape[0])
        batches.append(
            torch.full((pos.shape[0],), index, device=device, dtype=torch.long)
        )
        offset += pos.shape[0]
    pos = torch.cat(positions)
    z = torch.cat(numbers)
    cell = torch.stack(cells)
    pbc = torch.stack(pbcs)
    batch = torch.cat(batches)
    edge = torch.cat(edges, dim=1)
    unit_shifts = torch.cat(shifts)
    edge_shift = torch.einsum("ei,eij->ej", unit_shifts, cell[batch[edge[0]]])
    vector = pos[edge[1]] - pos[edge[0]] + edge_shift
    natoms = torch.tensor(counts, device=device, dtype=torch.long)
    ptr = torch.cat((natoms.new_zeros(1), natoms.cumsum(0)))
    return {
        "pos": pos,
        "atomic_numbers": z,
        "cell": cell,
        "pbc": pbc,
        "batch": batch,
        "edge_index": edge,
        "unit_shifts": unit_shifts,
        "edge_cell_shift": edge_shift,
        "edge_vectors": vector,
        "edge_lengths": vector.norm(dim=-1, keepdim=True),
        "natoms": natoms,
        "ptr": ptr,
        "nedges": torch.bincount(batch[edge[0]], minlength=len(frames)),
    }


def atomic_graphs(
    source,
    *,
    r_max: float,
    species: SpeciesTable,
    neighborlist: Callable,
    dtype: torch.dtype | None = None,
    condition_specs=(),
) -> dict[str, torch.Tensor]:
    r"""建立几何批次、模型类型行及声明的节点/图条件。

    先验证全局SpeciesTable覆盖每帧元素，再调用atomic_geometries。输出新增
    atom_types和node_attrs。条件按source_key/name读取，依scope堆叠或拼接，
    由prepare_conditions按实际几何dtype/device生成模型命名的conditions字典。

    Args:
        source (dict | Iterable[dict]): 单帧或一次消费的结构帧序列。
        r_max: 邻居截断半径。
        species: 模型显式全局物种顺序。
        neighborlist: 与atomic_geometries相同的框架邻居回调。
        dtype: 可选浮点几何精度。
        condition_specs (Sequence[ConditionSpec]): 有序节点/图标量条件声明。

    Returns:
        dict: 规范几何、atom_types(N,)及node_attrs(N,T) one-hot。
            有条件声明时还返回conditions，其内部键为各spec.name。
    """
    if not isinstance(species, SpeciesTable):
        raise TypeError("species must be an explicit SpeciesTable")
    frames = [source] if isinstance(source, dict) else list(source)
    specs = _condition_specs(condition_specs, allow_empty=True)
    for frame in frames:
        species.encode(frame["atomic_numbers"])
    result = atomic_geometries(
        frames, r_max=r_max, neighborlist=neighborlist, dtype=dtype
    )
    encoded = species.encode(result["atomic_numbers"])
    result["atom_types"] = encoded
    result["node_attrs"] = F.one_hot(encoded, len(species.atomic_numbers)).to(
        result["pos"].dtype
    )
    if specs:
        raw = {}
        for spec in specs:
            values = [
                torch.as_tensor(
                    frame[spec.source_key or spec.name], device=result["pos"].device
                )
                for frame in frames
            ]
            if spec.scope == "graph":
                value = torch.stack(
                    [
                        v.reshape(())
                        if spec.kind == "categorical"
                        else v.reshape(spec.input_dim)
                        for v in values
                    ]
                )
            else:
                width = 1 if spec.kind == "categorical" else spec.input_dim
                value = torch.cat(
                    [
                        v.reshape(len(frame["pos"]), width)
                        for frame, v in zip(frames, values)
                    ]
                )
                if spec.kind == "categorical":
                    value = value.squeeze(-1)
            raw[spec.source_key or spec.name] = value
        result["conditions"] = prepare_conditions(
            raw,
            specs,
            num_nodes=result["pos"].shape[0],
            num_graphs=len(frames),
            device=result["pos"].device,
            dtype=result["pos"].dtype,
        )
    return result
