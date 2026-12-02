r"""SeZM去噪邻居输入的准备、筛选和规范字段生成。
"""

import torch
from ...data import keys


def convert_denoising_inputs(
    reference,
    *,
    extended_coord,
    extended_atype,
    nlist,
    mapping=None,
    force_input=None,
    noise_mask=None,
    fparam=None,
    aparam=None,
    charge_spin=None,
    input_dtype=None,
):
    r"""把DeNS邻居槽整理为单域规范图，保留来源选邻策略。

    Args:
        reference (torch.nn.Module): 提供截断、sel及精度的来源SeZMModel。
        extended_coord (torch.Tensor): 原坐标(B,N_all,3)或(B,3*N_all)。
        extended_atype (torch.Tensor): 类型(B,N_all)，前N_local行为本地节点。
        nlist (torch.Tensor): (B,N_local,K)邻居槽，-1为填充。
        mapping (torch.Tensor | None): 镜像到本地节点映射(B,N_all)。
        force_input (torch.Tensor | None): 物理XYZ输入力(B,N_local,3)或(B,3*N_local)。
        noise_mask (torch.Tensor | None): 污染标志(B,N_local)，缺省全部clean。
        fparam (torch.Tensor | None): 图级不变参数(B,K_f)。
        aparam (torch.Tensor | None): 原子不变参数(B,N_local,K_a)。
        charge_spin (torch.Tensor | None): 图级类别条件(B,2)。
        input_dtype (torch.dtype | None): 外部已经转换坐标时，声明原始公开输入精度。

    Returns:
        dict: 写入规范pos、atom_types、batch、ptr、num_nodes、edge_index、edge_vectors、
            edge_cell_shift、edge_mask；按输入可写conditions、force_input、noise_mask、
            frame_parameters和atomic_parameters。按来源计算精度排序/截断/筛半径，
            删除越界owner及平方长度不大于1e-10的槽，再加入两条有效索引但mask=False的占位边。
            准备步骤不调用来源forward且连续几何可微；完整DeNS模型入口另detach几何。
    """
    from .dpa4 import convert_inputs

    if extended_atype.ndim != 2 or nlist.ndim != 3:
        raise ValueError(
            "Extended types and neighbor slots require declared frame axes"
        )
    B, nall = extended_atype.shape
    if B < 1 or nlist.shape[0] != B:
        raise ValueError("Neighbor/type frame axes differ")
    nloc, width = nlist.shape[1:]
    if (
        nloc < 1
        or nloc > nall
        or extended_coord.shape not in ((B, nall, 3), (B, 3 * nall))
    ):
        raise ValueError("DeNS owned and extended coordinate axes differ")
    if nlist.dtype not in (torch.int32, torch.int64):
        raise ValueError("Neighbor slots must be integer indices")
    raw = extended_coord.reshape(B, nall, 3)
    coord = raw.to(reference.global_pt_float_precision)
    slots = nlist.to(device=coord.device, dtype=torch.long)
    if not torch.all((slots >= -1) & (slots < nall)):
        raise ValueError("Neighbor index outside extended domain")
    limit = sum(reference.get_sel())
    if width < limit:
        slots = torch.cat((slots, slots.new_full((B, nloc, limit - width), -1)), -1)
    valid = slots >= 0
    safe = slots.clamp_min(0)
    frame = torch.arange(B, device=coord.device)[:, None, None].expand_as(slots)
    center = torch.arange(nloc, device=coord.device)[None, :, None].expand_as(slots)
    vectors = coord[frame, safe] - coord[:, :nloc, None]
    length = torch.linalg.vector_norm(vectors, dim=-1)
    if width > limit or reference.need_sorted_nlist_for_lower():
        length = torch.where(valid, length, float("inf"))
        length, order = torch.sort(length, dim=-1)
        safe = torch.gather(safe, -1, order)
        slots = torch.where(length > reference.get_rcut(), -1, safe)[..., :limit]
    else:
        slots = torch.where(valid & (length > reference.get_rcut()), -1, slots)
    safe = slots.clamp_min(0)
    frame = torch.arange(B, device=coord.device)[:, None, None].expand_as(slots)
    center = torch.arange(nloc, device=coord.device)[None, :, None].expand_as(slots)
    vectors = coord[frame, safe] - coord[:, :nloc, None]
    if mapping is None:
        owner = safe
    else:
        if mapping.shape != (B, nall) or mapping.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError("Image mapping must have shape (B,N_all) with integer ids")
        owner = mapping.to(device=coord.device, dtype=torch.long)[frame, safe]
    keep = (
        (slots >= 0)
        & (owner >= 0)
        & (owner < nloc)
        & (vectors.square().sum(-1) > 1e-10)
    )
    edge_index = torch.stack(
        ((frame * nloc + owner)[keep], (frame * nloc + center)[keep])
    )
    edge_index = torch.cat((edge_index, edge_index.new_zeros(2, 2)), -1)
    edge_vec = torch.cat((vectors[keep], vectors.new_zeros(2, 3)), 0)
    edge_mask = (
        torch.arange(edge_vec.shape[0], device=coord.device) < edge_vec.shape[0] - 2
    )
    graph = convert_inputs(
        reference.atomic_model.descriptor,
        extended_coord=raw[:, :nloc].to(
            raw.dtype if input_dtype is None else input_dtype
        ),
        extended_atype=extended_atype[:, :nloc],
        edge_index=edge_index,
        edge_vec=edge_vec,
        edge_mask=edge_mask,
        charge_spin=charge_spin,
    )
    if force_input is not None:
        if force_input.shape not in ((B, nloc, 3), (B, 3 * nloc)):
            raise ValueError("Force input must match owned frame/node axes")
        graph[keys.FORCE_INPUT_KEY] = force_input.to(device=coord.device).reshape(
            B * nloc, 3
        )
    if noise_mask is not None:
        if noise_mask.shape != (B, nloc):
            raise ValueError("Noise mask must match owned frame/node axes")
        graph[keys.NOISE_MASK_KEY] = noise_mask.to(
            device=coord.device, dtype=torch.bool
        ).reshape(-1)
    if fparam is not None:
        graph[keys.FRAME_PARAMETERS_KEY] = fparam.to(device=coord.device)
    if aparam is not None:
        if aparam.ndim != 3 or aparam.shape[:2] != (B, nloc):
            raise ValueError("Atomic parameters must have shape (B,N_local,K)")
        graph[keys.ATOMIC_PARAMETERS_KEY] = aparam.to(device=coord.device).reshape(
            B * nloc, -1
        )
    return graph
