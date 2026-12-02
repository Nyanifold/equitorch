r"""MACE 的图/条件/头、交互路径、多体参数基和物理输出转换。

来源为 [mace](https://github.com/ACEsuit/mace/tree/4d2da09413ac1407f37cdbb6b81fa28e4c15655e) 的实际模型与nn模块。物种和head顺序先声明，
条件通过ConditionSpec连接，真实线性/TP/U基、固定物理状态及训练标志
在同一ConversionSession中规划并提交。
"""

from __future__ import annotations

from collections.abc import Mapping

from ..base.session import ConversionSession
from ..modules.contraction import MaceContractionConversionPlan
from ..modules.tensor_product import ChannelwiseTPConversionPlan
from ..modules.linear import LinearConversionPlan, ScalarBilinearConversionPlan
from ..base.report import ConversionError, ConversionReport
from ...core.linears import PerIrrepLinear, PerIrrepsBilinear

from ...data.species import SpeciesTable
from ...data.conditions import ConditionSpec
from ..base.graphs import atomic_graphs

from ..base.verification import (
    VerificationReport,
    clone_data,
    verify_pair,
    parameter_gradient_check,
    canonical_graph_call,
)

from typing import Optional

import torch

from ...data.keys import (
    BATCH_KEY,
    CELL_KEY,
    EDGE_CELL_SHIFT_KEY,
    EDGE_INDEX_KEY,
    EDGE_LENGTH_KEY,
    NODE_ATTRS_KEY,
    PBC_KEY,
    POSITIONS_KEY,
    UNIT_SHIFTS_KEY,
)


# ---------------------------------------------------------------------------
# 图构建（与参考 mace/data/neighborhood.py 一致）
# ---------------------------------------------------------------------------


def build_neighborlist(
    pos: torch.Tensor,
    r_max: float,
    cell: Optional[torch.Tensor] = None,
    pbc: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""以来源FP64搜索几何建立发送/接收邻接表。

    非周期方向使用来源搜索辅助晶胞。ASE搜索后移除同节点且零晶格平移的自环，
    周期镜像边沿其实际平移保留。

    Args:
        pos (torch.Tensor): 位置(N,3)。
        r_max (float): 与位置同单位的半径截断。
        cell (torch.Tensor | None): 晶胞(3,3)，周期轴使用实际晶胞。
        pbc (torch.Tensor | bool | typing.Sequence[bool] | None): 周期轴声明。

    Returns:
        tuple[torch.Tensor, torch.Tensor]: edge_index(2,E)与位置dtype/device的
            整数值unit_shifts(E,3)，第零行为sender、第一行为receiver。
    """
    import ase.geometry
    import ase.neighborlist
    import numpy as np

    if pbc is None:
        pbc = (False,) * 3
    elif isinstance(pbc, bool):
        pbc = (pbc,) * 3
    elif isinstance(pbc, torch.Tensor):
        pbc = tuple(pbc.detach().cpu().tolist())
    pbc = tuple(bool(p) for p in pbc)

    temp_pos = pos.detach().cpu().numpy().astype(np.float64)
    if cell is not None:
        temp_cell = cell.detach().cpu().numpy().astype(np.float64)
    else:
        if any(pbc):
            raise ValueError("PBC requested but no cell provided.")
        temp_cell = np.zeros((3, 3), dtype=np.float64)

    # 非周期方向扩展晶胞（参考 neighborhood.py：max_positions·5·cutoff）
    max_positions = np.max(np.absolute(temp_pos)) + 1
    identity = np.identity(3, dtype=np.float64)
    for d in range(3):
        if not pbc[d]:
            temp_cell[d, :] = max_positions * 5 * float(r_max) * identity[d, :]

    sender, receiver, unit_shifts = ase.neighborlist.primitive_neighbor_list(
        "ijS",
        pbc,
        temp_cell,
        temp_pos,
        cutoff=float(r_max),
        self_interaction=True,
        use_scaled_positions=False,
    )
    # 去除真实自环（sender == receiver 且 shift 为零）
    true_self = (sender == receiver) & np.all(unit_shifts == 0, axis=1)
    keep = ~true_self
    sender = sender[keep]
    receiver = receiver[keep]
    unit_shifts = unit_shifts[keep]

    edge_index = torch.vstack(
        (torch.LongTensor(sender), torch.LongTensor(receiver))
    ).to(device=pos.device)
    shifts = torch.as_tensor(unit_shifts, dtype=pos.dtype, device=pos.device)
    return edge_index, shifts


def condition_specs_from_mace(specs):
    r"""将来源有序embedding_specs转换为明确的条件schema。

    Args:
        specs (typing.Mapping): 按名称排列的type/per/emb_dim及可选in_dim、
            num_classes、offset、use_bias和key元数据。

    Returns:
        tuple[ConditionSpec, ...]: 保持原顺序的节点/图条件，原始字段和offset供数据准备使用。

    Raises:
        ValueError: per既非atom也非graph。
    """
    result = []
    for name, spec in specs.items():
        if spec["per"] not in ("atom", "graph"):
            raise ValueError("MACE condition scope must be atom or graph")
        result.append(
            ConditionSpec(
                name,
                spec["type"],
                "node" if spec["per"] == "atom" else "graph",
                spec["emb_dim"],
                input_dim=spec.get("in_dim", 1),
                num_classes=spec.get("num_classes"),
                offset=spec.get("offset", 0),
                use_bias=spec.get("use_bias", True),
                source_key=spec.get("key"),
            )
        )
    return tuple(result)


def convert_atomic_data(
    source,
    *,
    r_max: float,
    species: SpeciesTable,
    dtype: torch.dtype | None = None,
    condition_specs=None,
    heads=None,
) -> dict[str, torch.Tensor]:
    r"""按物种、条件及输出头声明建立MACE规范批图。

    字段由atomic_graphs准备，另写整数head(B,)。原始帧head缺省Default，
    未在模型heads中命中的名称选择最后一头。

    Args:
        source (dict | typing.Iterable[dict]): 单结构或帧序列，含pos/atomic_numbers、可选cell/pbc及原始条件/head。
        r_max (float): 邻居截断半径。
        species (SpeciesTable): 与模型类型行匹配的全局物种表。
        dtype (torch.dtype | None): 可选几何精度。
        condition_specs (typing.Sequence[ConditionSpec] | None): 有序条件schema。
        heads (typing.Sequence[str] | None): 模型级唯一名称序列，None声明单头Default。

    Returns:
        dict: 几何/类型/条件批次及head，连续几何保留其实际AD连接。

    Raises:
        ValueError: heads序列无效或原始帧head为非字符串。
    """
    frames = [source] if isinstance(source, dict) else list(source)
    if isinstance(heads, str):
        raise ValueError("heads must be an ordered sequence of unique names")
    names = ("Default",) if heads is None else tuple(heads)
    if not names or any(
        not isinstance(name, str) or not name for name in names
    ) or len(set(names)) != len(names):
        raise ValueError("heads must be an ordered sequence of unique names")
    labels = tuple(frame.get("head", "Default") for frame in frames)
    if any(not isinstance(label, str) for label in labels):
        raise ValueError("Raw head labels must be strings")
    lookup = {name: index for index, name in enumerate(names)}
    data = atomic_graphs(
        frames,
        r_max=r_max,
        species=species,
        neighborlist=build_neighborlist,
        dtype=dtype,
        condition_specs=() if condition_specs is None else condition_specs,
    )
    data["head"] = torch.tensor(
        [lookup.get(label, len(names)-1) for label in labels],
        dtype=torch.long, device=data[POSITIONS_KEY].device,
    )
    return data


def model_input(data: dict) -> dict:
    r"""选择MACE能量与物理封装的规范字段，建立新字典。

    Args:
        data (dict): 已准备的规范批图。

    Returns:
        dict: 保留pos/node_attrs/cell/pbc/batch/edge_index/unit_shifts/edge_cell_shift、
            head/ptr/conditions的浅副本，张量保持引用共享。
    """
    keep = {
        POSITIONS_KEY,
        NODE_ATTRS_KEY,
        CELL_KEY,
        PBC_KEY,
        BATCH_KEY,
        EDGE_INDEX_KEY,
        UNIT_SHIFTS_KEY,
        EDGE_CELL_SHIFT_KEY,
        "head",
        "ptr",
        "conditions",
    }
    return {k: v for k, v in data.items() if k in keep}


def reference_input(data: dict, *, condition_specs=None) -> dict:
    r"""从当前规范几何组织来源positions/shifts和条件字段。

    Args:
        data (dict): 含pos/node_attrs/edge_index/batch/cell/unit_shifts及可选head/conditions的批图。
        condition_specs (typing.Sequence[ConditionSpec] | None): 需恢复的有序条件。

    Returns:
        dict: positions/node_attrs/edge_index/batch/ptr/head/shifts/unit_shifts/cell，
            ptr由batch计数按cell首轴图数重建。shifts按当前晶胞求笛卡尔乘积，
            条件按spec.name写回，类别减offset，图连续单标量去末尾单例轴。
    """
    cell = data[CELL_KEY]
    batch = data[BATCH_KEY]
    batch_of_edge = batch[data[EDGE_INDEX_KEY][0]]
    shifts = torch.bmm(
        data[UNIT_SHIFTS_KEY].view(-1, 1, 3),
        torch.index_select(cell, 0, batch_of_edge),
    ).view(-1, 3)
    counts = torch.bincount(batch, minlength=cell.shape[0])
    ptr = torch.zeros(cell.shape[0] + 1, dtype=torch.long, device=batch.device)
    torch.cumsum(counts, 0, out=ptr[1:])
    result = {
        "positions": data[POSITIONS_KEY],
        "node_attrs": data[NODE_ATTRS_KEY],
        "edge_index": data[EDGE_INDEX_KEY],
        "batch": batch,
        "ptr": ptr,
        "head": data.get(
            "head", torch.zeros(cell.shape[0], dtype=torch.long, device=batch.device)
        ),
        "shifts": shifts,
        "unit_shifts": data[UNIT_SHIFTS_KEY],
        "cell": cell,
    }
    if condition_specs is not None:
        for spec in condition_specs:
            value = data["conditions"][spec.name]
            if spec.kind == "categorical":
                value = value - spec.offset
            elif spec.scope == "graph" and spec.input_dim == 1:
                value = value.squeeze(-1)
            result[spec.name] = value
    return result


def _check_joint_embedding(session, source, target):
    specs = condition_specs_from_mace(source.specs)
    if specs != target.specs or source.out_dim != target.out_dim:
        raise ConversionError(
            "Scalar condition schemas/order/output width differ", session.report
        )
    original_modules = dict(source.named_modules())
    native_modules = dict(target.named_modules())
    if set(original_modules) != set(native_modules) or any(
        type(original_modules[name]) is not type(native_modules[name])
        or original_modules[name].extra_repr() != native_modules[name].extra_repr()
        for name in original_modules
        if name
    ):
        raise ConversionError(
            "Scalar condition encoder structure differs", session.report
        )
    if any(
        s.scope == "graph" and s.kind == "continuous" and s.input_dim > 1 for s in specs
    ):
        raise ConversionError(
            "Original MACE graph-vector condition adds an invalid singleton axis",
            session.report,
        )


def convert_joint_embedding(reference, target) -> ConversionReport:
    r"""核对实际条件编码结构并提交GenericJointEmbedding状态。

    Args:
        reference (nn.Module): 实际来源GenericJointEmbedding。
        target (ScalarConditionEmbedding): 有序schema、输出宽度和子模块结构匹配的共享编码。

    Returns:
        ConversionReport: 条件参数和状态覆盖的完整可执行报告。

    Raises:
        ConversionError: schema/结构不匹配，或来源图连续向量路径具有无效singleton轴。
    """
    session = ConversionSession(reference, target)
    with session.planning():
        _check_joint_embedding(session, reference, target)
        session.common()
    return session.finish(
        source_constant=lambda _: None, target_constant=lambda _: None
    )


# ---------------------------------------------------------------------------
# 权重映射
# ---------------------------------------------------------------------------


def _mace_constant(name):
    r"""对固定表示、CG、激活及已禁用运算的状态进行分类。
    """
    if name.endswith(
        (
            "output_mask",
            "_empty",
            "._c",
            "_scales",
            "cst",
            "p",
            "n",
            "prefactor",
            "r_max",
            "num_interactions",
        )
    ):
        return "Fixed model/normalization/disabled-operation metadata"
    if (
        "U_matrix_" in name
        or "._w3j_" in name
        or any(
            part in name.split(".")
            for part in ("backend", "conv_tp", "symmetric_contractions")
        )
    ):
        return "Declared coupling coefficients and fixed reachability metadata"
    return None


def map_product_basis(session, source, destination):
    r"""登记真实U基对应的各次数产品参数及输出线性。

    $$
     U_t\theta_t=U_s\theta_s.
    $$

    Args:
        session (ConversionSession): 所属未提交完整会话。
        source (nn.Module): 实际来源EquivariantProductBasisBlock。
        destination (nn.Module): 基础表示、通道、use_agnostic_product/use_sc对应的equitorch产品组合。

    Note:
        逐输出表示/degree读取weights_max或相应weights段，使用真实
        MaceContractionConversionPlan写目标contraction_weights.segments。
    """
    if (
        source.use_agnostic_product != destination.use_agnostic_product
        or source.use_sc != destination.use_sc
    ):
        raise ConversionError(
            "MACE product conditioning/residual policy differs", session.report
        )
    key = session.target_name(destination.linear, "weights")
    if not session.has_mapping(key):
        session.add(
            session.source_name(source.linear, "weight"),
            key,
            operation="product readout linear instruction map",
            transform=LinearConversionPlan(source.linear, destination.linear),
        )
    reference_sc = source.symmetric_contractions
    native_sc = destination.symmetric_contractions
    output_blocks = list(reference_sc.irreps_out)
    by_label = {(ir.l, ir.p): index for index, (_, ir) in enumerate(output_blocks)}
    for segment in native_sc.plan.segments:
        contraction = reference_sc.contractions[
            by_label[(segment.output_irrep.l, segment.output_irrep.p)]
        ]
        degree = segment.degree
        member = (
            "weights_max"
            if degree == contraction.correlation
            else f"weights.{contraction.correlation - degree - 1}"
        )
        session.add(
            session.source_name(contraction, member),
            session.target_name(destination.contraction_weights.segments, segment.key),
            operation="actual dense symmetric coupling-basis map",
            transform=MaceContractionConversionPlan(contraction, native_sc, segment),
        )


def convert_product_basis(reference, target) -> ConversionReport:
    r"""为独立MACE产品块规划、覆盖检查并提交全部状态。

    Args:
        reference (nn.Module): 保留实际U基与条件/残差配置的来源产品块。
        target (nn.Module): 对应通道、基与参数自由度的equitorch产品块。

    Returns:
        ConversionReport: 已加载目标的可执行参数及固定状态报告。
    """
    session = ConversionSession(reference, target)
    with session.planning():
        map_product_basis(session, reference, target)
    return session.finish(
        source_constant=_mace_constant, target_constant=_mace_constant
    )


def _map_interaction(session, reference, target):
    if type(reference).__name__ != "RealAgnosticResidualInteractionBlock" or reference.avg_num_neighbors != target.avg_num_neighbors:
        raise ConversionError("MACE interaction type/normalization differs", session.report)
    session.common(reference, target)
    plan = ChannelwiseTPConversionPlan(reference.conv_tp, target.conv_tp)
    for name in ("linear_up", "linear", "skip_tp"):
        source, destination = getattr(reference, name), getattr(target, name)
        mapping = (
            ScalarBilinearConversionPlan(source, destination)
            if isinstance(destination, PerIrrepsBilinear)
            else LinearConversionPlan(source, destination, input_copy_order=plan.input_copy_order if name == "linear" else None)
        )
        session.add(
            session.source_name(source, "weight"), session.target_name(destination, "weights"),
            operation="actual interaction linear/bilinear instruction coordinates", transform=mapping,
        )
    source_prefix = session.source_name(reference.conv_tp_weights)
    target_prefix = session.target_name(target.conv_tp_weights)
    keys = [key for key in session.source_state if key.startswith(source_prefix + ".layer") and key.endswith(".weight")]
    last = max(keys, key=lambda key: int(key.split(".layer")[-1].split(".")[0]))
    session.replace_identity(
        last, last.replace(source_prefix, target_prefix, 1),
        operation="actual source CG copy/normalization head map", transform=plan,
    )


def convert_interaction(reference, target) -> ConversionReport:
    r"""转换实际MACE残差交互的矩阵、标量自连接及径向路径列。

    Args:
        reference (nn.Module): 来源RealAgnosticResidualInteractionBlock。
        target (nn.Module): 节点/目标/自连接表示及平均邻居统计对应的equitorch交互。

    Returns:
        ConversionReport: 完整会话提交后可执行的参数坐标映射。
    """
    session = ConversionSession(reference, target)
    with session.planning():
        _map_interaction(session, reference, target)
    return session.finish(source_constant=_mace_constant, target_constant=_mace_constant)


def convert_weights(reference, target) -> ConversionReport:
    r"""转换实际MACE/ScaleShiftMACE整网或受支持的独立残差交互。

    完整网络按目标force_out.func读取能量结构，核对head、产品/交互、条件与读出
    拓扑、仿射及物理保护配置。真实线性/TP/多体计划与基线、频率、变换、排斥
    等状态在同一会话中登记。

    Args:
        reference (nn.Module): 保留原始表示/指令/U基和实际固定状态的来源模型。
        target (nn.Module): 同一数学配置的equitorch MACE/ScaleShiftMACE，或独立残差交互。

    Returns:
        ConversionReport: 状态覆盖和目标加载后的可执行映射报告。

    Raises:
        ConversionError: 结构、数学元数据、训练/共享、数值形状或状态覆盖不满足。
    """
    from ...nn.models.mace.interaction import RealAgnosticResidualInteractionBlock

    if isinstance(target, RealAgnosticResidualInteractionBlock):
        return convert_interaction(reference, target)
    session = ConversionSession(reference, target)
    with session.planning():
        body = target.force_out.func
        if target.force_out.stress_limit != 1e10 or not target.force_out.allow_unused:
            raise ConversionError(
                "MACE strain/stress protection policy differs", session.report
            )
        if tuple(reference.heads) != body.heads:
            raise ConversionError("MACE model-wide head order differs", session.report)
        source_joint = getattr(reference, "joint_embedding", None)
        if (source_joint is None) != (body.joint_embedding is None):
            raise ConversionError(
                "MACE joint embedding topology differs", session.report
            )
        if source_joint is not None:
            _check_joint_embedding(session, source_joint, body.joint_embedding)
        source_embedding_readout = getattr(reference, "embedding_readout", None)
        if (source_embedding_readout is None) != (body.embedding_readout is None):
            raise ConversionError(
                "MACE embedding readout topology differs", session.report
            )
        if (
            source_embedding_readout is not None
            and len(reference.heads) > 1
            and not hasattr(reference, "scale_shift")
        ):
            session.report.unsupported.append(
                "Original base MACE embedding readout does not select per-node heads"
            )
            raise ConversionError(session.report.unsupported[-1], session.report)
        # Custom angular/SC maps are handled below; scalar networks have matching names.
        session.common(reference, body)
        if hasattr(reference, "scale_shift") != (body.scale_shift is not None):
            raise ConversionError(
                "MACE interaction affine topology differs", session.report
            )
        if body.scale_shift is not None:
            for name in ("scale", "shift"):
                session.constant_buffer(
                    reference.scale_shift,
                    name,
                    body.scale_shift,
                    name,
                    operation="actual head interaction affine buffer",
                )
        convolution_plans = {}
        input_orders = {}
        for index, (source, destination) in enumerate(
            zip(reference.interactions, body.interactions)
        ):
            if source.avg_num_neighbors != destination.avg_num_neighbors:
                raise ConversionError("MACE interaction normalization differs", session.report)
            plan = ChannelwiseTPConversionPlan(
                source.conv_tp, destination.conv_tp
            )
            convolution_plans[index] = plan
            input_orders[f"interactions.{index}.linear"] = plan.input_copy_order
        for relative, module in body.named_modules():
            if isinstance(module, PerIrrepLinear):
                source = reference.get_submodule(relative)
                plan = LinearConversionPlan(
                    source, module, input_copy_order=input_orders.get(relative)
                )
                session.add(
                    session.source_name(source, "weight"),
                    session.target_name(module, "weights"),
                    operation="source linear instruction/block normalization map",
                    transform=plan,
                )
                if module.bias is not None:
                    session.add(
                        session.source_name(source, "bias"),
                        session.target_name(module, "bias"),
                        operation="scalar bias reshape",
                        transform=lambda value: value.reshape(-1),
                    )
            elif isinstance(module, PerIrrepsBilinear):
                source = reference.get_submodule(relative)
                plan = ScalarBilinearConversionPlan(source, module)
                session.add(
                    session.source_name(source, "weight"),
                    session.target_name(module, "weights"),
                    operation="actual scalar FCTP instruction transpose/merge/normalize",
                    transform=plan,
                )
        if len(reference.interactions) != len(body.interactions) or len(
            reference.products
        ) != len(body.products):
            raise ConversionError(
                "MACE interaction/product counts differ", session.report
            )
        for index, (source, destination) in enumerate(
            zip(reference.interactions, body.interactions)
        ):
            plan = convolution_plans[index]
            source_prefix = session.source_name(source.conv_tp_weights)
            target_prefix = session.target_name(destination.conv_tp_weights)
            keys = [
                key
                for key in session.source_state
                if key.startswith(source_prefix + ".layer") and key.endswith(".weight")
            ]
            last = max(keys, key=lambda key: int(key.split(".layer")[-1].split(".")[0]))
            destination_key = last.replace(source_prefix, target_prefix, 1)
            session.replace_identity(
                last,
                destination_key,
                operation="actual source CG copy/normalization head map",
                transform=plan,
            )
        for source, destination in zip(reference.products, body.products):
            map_product_basis(session, source, destination)
        if hasattr(reference.radial_embedding.bessel_fn, "bessel_weights"):
            session.add(
                "radial_embedding.bessel_fn.bessel_weights",
                session.target_name(body.radial_embedding.bessel_fn, "frequencies"),
                operation="angular wave number identity",
            )
        elif hasattr(reference.radial_embedding.bessel_fn, "gaussian_weights"):
            session.add(
                "radial_embedding.bessel_fn.gaussian_weights",
                session.target_name(body.radial_embedding.bessel_fn, "centers"),
                operation="Gaussian center identity",
            )
        # Model/species and physical-condition buffers retain actual checkpoint state.
        for key, value in session.source_state.items():
            dst = session.target_name(body, key)
            if key in (
                "atomic_numbers",
                "atomic_energies_fn.atomic_energies",
            ) or key.startswith(
                ("radial_embedding.distance_transform.", "pair_repulsion_fn.")
            ):
                if dst in session.report.target and not session.has_mapping(dst):
                    session.add(key, dst)
    return session.finish(
        source_constant=_mace_constant, target_constant=_mace_constant
    )


# ---------------------------------------------------------------------------
# 产出端逆适配
# ---------------------------------------------------------------------------


def convert_output(eqt_output: dict, *, node_feats_layout=None) -> dict:
    r"""将MACE物理键名与可选隐藏特征布局连接到来源输出。

    Args:
        eqt_output (dict): equitorch模型的物理输出及可选中间特征。
        node_feats_layout (nn.Module | None): 在输出设备预构造的分段TransposeIrrepsLayout。

    Returns:
        dict: 新字典，total_energy/atomic_energy/virial分别重命名为energy/node_energy/virials。
            已给布局且存在node_feats时应用该变换，其余张量沿原引用保存。

    Raises:
        ValueError: 重命名后两个字段发生冲突。
    """
    out = {}
    mapping = {
        "total_energy": "energy",
        "atomic_energy": "node_energy",
        "forces": "forces",
        "contributions": "contributions",
        "virial": "virials",
    }
    for k, v in eqt_output.items():
        key = mapping.get(k, k)
        if key in out:
            raise ValueError("MACE output names collide after source-format conversion")
        out[key] = v
    if node_feats_layout is not None and "node_feats" in out:
        out["node_feats"] = node_feats_layout(out["node_feats"])
    return out


# ---------------------------------------------------------------------------
# 端到端验证（01 §7 唯一判定）
# ---------------------------------------------------------------------------


def _native_verification_contract(model):
    r"""解析当前已注册的MACE能量主体、输出及图字段命名空间。
    """
    from ...nn.models.mace.model import MACE

    declaration = (
        model._orig_mod if isinstance(model, torch._dynamo.OptimizedModule) else model
    )
    if not isinstance(declaration, MACE):
        raise ValueError("MACE verification requires a current native MACE model")
    body = declaration.force_out.func
    keys = dict(body._keys)
    keys.update(declaration.force_out._keys)
    # _keys uses the logical name edge_length, whose canonical storage key is
    # EDGE_LENGTH_KEY. The namespace boundary operates on actual graph fields.
    keys[EDGE_LENGTH_KEY] = keys.pop("edge_length")
    if len(set(keys.values())) != len(keys):
        raise ValueError("Native graph namespace maps distinct fields to the same key")
    outputs = {"energy": (), "node_energy": ()}
    if declaration.force_out.do_derivatives:
        outputs["forces"] = (-1,)
        if declaration.force_out.compute_stress:
            outputs.update(stress=(-2, -1), virials=(-2, -1))
    return body, keys, outputs


def verify_conversion(
    ref_module,
    eqt_module,
    data: dict,
    *,
    node_feats_layout=None,
    outputs=None,
    parameter_check=None,
    conversion=None,
    atol=None,
    rtol=None,
) -> VerificationReport:
    r"""按来源输出schema核对MACE完整物理量及能量导数。

    默认要求energy、node_energy与目标声明的forces/stress/virials，支持实际
    注册的equitorch命名空间及优化包装。输入端点为pos，每次清理几何缓存，纯能量
    回调求位置梯度和单方向HVP。conversion自动检查来源能量参数梯度和混合导数，
    参数HVP默认方向数为0。

    Args:
        ref_module (nn.Module): 实际来源MACE或ScaleShiftMACE。
        eqt_module (nn.Module): 对应equitorch MACE，按实际注册结构解析物理声明。
        data (dict): 含位置、晶胞、类型与图域的规范批图。
        node_feats_layout (nn.Module | None): 声明node_feats必需输出时的预构造布局。
        outputs (typing.Mapping[str, typing.Sequence[int]] | None): 来源输出键及表示轴。
        parameter_check (typing.Callable | None): 显式参数目标与高阶检查回调。
        conversion (ConversionReport | None): 自动sum(energy)参数检查使用的可执行映射。
        atol (float | None): 最大表示向量绝对预算。
        rtol (float | None): 参考表示范数上的相对预算。

    Returns:
        VerificationReport: 实际完成的物理前向、位置及来源参数坐标导数范围。

    Raises:
        ValueError: 参数检查配置冲突、声明node_feats缺布局或目标命名空间无效。
        VerificationError: 声明输出/数值及所需导数检查失败。
    """
    body, target_keys, declared_outputs = _native_verification_contract(eqt_module)
    if outputs is None:
        outputs = declared_outputs
    if "node_feats" in outputs and node_feats_layout is None:
        raise ValueError(
            "MACE node_feats verification requires an explicit prepared layout"
        )

    def prepare(pos):
        value = clone_data(data)
        value["pos"] = pos
        value.pop("edge_vectors", None)
        value.pop(EDGE_LENGTH_KEY, None)
        return value

    def reference_call(pos):
        return ref_module(
            reference_input(prepare(pos), condition_specs=body.condition_specs),
            compute_force="forces" in outputs,
            compute_virials="virials" in outputs,
            compute_stress="stress" in outputs,
        )

    def target_outputs(model, pos):
        result = canonical_graph_call(model, prepare(pos), target_keys)
        return (
            convert_output(result, node_feats_layout=node_feats_layout)
            if isinstance(result, Mapping)
            else result
        )

    def target_call(pos):
        return target_outputs(eqt_module, pos)

    def reference_energy(pos):
        return ref_module(
            reference_input(prepare(pos), condition_specs=body.condition_specs),
            compute_force=False,
            compute_virials=False,
            compute_stress=False,
        )

    def target_energy(pos):
        return target_outputs(body, pos)

    if conversion is not None:
        if parameter_check is not None:
            raise ValueError("Declare conversion or parameter_check, not both")
        parameter_check = parameter_gradient_check(
            conversion,
            ref_module,
            eqt_module,
            reference_objective=lambda model, pos: model(
                reference_input(
                    prepare(pos),
                    condition_specs=body.condition_specs,
                ),
                compute_force=False,
                compute_virials=False,
                compute_stress=False,
            )["energy"].sum(),
            target_objective=lambda model, pos: target_outputs(
                _native_verification_contract(model)[0], pos
            )["energy"].sum(),
            variable=data["pos"],
            objective_description="sum(energy)",
        )

    return verify_pair(
        ref_module,
        eqt_module,
        reference_call=reference_call,
        target_call=target_call,
        variable=data["pos"],
        outputs=outputs,
        loss_key="energy",
        reference_energy=reference_energy,
        target_energy=target_energy,
        parameter_check=parameter_check,
        atol=atol,
        rtol=rtol,
    )
