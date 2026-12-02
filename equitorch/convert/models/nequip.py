r"""NequIP 模型的类型图、路径参数、物理输出及能量导数验证。

来源为 [nequip](https://github.com/mir-group/nequip/tree/0cb886607c20c22c17a4ab7703d8eba7a13b4ad2) 的模型与nn组件。模型物种和图条件先规范准备，
来源周期字段由reference_input连接，实际线性/TP指令、标量网络、类型仿射
及固定状态在ConversionSession中规划和提交。
"""

from __future__ import annotations

from ..base.report import ConversionError, ConversionReport
from ..base.session import ConversionSession
from ..modules.tensor_product import ChannelwiseTPConversionPlan
from ..modules.linear import LinearConversionPlan, ScalarBilinearConversionPlan
from ...core.linears import PerIrrepLinear, PerIrrepsBilinear

from ...data.species import SpeciesTable
from ..base.graphs import atomic_graphs, _nequip_reference_input

from ..base.verification import (
    VerificationReport,
    clone_data,
    verify_pair,
    parameter_gradient_check,
)

from typing import Optional

import numpy as np
import torch

from ...data.keys import (
    PTR_KEY,
    ATOM_TYPE_KEY,
    BATCH_KEY,
    CELL_KEY,
    EDGE_CELL_SHIFT_KEY,
    EDGE_INDEX_KEY,
    PBC_KEY,
    POSITIONS_KEY,
    UNIT_SHIFTS_KEY,
)


# ---------------------------------------------------------------------------
# 图构建（与参考 ase/matscipy 邻接表一致）
# ---------------------------------------------------------------------------


def build_neighborlist(
    pos: torch.Tensor,
    r_max: float,
    cell: Optional[torch.Tensor] = None,
    pbc: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""以ASE来源规则建立接收中心/发送邻居的有向边。

    Args:
        pos (torch.Tensor): 位置(N,3)。
        r_max (float): 半径截断。
        cell (torch.Tensor | None): 晶胞(3,3)，周期轴需要实际晶胞。
        pbc (torch.Tensor | bool | typing.Sequence[bool] | None): 周期轴标志。

    Returns:
        tuple[torch.Tensor, torch.Tensor]: edge_index(2,E)及位置dtype/device的
            整数值晶格平移(E,3)，第零行为中心、第一行为邻居。
    """
    import ase.geometry
    import ase.neighborlist

    if isinstance(pbc, bool):
        pbc = (pbc,) * 3
    elif isinstance(pbc, torch.Tensor):
        pbc = tuple(pbc.detach().cpu().tolist())

    temp_pos = pos.detach().cpu().numpy()
    if cell is not None:
        temp_cell = cell.detach().cpu().numpy()
    else:
        if pbc is not None and any(pbc):
            raise ValueError(
                "Periodic boundary conditions requested but no cell was provided."
            )
        temp_cell = np.zeros((3, 3), dtype=temp_pos.dtype)
    temp_cell = ase.geometry.complete_cell(temp_cell)

    first_idex, second_idex, shifts = ase.neighborlist.primitive_neighbor_list(
        "ijS",
        pbc if pbc is not None else (False, False, False),
        temp_cell,
        temp_pos,
        cutoff=float(r_max),
        self_interaction=False,
        use_scaled_positions=False,
    )
    edge_index = torch.vstack(
        (torch.LongTensor(first_idex), torch.LongTensor(second_idex))
    ).to(device=pos.device)
    shifts = torch.as_tensor(shifts, dtype=pos.dtype, device=pos.device)
    return edge_index, shifts


def convert_atomic_data(
    source,
    *,
    r_max: float,
    species: SpeciesTable,
    dtype: torch.dtype | None = None,
    condition_specs=(),
) -> dict[str, torch.Tensor]:
    r"""按显式物种表建立来源邻接规则的规范几何批次。

    使用atomic_graphs生成pos/atomic_numbers、atom_types/node_attrs、cell/pbc、
    batch/ptr/natoms及edge_index/unit_shifts、笛卡尔偏移/向量/长度与nedges。
    条件按声明写conditions，连续几何保持实际AD连接。

    Args:
        source (dict | typing.Iterable[dict]): 单帧或帧序列，含pos/atomic_numbers及可选cell/pbc。
        r_max (float): 与位置同单位的半径截断。
        species (SpeciesTable): 全局模型物种顺序。
        dtype (torch.dtype | None): 可选几何浮点精度。
        condition_specs (typing.Sequence[ConditionSpec]): 可选类别/连续条件准备声明。

    Returns:
        dict: 新几何/物种批次，数组形状遵循atomic_graphs。
    """
    return atomic_graphs(
        source,
        r_max=r_max,
        species=species,
        neighborlist=build_neighborlist,
        dtype=dtype,
        condition_specs=condition_specs,
    )


def model_input(data: dict) -> dict:
    r"""选择pos、atom_types、edge_index、cell、pbc、batch、ptr、unit_shifts、edge_cell_shift及conditions建立新工作字典。

    Args:
        data (dict): 已准备的规范几何批次。

    Returns:
        dict: 具有所列字段的浅副本，连续张量保持引用共享，位置导数路径由当前几何建立。
    """
    keep = {
        "conditions",
        PTR_KEY,
        POSITIONS_KEY,
        ATOM_TYPE_KEY,
        CELL_KEY,
        PBC_KEY,
        BATCH_KEY,
        EDGE_INDEX_KEY,
        UNIT_SHIFTS_KEY,
        EDGE_CELL_SHIFT_KEY,
    }
    return {k: v for k, v in data.items() if k in keep}


def reference_input(data: dict, *, condition_specs=()) -> dict:
    r"""由同一规范图准备来源字段及当前连续几何。

    复制外层字典，清理edge_vectors/edge_lengths。来源num_atoms由ptr差分，
    单图缺省计数由位置节点数确定，有cell时来源edge_cell_shift读取unit_shifts。
    已声明条件按其规范offset连接到来源同名字段。

    Args:
        data (dict): 规范图，带batch时提供ptr，周期输入提供unit_shifts。
        condition_specs (typing.Sequence[ConditionSpec]): 将规范条件减去offset恢复来源字段。

    Returns:
        dict: 保留连续位置/晶胞引用的来源工作字典。
    """
    result = _nequip_reference_input(data)
    for spec in condition_specs:
        result[spec.name] = data["conditions"][spec.name] - spec.offset
    return result


# ---------------------------------------------------------------------------
# 权重映射
# ---------------------------------------------------------------------------


def _nequip_constant(name):
    r"""对来源结构掩码及目标固定激活/角向状态进行分类。
    """
    if name.endswith(
        ("output_mask", "_empty", "._c", "_scalar_csts", "_gate_csts", "_scales")
    ):
        return "Fixed output reachability, SH or activation normalization plan"
    if (
        any(part in name for part in (".tp_scatter.", ".tp.", ".tensor_product."))
        or "._w3j_" in name
    ):
        return "Fixed tensor-product coupling/selection coefficients"
    return None


def _gate_output_copy_order(source, target):
    """将实际来源门顺序映射到原生卷积标量输出坐标。"""
    if not target.irreps_gates:
        return {}
    if any(ir.l != 0 or ir.p != 1 for _, ir in source.irreps_gates):
        raise ValueError("NequIP source gates must be even scalars")
    positions, counts = {}, {}
    for mul, ir in source.irreps_gated:
        key = str(ir)
        first = counts.get(key, 0)
        for copy in range(first, first + mul):
            positions[key, copy] = len(positions)
        counts[key] = first + mul
    expected = sorted(
        target.irreps_gated,
        key=lambda block: (block[1].l, block[1].p if block[1].p is not None else 2),
    )
    gates = [positions[str(ir), copy] for mul, ir in expected for copy in range(mul)]
    if sorted(gates) != list(range(len(positions))):
        raise ValueError("NequIP source/target gated copies differ")
    first = target.irreps_scalars.get_mul(0, 1)
    return {"0e": tuple(range(first)) + tuple(first + index for index in gates)}


def convert_weights(reference, target) -> ConversionReport:
    r"""按NequIP实际模型元数据规划并提交完整状态。

    按实际named_modules路径核对类别声明、残差、门副本和后继线性。
    线性/标量FCTP使用显式计划，径向末层吸收TP路径列与比例，类型仿射和
    数学固定状态按相应转换登记。

    Args:
        reference (nn.Module): 保留真实模块、表示/路径、训练状态和固定状态的来源模型。
        target (nn.Module): 按同一数学配置和对应模块路径构造的equitorch模型。

    Returns:
        ConversionReport: 完整覆盖检查及目标加载后生成的可执行参数映射报告。

    Raises:
        ConversionError: 规划、参数共享/自由度、形状、有限值或状态覆盖失败。
    """
    session = ConversionSession(reference, target)
    with session.planning():
        session.common()
        source_modules = dict(reference.named_modules())
        from ...nn.models.nequip.convnetlayer import ConvNetLayer, _EquivariantGate
        from ...nn.models.nequip.embedding import NodeTypeEmbed

        for name, module in target.named_modules():
            if isinstance(module, NodeTypeEmbed):
                source = source_modules[name]
                expected = tuple(
                    (field, -source.categorical_graph_field_embed_shifts[field],
                     table.num_embeddings, table.embedding_dim,
                     "categorical", "graph", "offset_first")
                    for field, table in source.categorical_graph_field_embed_modules.items()
                )
                actual = tuple(
                    (spec.name, spec.offset, spec.num_classes, spec.embedding_dim,
                     spec.kind, spec.scope, spec.category_cast)
                    for spec in module.condition_specs
                )
                if actual != expected:
                    session.report.unsupported.append(
                        f"NequIP graph condition declarations differ at {name}"
                    )
                    raise ConversionError(session.report.unsupported[-1], session.report)
            if isinstance(module, ConvNetLayer):
                source = source_modules[name]
                if source.resnet != module.resnet:
                    session.report.unsupported.append(
                        f"NequIP residual branch differs at {name}"
                    )
                    raise ConversionError(
                        session.report.unsupported[-1], session.report
                    )
        convolutions = {}
        input_orders = {}
        output_orders = {}
        for name, module in target.named_modules():
            if isinstance(module, ConvNetLayer) and isinstance(
                module.equivariant_nonlin, _EquivariantGate
            ):
                order = _gate_output_copy_order(
                    source_modules[name].equivariant_nonlin, module.equivariant_nonlin
                )
                prefix = ".".join(part for part in (name, "conv") if part)
                output_orders[prefix + ".linear_2"] = order
                output_orders[prefix + ".sc"] = order
            if hasattr(module, "tp_scatter") and hasattr(module, "edge_mlp"):
                plan = ChannelwiseTPConversionPlan(
                    source_modules[name].tp_scatter.tp, module.tp_scatter
                )
                convolutions[name] = plan
                input_orders[".".join(part for part in (name, "linear_2") if part)] = (
                    plan.input_copy_order
                )
        for name, module in target.named_modules():
            if isinstance(module, PerIrrepLinear):
                source = source_modules[name]
                plan = LinearConversionPlan(
                    source, module, input_copy_order=input_orders.get(name),
                    output_copy_order=output_orders.get(name),
                )
                session.add(
                    name + ".weight",
                    name + ".weights",
                    operation="source instructions to canonical linear blocks",
                    transform=plan,
                )
            elif isinstance(module, PerIrrepsBilinear):
                source = source_modules[name]
                plan = ScalarBilinearConversionPlan(
                    source, module, output_copy_order=output_orders.get(name)
                )
                session.add(
                    name + ".weight",
                    name + ".weights",
                    operation="scalar FCTP path transpose/merge/normalize",
                    transform=plan,
                )
            if hasattr(module, "tp_scatter") and hasattr(module, "edge_mlp"):
                path = name + ".edge_mlp.mlp."
                keys = [
                    key
                    for key in session.source_state
                    if key.startswith(path) and key.endswith(".weight")
                ]
                last = max(keys, key=lambda key: int(key[len(path) :].split(".")[0]))
                plan = convolutions[name]
                session.replace_identity(
                    last,
                    last,
                    operation="actual source CG copy/normalization head map",
                    transform=plan,
                )
        for name, source in source_modules.items():
            if name.endswith("per_type_energy_scale_shift"):
                destination = target.get_submodule(name)
                from ..modules.scaling import map_atomwise_affine

                map_atomwise_affine(session, source, destination)
    return session.finish(
        source_constant=_nequip_constant, target_constant=_nequip_constant
    )


def convert_output(eqt_output: dict) -> dict:
    r"""返回物理字段的外层字典浅副本。

    Args:
        eqt_output (dict): 能量、原子能量、力、应力/位力及可选中间字段。

    Returns:
        dict: 保留物理张量引用的新字典。中间等变字段的块序和mul_ir/ir_mul
            布局由调用方按实际表示计划连接。
    """
    return dict(eqt_output)


# ---------------------------------------------------------------------------
# 端到端验证（01 §7 唯一判定）
# ---------------------------------------------------------------------------


def verify_conversion(
    ref_module,
    eqt_module,
    data: dict,
    *,
    outputs=None,
    parameter_check=None,
    conversion=None,
    atol=None,
    rtol=None,
) -> VerificationReport:
    r"""比较声明物理输出、能量的位置梯度及单方向位置HVP。

    默认必需total_energy、atomic_energy、forces。每次探针清理几何缓存，
    前向调用完整模型，输入导数经func纯能量链求值。conversion构造来源参数
    坐标的sum(total_energy)梯度及混合导数检查，参数HVP默认方向数为0。

    Args:
        ref_module (nn.Module): 实际来源完整模型。
        eqt_module (nn.Module): 对应equitorch模型。
        data (dict): 含pos及明确图域、类型与周期字段的规范输入。
        outputs (typing.Mapping[str, typing.Sequence[int]] | None): 必需输出及其表示轴。
        parameter_check (typing.Callable | None): 可选显式参数目标/高阶检查回调。
        conversion (ConversionReport | None): 自动能量参数检查使用的可执行映射。
        atol (float | None): 可选最大表示向量绝对预算。
        rtol (float | None): 可选相应参考表示范数的相对预算。

    Returns:
        VerificationReport: 已完成的前向、位置与来源参数坐标导数范围。

    Raises:
        ValueError: 同时提供conversion与parameter_check。
        VerificationError: 声明输出缺失、形状/有限值或数值预算不满足。
    """
    if outputs is None:
        outputs = {"total_energy": (), "atomic_energy": (), "forces": (-1,)}
    from ...nn.models.nequip.embedding import NodeTypeEmbed

    condition_specs = tuple(
        spec
        for module in eqt_module.modules()
        if isinstance(module, NodeTypeEmbed)
        for spec in module.condition_specs
    )

    def prepare(pos):
        value = clone_data(data)
        value["pos"] = pos
        value.pop("edge_vectors", None)
        value.pop("edge_lengths", None)
        return value

    def energy_model(model):
        root = model.model if hasattr(model, "model") else model
        return root.func

    def reference_call(pos):
        return ref_module(
            reference_input(prepare(pos), condition_specs=condition_specs)
        )

    def target_call(pos):
        return eqt_module(prepare(pos))

    def reference_energy(pos):
        return energy_model(ref_module)(
            reference_input(prepare(pos), condition_specs=condition_specs)
        )

    def target_energy(pos):
        return energy_model(eqt_module)(prepare(pos))

    if conversion is not None:
        if parameter_check is not None:
            raise ValueError("Declare conversion or parameter_check, not both")
        parameter_check = parameter_gradient_check(
            conversion,
            ref_module,
            eqt_module,
            reference_objective=lambda model, pos: energy_model(model)(
                reference_input(prepare(pos), condition_specs=condition_specs)
            )["total_energy"].sum(),
            target_objective=lambda model, pos: energy_model(model)(prepare(pos))[
                "total_energy"
            ].sum(),
            variable=data["pos"],
            objective_description="sum(total_energy)",
        )

    return verify_pair(
        ref_module,
        eqt_module,
        reference_call=reference_call,
        target_call=target_call,
        variable=data["pos"],
        outputs=outputs,
        loss_key="total_energy",
        reference_energy=reference_energy,
        target_energy=target_energy,
        parameter_check=parameter_check,
        atol=atol,
        rtol=rtol,
    )
