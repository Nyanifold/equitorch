r"""UMA主干、条件、专家状态与物理读出的来源转换。

来源为 [FAIR-Chem UMA 源码](https://github.com/FAIR-Chem/fairchem/tree/125140562d1a4e1ec90e159729515145c7ed0871/src/fairchem/core/models/uma)。
调用方按来源后端、条件及输出配置构造目标，外围会话连接骨干和头的状态。
图准备组织规范晶格平移、类别与分段，输出准备按显式基计划处理节点系数。
数值验证分别声明物理量、输入导数和来源参数坐标的观测范围。
"""

from __future__ import annotations

from ..base.session import ConversionSession
from .equiformer import angular_constant
from ..modules.grid import map_spherical_grid
from ..base.report import ConversionError, ConversionReport
from ..modules.so2_snapshot import convert_so2_module, map_so2_snapshot, map_so2_module
from ..modules.scalar_snapshot import map_scalar_snapshot
from ..modules.experts import map_expert_linear, map_expert_so2
from ...nn.experts import ExpertLinear, ExpertSO2Linear
from ...data.conditions import ConditionSpec, prepare_conditions

from ..base.layout import FixedBasisRotation
from ...irreps import Irreps, IrrepsLayout, ChanneledIrreps
from ..base.verification import (
    parameter_gradient_check,
    required_output_objective,
    VerificationReport,
    clone_data,
    verify_pair,
)


import torch

from ...data.keys import (
    BATCH_KEY,
    CELL_KEY,
    EDGE_INDEX_KEY,
    PBC_KEY,
    POSITIONS_KEY,
    UNIT_SHIFTS_KEY,
)


# ---------------------------------------------------------------------------
# 图构建（复用 EqV2 的 ASE neighborlist）
# ---------------------------------------------------------------------------


def build_neighborlist(pos, cutoff, cell=None, pbc=None):
    r"""通过共享ASE搜索构建有向边及晶格镜像系数。

    Args:
        pos (torch.Tensor): 浮点位置(N,3)。
        cutoff (float): 与位置同单位的邻居半径。
        cell (torch.Tensor | None): 可选晶胞(3,3)，晶格向量按行存储。
        pbc (torch.Tensor | typing.Sequence[bool] | None): 三轴周期标志。

    Returns:
        tuple[torch.Tensor, torch.Tensor]: 位置设备上的edge_index(2,E)及
            unit_shifts(E,3)，系数以位置dtype存储，笛卡尔偏移为unit_shifts@cell。
    """
    from ...processing import ase_neighborlist

    return ase_neighborlist(pos, cutoff, cell=cell, pbc=pbc)


# ---------------------------------------------------------------------------
# convert_atomic_data
# ---------------------------------------------------------------------------


def convert_atomic_data(
    src: dict,
    cutoff: float,
    otf_graph: bool = False,
    *,
    dataset_mapping=None,
    prepare_partition=False,
    condition_specs=(),
) -> dict:
    r"""准备规范周期字段及所声明的条件和图分段。

    Args:
        src (Mapping): 来源图，含pos、atomic_numbers及相应周期/邻接字段，
            可以包含物理charge/spin和dataset标签。
        cutoff (float): 请求构图时使用的邻居半径。
        otf_graph (bool): 缺少edge_index时使用共享radius_graph构图。
        dataset_mapping (Mapping | None): 准备dataset_embedding_route的全局别名表。
        prepare_partition (bool): 是否准备连续节点/边行域的GraphPartition。
        condition_specs (typing.Sequence[ConditionSpec]): 主干条件schema，
            类别编码准备至conditions，原始物理charge/spin同时保留。

    Returns:
        dict: 输入外层浅副本，cell_offsets转换为unit_shifts并移除来源键。
            缺batch时生成单图归属，缺natoms时按batch计数，缺nedges时按边归属计数。
            按选项写conditions、dataset_embedding_route及graph_partition。

    Raises:
        ValueError: 同时提供的来源与规范周期系数不一致。

    Note:
        末尾空图需要输入提供权威natoms。共享半径图按该工具的邻居定义构造，
        对照来源特定邻居上限或并列政策时提供其实际边表。
    """
    data = dict(src)
    if dataset_mapping is not None:
        from ...data import prepare_label_route

        data["dataset_embedding_route"] = prepare_label_route(
            data["dataset"], dataset_mapping, device=data[POSITIONS_KEY].device
        )

    if "cell_offsets" in data:
        canonical_shifts = -data.pop("cell_offsets")
        if UNIT_SHIFTS_KEY in data and not torch.equal(
            data[UNIT_SHIFTS_KEY], canonical_shifts
        ):
            raise ValueError("Source cell_offsets and canonical unit_shifts disagree")
        data[UNIT_SHIFTS_KEY] = canonical_shifts

    if BATCH_KEY not in data or data[BATCH_KEY] is None:
        n = data[POSITIONS_KEY].shape[0]
        data[BATCH_KEY] = torch.zeros(
            n, dtype=torch.long, device=data[POSITIONS_KEY].device
        )

    if "natoms" not in data:
        batch = data[BATCH_KEY]
        data["natoms"] = torch.bincount(batch, minlength=1)
    condition_specs = tuple(condition_specs)
    if condition_specs:
        data["conditions"] = prepare_conditions(
            data, condition_specs, num_nodes=data[POSITIONS_KEY].shape[0],
            num_graphs=len(data["natoms"]), device=data[POSITIONS_KEY].device,
            dtype=data[POSITIONS_KEY].dtype,
        )
    if EDGE_INDEX_KEY not in data and otf_graph:
        from ...processing import radius_graph

        data.update(
            radius_graph(
                data[POSITIONS_KEY],
                data[BATCH_KEY],
                len(data["natoms"]),
                cutoff,
                cell=data.get(CELL_KEY),
                pbc=data.get(PBC_KEY),
            )
        )
    if "nedges" not in data:
        batch = data[BATCH_KEY]
        e = data[EDGE_INDEX_KEY]
        data["nedges"] = torch.bincount(batch[e[1]], minlength=len(data["natoms"]))
    if prepare_partition:
        from ...data import prepare_graph_partition

        data["graph_partition"] = prepare_graph_partition(
            data[BATCH_KEY], data[EDGE_INDEX_KEY], len(data["natoms"])
        )
    return data


class _ReferenceData(dict):
    r"""具有来源关键字default读取签名的输入映射。
    """

    def get(self, key, default=None):
        return super().get(key, default)


def to_reference_data(data):
    r"""将规范晶格镜像系数组织为当前UMA来源输入。

    Args:
        data (Mapping): 规范图，预计算边使用edge_index与unit_shifts。

    Returns:
        dict: 新来源映射，支持get(key,default=...)，有边时写
            cell_offsets=-unit_shifts。位置、晶胞及其他输入张量保持引用，
            该入口按已给边表组织字段。
    """
    result = _ReferenceData(data)
    if EDGE_INDEX_KEY in data:
        result["cell_offsets"] = -data[UNIT_SHIFTS_KEY]
    return result


# ---------------------------------------------------------------------------
# convert_output
# ---------------------------------------------------------------------------


def convert_output(
    out: dict, *, basis_change: FixedBasisRotation | None = None
) -> dict:
    r"""按显式固定基计划组织主干的来源系数。

    Args:
        out (dict): 原生主干或物理组合的结果。
        basis_change (FixedBasisRotation | None): 节点特征的构造期布局及基计划，
            输出存在node_embedding时须给出。

    Returns:
        dict: 外层浅副本，node_embedding(N,D,C)按给定计划换基。
            energy、forces、stress等物理字段及其他条目引用输入值。

    Raises:
        ValueError: node_embedding缺少其基计划。

    Note:
        其他命名的嵌入字段通过convert_dataset_output显式声明。
    """
    result = dict(out)
    if "node_embedding" in result:
        if basis_change is None:
            raise ValueError("node_embedding conversion requires a declared basis plan")
        result["node_embedding"] = basis_change(result["node_embedding"])
    return result


def convert_dataset_output(out, *, embedding_keys, basis_change):
    r"""按准确字段名将单个或数据集嵌入输出映射到来源基。

    Args:
        out (dict): 带物理量与嵌入的原生结果。
        embedding_keys (typing.Sequence[str]): 必需嵌入字段的完整名称。
        basis_change (FixedBasisRotation): 与这些节点系数匹配的固定布局/基计划。

    Returns:
        dict: 新外层映射，每个声明字段的Tensor或单字段包装按原schema换基。
            其余字段沿输入值返回。

    Raises:
        ValueError: 必需字段缺失，或字段具有未声明的包装结构。
    """
    result = dict(out)
    for key in embedding_keys:
        if key not in result:
            raise ValueError("Required dataset embedding output is missing")
        value = result[key]
        if isinstance(value, torch.Tensor):
            result[key] = basis_change(value)
        elif isinstance(value, dict) and len(value) == 1:
            result[key] = {name: basis_change(tensor) for name, tensor in value.items()}
        else:
            raise ValueError("Dataset embedding output has an undeclared schema")
    return result


# ---------------------------------------------------------------------------
# convert_weights（模块对象 -> 模块对象，EqV2/EqV3 风格）
# ---------------------------------------------------------------------------


def _uma_constants(name):
    r"""按已知状态路径分类固定几何、网格、统计及物理重建元数据。
    """
    reason = angular_constant(name)
    if reason:
        return reason
    if name.startswith(("Jd_", "wigner_data.", "wigner_inv.", "coefficient_mapping.")):
        return "Fixed reference rotation/mapping coefficients reconstructed by target basis plan"
    if any(part in name for part in (".factorize.", "factorize.")) or name.endswith(
        "xyz_perm"
    ):
        return "Fixed Cartesian tensor recomposition and coordinate permutation"
    return None


def convert_weights(reference, target) -> ConversionReport:
    r"""提交UMA主干或独立逐阶线性的完整状态映射。

    Args:
        reference (torch.nn.Module): 实际来源eSCNMDBackbone、专家主干或独立SO3_Linear。
        target (torch.nn.Module): 按同一数学配置与参数状态构造的原生对应模块。

    Returns:
        ConversionReport: 完成状态覆盖检查及目标加载的可执行参数映射报告。

    Note:
        主干后端、预备快照和专家路由由map_backbone核对。
        模型组合的主干与头可通过相应整网入口在同一会话登记。
    """
    session = ConversionSession(reference, target)
    with session.planning():
        from ...nn.models.fairchem.so3 import SO3_Linear

        if isinstance(target, SO3_Linear):
            session.so3_linear(reference, target)
        else:
            map_backbone(session, reference, target)
    return session.finish(
        source_constant=_uma_constants, target_constant=_uma_constants
    )


def map_backbone(session, reference, target):
    r"""在外围会话登记主干条件、局部块及后端状态。

    Args:
        session (ConversionSession): 当前规划会话。
        reference (torch.nn.Module): 实际普通或专家UMA来源主干。
        target (torch.nn.Module): 由调用方按来源配置构造的原生主干。

    Note:
        general来源使用实时SO(2)参数，prepared fast来源使用径向及SO(2)快照。
        fast GPU还要求triton_l2及L=M=2。来源快照需要已prepare_for_inference。
        活跃专家核对实际路由及组成策略，all/notso2节点投影使用来源的edge分段。
        该入口登记映射，提交由外围会话负责。
    """
    source_backend = type(reference.backend).__name__
    if source_backend == "UMASFastGPUBackend" and (
        target.aligned_execution != "triton_l2" or target.lmax != 2 or target.mmax != 2
    ):
        raise ConversionError(
            "Source fast GPU requires actual triton_l2 L=M=2 execution", session.report
        )
    if source_backend in ("UMASFastPytorchBackend", "UMASFastGPUBackend"):
        if not hasattr(reference, "_unified_radial_mlp"):
            raise ConversionError(
                "Source fast backbone must complete prepare_for_inference",
                session.report,
            )
        if (
            target.radial_execution != "snapshot"
            or target.so2_weight_state != "snapshot"
        ):
            raise ConversionError(
                "Prepared fast Source requires radial and SO2 snapshot policies",
                session.report,
            )
        map_scalar_snapshot(
            session, reference._unified_radial_mlp, target.radial_snapshot
        )
    elif source_backend == "ExecutionBackend":
        if target.radial_execution == "snapshot" or target.so2_weight_state != "live":
            raise ConversionError(
                "Live general Source cannot be mapped to detached snapshot policies",
                session.report,
            )
    else:
        raise ConversionError(
            "Actual source execution backend still requires its dedicated conversion",
            session.report,
        )
    if target.expert_routing:
        if target.mole_type in ("all", "notso2") and target.node_partition != "edges":
            raise ConversionError(
                "Original UMA node experts consume the edge partition; declare that mathematical policy for exact conversion",
                session.report,
            )
        source_mode = {"_softmax": "softmax_floor", "_pnorm": "absolute_l1"}.get(
            reference.mole_expert_coefficient_norm.__name__
        )
        include_self = abs(reference.model_version - 1.0) <= 1e-8 + 1e-5
        if (
            reference.num_experts,
            reference.mole_type,
            reference.use_composition_embedding,
            reference.composition_dropout,
            reference.mole_dropout.p,
            source_mode,
            include_self,
        ) != (
            target.num_experts,
            target.mole_type,
            target.use_composition_embedding,
            target.composition_dropout,
            target.mole_dropout.p,
            target.mole_expert_coefficient_norm.mode,
            target.composition_include_self,
        ):
            raise ConversionError(
                "Actual UMA expert routing configuration differs", session.report
            )
    session.common(reference, target)
    for name in (
        "sphere_embedding",
        "charge_embedding",
        "spin_embedding",
        "mix_csd",
        "source_embedding",
        "target_embedding",
    ):
        session.common(getattr(reference, name), getattr(target, name))
    for name in ("charge_embedding", "spin_embedding"):
        original, native = getattr(reference, name), getattr(target, name)
        check_charge_spin_embedding(session, original, native)
    if target.condition_specs != tuple(
        module.condition_spec for module in (target.charge_embedding,target.spin_embedding)
        if module.condition_spec is not None
    ):
        raise ConversionError("Backbone condition declarations differ", session.report)
    if getattr(reference, "dataset_embedding", None) is not None:
        map_dataset_embedding(
            session, reference.dataset_embedding, target.dataset_embedding
        )
    if len(reference.blocks) != len(target.blocks):
        raise ConversionError(
            "Reference/target UMA layer counts differ", session.report
        )

    def convolution(source, destination):
        if destination.weight_state == "snapshot":
            map_so2_module(session, source, destination)
            return
        if len(source.so2_m_conv) != len(destination.so2_m_conv):
            raise ConversionError(
                "Reference/target UMA SO2 frequencies differ", session.report
            )
        for ref_m, eqt_m in zip(source.so2_m_conv, destination.so2_m_conv):
            if isinstance(eqt_m.fc, ExpertSO2Linear):
                map_expert_so2(session, ref_m, eqt_m.fc)
            elif destination.weight_state == "snapshot":
                map_so2_snapshot(session, ref_m, eqt_m)
            else:
                session.so2_blocks([ref_m], eqt_m.fc)

    # Ordinary projections retain P,O,I storage; validate the current
    # contraction policy even when common() already found an identity map.
    for path, module in target.named_modules():
        if isinstance(module, ExpertLinear):
            map_expert_linear(session, reference.get_submodule(path), module)

    for source, destination in zip(reference.blocks, target.blocks):
        if source.edge_wise.act_type == "s2":
            map_spherical_grid(
                session,
                source.edge_wise.act.s2_act,
                destination.edge_wise.act.projection,
                storage="uma_preordered",
                normalization="integral",
            )
        for name in ("so2_conv_1", "so2_conv_2"):
            convolution(
                getattr(source.edge_wise, name), getattr(destination.edge_wise, name)
            )
        if hasattr(source.atom_wise, "grid_mlp"):
            from ...nn.models.fairchem.common import global_basis_matrix

            map_spherical_grid(
                session,
                source.atom_wise.SO3_grid["lmax_lmax"],
                destination.atom_wise.grid_projection,
                storage="coefficient_last",
                normalization="integral",
                basis=global_basis_matrix(destination.atom_wise.lmax),
            )
        else:
            for name in ("so3_linear_1", "so3_linear_2"):
                session.so3_linear(
                    getattr(source.atom_wise, name),
                    getattr(destination.atom_wise, name),
                )


# ---------------------------------------------------------------------------
# verify_conversion
# ---------------------------------------------------------------------------


def verify_conversion(
    ref_model,
    eqt_model,
    data: dict,
    *,
    outputs=None,
    loss_key="node_embedding",
    energy_is_scalar=False,
    parameter_check=None,
    conversion=None,
    atol=None,
    rtol=None,
) -> VerificationReport:
    r"""按显式UMA输出schema比较位置及来源参数观测。

    Args:
        ref_model (torch.nn.Module): 接收来源映射并返回声明输出的来源模型。
        eqt_model (torch.nn.Module): 匹配的原生模型。
        data (dict): 规范预计算图，pos是独立连续变量。
        outputs (dict | None): 必需输出键到表示轴的映射，缺省node_embedding沿轴1比较。
        loss_key (str): 输入导数目标键，缺省node_embedding。
        energy_is_scalar (bool): True对目标元素求和，False使用固定协向量投影。
        parameter_check (Callable | None): 显式参数回调，与conversion择一。
        conversion (ConversionReport | None): 自动来源参数梯度/混合检查的坐标报告。
        atol (float | None): 每表示向量的绝对误差预算。
        rtol (float | None): 相应参考范数的相对误差预算。

    Returns:
        VerificationReport: 实际前向、位置梯度/HVP及声明参数检查的范围。

    Raises:
        ValueError: 同时提供conversion与parameter_check。

    Note:
        该入口准备来源周期映射，并以固定基适配node_embedding。
        物理组合显式声明schema及loss_key。具名嵌入、独立能量图回调或来源
        高阶有限差分使用通用verify_pair及parameter_gradient_check组合声明。
    """
    if outputs is None:
        outputs = {"node_embedding": (1,)}
    backbone = eqt_model
    if hasattr(backbone, "backbone"):
        backbone = backbone.backbone
    layout = IrrepsLayout(
        ChanneledIrreps(
            Irreps([(1, (degree, None)) for degree in range(backbone.lmax + 1)]),
            backbone.sphere_channels,
        )
    )
    rotation = torch.tensor(
        [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float64
    )
    basis_change = FixedBasisRotation(layout, rotation).to(data["pos"])

    def prepare(pos):
        value = clone_data(data)
        value["pos"] = pos
        return value

    if conversion is not None:
        if parameter_check is not None:
            raise ValueError("Declare conversion or parameter_check, not both")
        parameter_check = parameter_gradient_check(
            conversion,
            ref_model,
            eqt_model,
            reference_objective=lambda model, pos: required_output_objective(
                model(to_reference_data(prepare(pos))), outputs
            ),
            target_objective=lambda model, pos: required_output_objective(
                convert_output(model(prepare(pos)), basis_change=basis_change), outputs
            ),
            variable=data["pos"],
            objective_description="covector(" + ",".join(outputs) + ")",
        )
    return verify_pair(
        ref_model,
        eqt_model,
        reference_call=lambda pos: ref_model(to_reference_data(prepare(pos))),
        target_call=lambda pos: convert_output(
            eqt_model(prepare(pos)), basis_change=basis_change
        ),
        variable=data["pos"],
        outputs=outputs,
        loss_key=loss_key,
        energy_is_scalar=energy_is_scalar,
        parameter_check=parameter_check,
        atol=atol,
        rtol=rtol,
    )


def map_dataset_embedding(session, source, target):
    r"""登记模型全局数据集别名表的全部独立参数行。

    Args:
        session (ConversionSession): 当前规划会话。
        source (torch.nn.Module): 实际DatasetEmbedding，具有dataset_mapping。
        target (torch.nn.Module): 对应的AliasedScalarEmbedding。

    Note:
        核对别名、宽度及可训练性，每个来源表名保留其独立(1,C)参数，
        包括前向未活跃的别名键坐标。标签路由在数据准备阶段解析。
    """
    if (
        source.dataset_mapping != target.label_mapping
        or source.embedding_size != target.embedding_dim
        or source.enable_grad != target.trainable
    ):
        raise ConversionError(
            "Dataset embedding mapping/width/trainability differs", session.report
        )
    for name in source.dataset_emb_dict:
        session.add(
            session.source_name(source.dataset_emb_dict[name], "weight"),
            session.target_name(target.tables[name], "weight"),
            operation="actual independent dataset scalar table",
        )


def convert_dataset_embedding(reference, target):
    r"""提交独立数据集标量嵌入的别名与参数映射。

    Args:
        reference (torch.nn.Module): 实际DatasetEmbedding。
        target (torch.nn.Module): 匹配别名元数据的AliasedScalarEmbedding。

    Returns:
        ConversionReport: 保留全部独立表坐标和冻结属性的状态报告。
            来源输入标签序列与目标LabelRoute均生成(B,C)图标量。
    """
    session = ConversionSession(reference, target)
    with session.planning():
        map_dataset_embedding(session, reference, target)
    return session.finish(
        source_constant=lambda _: None, target_constant=lambda _: None
    )


def check_charge_spin_embedding(session, reference, target):
    r"""核对电荷/自旋编码及相应条件准备schema。

    Args:
        session (ConversionSession): 当前规划会话，用于记录不支持项。
        reference (torch.nn.Module): 实际来源ChgSpinEmbedding。
        target (torch.nn.Module): 原生ChgSpinEmbedding。

    Note:
        核对pos/lin/rand类型及charge/spin目标，rand模式比较类别数、偏移与宽度。
        准备后的类别索引位于conditions，原始物理条件仍按其任务字段消费。
    """
    if (reference.embedding_type, reference.embedding_target) != (
        target.embedding_type, target.embedding_target,
    ):
        raise ConversionError("Charge/spin embedding mathematical profile differs", session.report)
    expected = (
        ConditionSpec(
            reference.embedding_target,"categorical","graph",reference.rand_emb.embedding_dim,
            num_classes=reference.rand_emb.num_embeddings,offset=reference._index_offset,
        )
        if reference.embedding_type == "rand_emb" else None
    )
    if target.condition_spec != expected:
        raise ConversionError("Charge/spin preparation schema differs", session.report)


def convert_charge_spin_embedding(reference, target):
    r"""提交独立电荷/自旋编码的参数与实际训练属性。

    Args:
        reference (torch.nn.Module): 实际来源ChgSpinEmbedding。
        target (torch.nn.Module): 数学类型和条件schema匹配的原生组合。

    Returns:
        ConversionReport: 编码状态及参数报告，图输入(B,)映射为(B,C)，C为偶数。

    Note:
        lin分支沿来源FP32输入算术执行，参数精度按相应来源配置匹配。
        零自旋分支及固定/可训练状态由其实际编码定义。
    """
    session = ConversionSession(reference, target)
    with session.planning():
        check_charge_spin_embedding(session, reference, target)
        session.common()
    return session.finish(
        source_constant=lambda _: None, target_constant=lambda _: None
    )


def convert_energy_block(reference, target):
    r"""向匹配构造的标量能量子模块提交状态。

    Args:
        reference (torch.nn.Module): 实际能量头中的energy_block等标量子模块。
        target (torch.nn.Module): 数学结构匹配的目标标量块。

    Returns:
        ConversionReport: 传入两个子模块的状态及参数报告。

    Note:
        图sum/mean、物理导数及完整头字段由外围读出声明，
        标量网络的层结构由调用方按实际来源构造。
    """
    session = ConversionSession(reference, target)
    with session.planning():
        session.common()
    return session.finish(
        source_constant=_uma_constants, target_constant=_uma_constants
    )


def convert_dataset_head(reference, target):
    r"""提交共享或专家数据集读出包装的完整状态。

    Args:
        reference (torch.nn.Module): 实际DatasetSpecificSingleHeadWrapper或
            DatasetSpecificMoEWrapper，内部头输出Tensor字段。
        target (torch.nn.Module): 匹配的DatasetSharedHead或DatasetExpertHead，
            显式声明输出的graph/node行域。

    Returns:
        ConversionReport: 覆盖包装和内部头、全部独立参数及未活跃专家槽的报告。

    Note:
        来源与目标使用未合并的数据集坐标，头名、别名、归约及包装方式匹配。
        完整模型使用convert_dataset_model连接主干与头。
    """
    session = ConversionSession(reference, target)
    with session.planning():
        map_dataset_head(session, reference, target)
    return session.finish(
        source_constant=_uma_constants, target_constant=_uma_constants
    )


def map_dataset_head(session, reference, target):
    r"""在外围会话核对数据集输出域并登记共享/专家头。

    Args:
        session (ConversionSession): 当前规划会话。
        reference (torch.nn.Module): 实际共享或MoE数据集包装。
        target (torch.nn.Module): 输出域及头结构匹配的原生包装。

    Note:
        graph字段具有B行，node字段具有N行。按实际prefix、reduce、regress_config
        核对输出集合，来源与目标均使用未合并坐标。映射包含内部标量、
        SO(3)投影及专家矩阵，提交由外围会话负责。
    """
    shared = type(reference).__name__ == "DatasetSpecificSingleHeadWrapper"
    mode = "shared" if shared else "experts"
    if type(reference).__name__ not in (
        "DatasetSpecificSingleHeadWrapper",
        "DatasetSpecificMoEWrapper",
    ):
        raise ConversionError("Unsupported actual dataset wrapper", session.report)
    if (reference.dataset_names, reference.wrap_property, mode) != (
        target.dataset_names,
        target.wrap_property,
        target.weight_mode,
    ):
        raise ConversionError(
            "Actual dataset expert mapping or output wrapping differs", session.report
        )
    if not shared and reference.dataset_name_to_exp != target.dataset_name_to_exp:
        raise ConversionError("Actual dataset expert aliases differ", session.report)
    if reference.merged_on_dataset is not None or target.merged_dataset is not None:
        raise ConversionError(
            "Convert unmerged expert coordinates before dataset export", session.report
        )
    if getattr(reference.head, "wrap_property", False) or getattr(
        target.head, "wrap_property", False
    ):
        raise ConversionError(
            "Internal dataset heads require tensor outputs", session.report
        )
    kind = type(reference.head).__name__
    if kind in ("MLP_EFS_Head", "MLP_Energy_Head"):
        prefix = reference.head.prefix + "_" if reference.head.prefix else ""
        expected = {prefix + "energy": "graph", "embeddings": "node"}
        config = reference.head.regress_config
        if config.hessian:
            expected[prefix + "hessian"] = "graph"
        if config.stress and not config.direct_stress:
            expected.update({prefix + "forces": "node", prefix + "stress": "graph"})
        elif config.forces and not config.direct_forces:
            expected[prefix + "forces"] = "node"
    else:
        expected = {
            "Linear_Energy_Head": {"energy": "graph"},
            "Linear_Force_Head": {"forces": "node"},
            "MLP_Stress_Head": {"stress": "graph"},
        }.get(kind)
    if expected is None or expected != target.output_domains:
        raise ConversionError(
            "Dataset head output-domain contract differs", session.report
        )
    for name in ("prefix", "reduce", "regress_config"):
        if getattr(reference.head, name, None) != getattr(target.head, name, None):
            # Native/source dataclass types differ, so compare their fields.
            a, b = getattr(reference.head, name, None), getattr(target.head, name, None)
            if name != "regress_config" or a is None or b is None or vars(a) != vars(b):
                raise ConversionError(
                    "Dataset head mathematical configuration differs", session.report
                )
    session.common(reference, target)
    if type(reference.head).__name__ == "Linear_Force_Head":
        session.so3_linear(reference.head.linear, target.head.linear)
        if target.head.cartesian.perm.tolist() != [2, 0, 1]:
            raise ConversionError(
                "Dataset force Cartesian basis differs", session.report
            )
        session.report.generate(
            session.target_name(target.head.cartesian, "perm"),
            "Validated l=1 spherical-to-Cartesian permutation",
        )
    if type(reference.head).__name__ == "MLP_Stress_Head":
        session.so3_linear(reference.head.l2_linear, target.head.l2_linear)
    for path, module in target.named_modules():
        if isinstance(module, ExpertLinear):
            map_expert_linear(session, reference.get_submodule(path), module)


def convert_dataset_model(reference, target):
    r"""在同一会话转换UMA主干与数据集读出组合。

    Args:
        reference (torch.nn.Module): 暴露实际来源backbone和head的模型组合。
        target (torch.nn.Module): 匹配构造的DatasetExpertModel。

    Returns:
        ConversionReport: 覆盖主干、共享/专家头及其别名和固定状态的完整报告。

    Note:
        数据准备按所选主干/头声明LabelRoute和GraphPartition，
        输出按各数据集键及graph/node域组织。
    """
    session = ConversionSession(reference, target)
    with session.planning():
        map_backbone(session, reference.backbone, target.backbone)
        map_dataset_head(session, reference.head, target.head)

        def constant(name):
            if name.startswith("backbone."):
                name = name[len("backbone.") :]
            return _uma_constants(name)

    return session.finish(source_constant=constant, target_constant=constant)


def convert_gradient_model(reference, target):
    r"""提交普通UMA主干与梯度物理头的完整状态。

    Args:
        reference (torch.nn.Module): 具有实际backbone和未包装、无prefix的MLP_EFS_Head
            的来源组合。
        target (torch.nn.Module): 相同回归/归约策略及标量读出结构的FairchemGradientModel。

    Returns:
        ConversionReport: 主干与物理头的完整状态及参数坐标报告。

    Raises:
        ConversionError: 物理配置、实际层结构或状态覆盖不匹配。

    Note:
        两端各自的head.regress_config须与其backbone共享同一对象。
        头的reduce、各回归标志及energy_block类型/层元数据参与核对，
        导数观测的验证通过单独声明的输出和能量回调接续。
    """
    session = ConversionSession(reference, target)
    with session.planning():
        source, native = reference.head, target.head
        if (
            type(source).__name__ != "MLP_EFS_Head"
            or source.wrap_property
            or source.prefix
        ):
            raise ConversionError(
                "Expected a current unwrapped UMA EFS head", session.report
            )
        if (
            source.reduce != native.reduce
            or native.wrap_property
            or native.prefix
            or vars(source.regress_config) != vars(native.regress_config)
        ):
            raise ConversionError(
                "UMA EFS physical/reduction policy differs", session.report
            )
        if (
            source.regress_config is not reference.backbone.regress_config
            or native.regress_config is not target.backbone.regress_config
        ):
            raise ConversionError(
                "UMA model requires a shared regression configuration", session.report
            )
        original = dict(source.energy_block.named_modules())
        converted = dict(native.energy_block.named_modules())
        if original.keys() != converted.keys() or any(
            type(module) is not type(converted[name])
            or module.extra_repr() != converted[name].extra_repr()
            for name, module in original.items()
        ):
            raise ConversionError(
                "UMA EFS scalar readout structure differs", session.report
            )
        map_backbone(session, reference.backbone, target.backbone)
        session.common(source, native)

    def constant(name):
        return _uma_constants(name.removeprefix("backbone."))

    return session.finish(source_constant=constant, target_constant=constant)


def convert_linear_force_head(reference, target):
    r"""将来源直接力头映射到目标的逐阶线性子层。

    Args:
        reference (torch.nn.Module): 实际Linear_Force_Head，含linear。
        target (torch.nn.Module): 对应原生SO3_Linear子层。

    Returns:
        ConversionReport: reference.linear至传入目标线性层的状态映射报告。

    Note:
        传入包含linear的原生力头包装时，目标参数取其linear子层。
        l=1系数的物理XYZ读出由外围头按其基声明完成。
    """
    session = ConversionSession(reference, target)
    with session.planning():
        session.common()
        session.so3_linear(reference.linear, target)
    return session.finish(
        source_constant=_uma_constants, target_constant=_uma_constants
    )


def convert_stress_head(reference, target):
    r"""提交来源应力头的标量网络及l=2投影状态。

    Args:
        reference (torch.nn.Module): 实际MLP_Stress_Head。
        target (torch.nn.Module): 匹配构造的原生应力头。

    Returns:
        ConversionReport: 标量及l2_linear参数映射和固定张量重建状态报告。
            输入主干包含l=2，头生成(B,9)物理对称张量。
    """
    session = ConversionSession(reference, target)
    with session.planning():
        session.common()
        session.so3_linear(reference.l2_linear, target.l2_linear)
    return session.finish(
        source_constant=_uma_constants, target_constant=_uma_constants
    )


__all__ = [
    "build_neighborlist",
    "convert_atomic_data",
    "convert_output",
    "convert_dataset_output",
    "convert_weights",
    "convert_so2_module",
    "convert_energy_block",
    "convert_dataset_head",
    "convert_dataset_model",
    "convert_gradient_model",
    "convert_linear_force_head",
    "convert_stress_head",
    "verify_conversion",
]
