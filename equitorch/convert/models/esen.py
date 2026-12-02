r"""eSEN固定来源的径向、局部块及多头物理模型转换。

来源为 [FAIR-Chem eSEN 源码](https://github.com/FAIR-Chem/fairchem/tree/977a80328f2be44649b414a9907a1d6ef2f81e95/src/fairchem/core/models/esen)。
独立组件通过map函数登记会话，convert函数提交状态。
from_reference读取实际主干、DeNS和输出头配置，构造原生模型并继承参数训练属性。
图准备、来源系数基及头输出schema通过各自入口连接，验证显式记录观测与导数范围。
"""

from ..base.session import ConversionSession
from ..base.report import ConversionError
from ..modules.grid import map_spherical_grid
from .equiformer import angular_constant


def convert_rank2_head(reference, target):
    r"""转换实际来源二阶头及其学习参数。

    Args:
        reference (torch.nn.Module): 原始Rank2SymmetricTensorHead。
        target (torch.nn.Module): 匹配配置的ESENRank2Head。

    Returns:
        ConversionReport: 头参数与固定角向/分解状态的覆盖报告，完成目标加载。

    Raises:
        ValueError: 来源模块身份不属于指定二阶头。

    Note:
        decompose、端点嵌入、池化和节点数尺度须匹配。
        分解分支分别输出(B,1)标量、(B,5)五分量系数及(B,9)合成张量，
        非分解分支保留来源(3*B,3)布局。
        分量非线性及角向计算图沿该来源头的定义，旋转性质由头本身的作用律判断。
    """
    if (type(reference).__module__, type(reference).__name__) != (
        "fairchem.core.models.esen.nn.rank2",
        "Rank2SymmetricTensorHead",
    ):
        raise ValueError("Expected original eSEN rank2 head")
    session = ConversionSession(reference, target)
    with session.planning():
        map_rank2_head(session, reference, target)
    return session.finish(
        source_constant=angular_constant,
        target_constant=lambda name: (
            "Fixed harmonic/factorize definition"
            if name.startswith(("harmonics.", "quadrupole.", "reconstruction."))
            else angular_constant(name)
        ),
    )


def map_rank2_head(session, reference, target):
    r"""在外围多头会话登记二阶头的归一化及分量网络。

    Args:
        session (ConversionSession): 当前规划会话。
        reference (torch.nn.Module): 实际来源二阶头。
        target (torch.nn.Module): 匹配的原生二阶头。

    Note:
        分解分支登记scalar_MLP和irrep2_MLP，非分解分支登记r2tensor_MLP。
        输出名、端点策略、池化、归一化和实际标量层结构共同核对，
        状态提交由外围会话负责。
    """
    if (
        reference.lmax,
        reference.output_name,
        reference.decompose,
        reference.use_source_target_embedding,
        reference.avg_num_nodes,
        reference.block.edge_level,
        reference.block.extensive,
    ) != (
        target.lmax,
        target.output_name,
        target.decompose,
        target.use_source_target_embedding,
        target.avg_num_nodes,
        target.edge_level_mlp,
        target.extensive,
    ):
        raise ConversionError("eSEN rank2 declaration differs", session.report)
    session.spherical_norm(reference.sphharm_norm, target.sphharm_norm)
    if reference.xedge_layer_norm.eps != target.xedge_layer_norm.eps:
        raise ConversionError("eSEN rank2 scalar normalization differs", session.report)
    session.common(reference.xedge_layer_norm, target.xedge_layer_norm)
    for name in ("scalar_MLP", "irrep2_MLP") if target.decompose else ("r2tensor_MLP",):
        source_network, network = (
            getattr(reference.block, name),
            getattr(target, name),
        )
        _scalar_sequence(session, source_network, network)
        session.common(source_network, network)


def _scalar_sequence(session, source, target):
    """核对实际标量网络的运算结构。"""
    from torch import nn

    if len(source) != len(target):
        raise ConversionError("eSEN scalar network depth differs", session.report)
    for a, b in zip(source, target):
        if isinstance(a, nn.Linear) and isinstance(b, nn.Linear):
            valid = (a.in_features, a.out_features, a.bias is None) == (
                b.in_features,
                b.out_features,
                b.bias is None,
            )
        elif isinstance(a, nn.LayerNorm) and isinstance(b, nn.LayerNorm):
            valid = (a.normalized_shape, a.eps, a.elementwise_affine) == (
                b.normalized_shape,
                b.eps,
                b.elementwise_affine,
            )
        else:
            valid = type(a) is type(b) and getattr(a, "inplace", False) == getattr(
                b, "inplace", False
            )
        if not valid:
            raise ConversionError(
                "eSEN scalar activation/normalization policy differs", session.report
            )


def _envelope(session, source, target):
    p = float(target.p)
    if source.cutoff != target.r_max or (
        source.envelope.p,
        source.envelope.a,
        source.envelope.b,
        source.envelope.c,
    ) != (p, -(p + 1) * (p + 2) / 2, p * (p + 2), -p * (p + 1) / 2):
        raise ConversionError("eSEN envelope arithmetic differs", session.report)


def _gate(session, source, lmax, mmax, channels):
    from torch import nn
    from ...irreps import SphericalLayout

    expected = [
        degree - 1
        for degree, _, _ in SphericalLayout(lmax, mmax).components
        if degree > 0
    ]
    if (
        (source.lmax, source.mmax, source.num_channels) != (lmax, mmax, channels)
        or source.expand_index.detach().cpu().tolist() != expected
        or type(source.scalar_act) is not nn.SiLU
        or source.scalar_act.inplace
        or type(source.gate_act) is not nn.Sigmoid
    ):
        raise ConversionError("eSEN scalar gate policy differs", session.report)


def _normalization(session, source, target):
    from ...irreps import SphericalLayout

    degrees = [
        degree for degree, _, _ in SphericalLayout(source.lmax, source.lmax).components
    ]
    if target.scope == "higher":
        degrees = [degree - 1 for degree in degrees if degree > 0]
    if target.scope == "all" and source.expand_index.detach().cpu().tolist() != degrees:
        raise ConversionError(
            "eSEN normalization degree routing differs", session.report
        )
    session.spherical_norm(source, target)


def _plan(reference, target):
    session = ConversionSession(reference, target)
    with session.planning():
        if hasattr(target, "backbone"):
            map_model(session, reference, target)
        else:
            map_backbone(session, reference, target)
    return session


def _angular_basis(session, source):
    """用共享表示矩阵核对来源固定Jd定义，拒绝被修改的角度常量。"""
    import torch
    from ...core.rotation import RepresentationMatrix
    from ...irreps import SphericalLayout
    from ...nn.models.fairchem.common import global_basis_matrix

    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        ir = SphericalLayout(source.lmax, source.lmax).so3_irreps
        basis = global_basis_matrix(source.lmax)
        rotation = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
        expected = (
            basis @ RepresentationMatrix(ir, mmax=source.lmax)(rotation) @ basis.T
        )
    finally:
        torch.set_default_dtype(previous)
    for degree in range(source.lmax + 1):
        actual = getattr(source, f"Jd_{degree}").detach().cpu()
        block = (
            expected[degree**2 : (degree + 1) ** 2, degree**2 : (degree + 1) ** 2]
            * (-1) ** degree
        )
        budget = 1e-10 if actual.dtype == torch.float64 else 2e-6
        if actual.shape != block.shape or torch.linalg.vector_norm(
            actual.double() - block
        ) > budget * (1 + torch.linalg.vector_norm(block)):
            raise ConversionError("eSEN fixed angular basis differs", session.report)


def map_backbone(session, source, target):
    r"""登记原始主干的构造策略、参数及固定数值状态。

    Args:
        session (ConversionSession): 当前规划会话。
        source (torch.nn.Module): 实际eSEN_Backbone或eSEN_DeNS_Backbone。
        target (torch.nn.Module): 匹配配置的ESENBackbone或ESENDeNSBackbone。

    Note:
        核对角阶/频率、通道、径向定义、嵌入、固定Jd、局部块、归一化与去噪条件。
        节点特征采用(N,(L+1)^2,C)，局部值采用(E,D_M,C)。
        目标全局基由其构造声明，局部和全局网格分别按相应基映射。
    """
    if (type(source).__module__, type(source).__name__) not in (
        ("fairchem.core.models.esen.esen", "eSEN_Backbone"),
        ("fairchem.core.models.esen.esen_dens", "eSEN_DeNS_Backbone"),
    ):
        raise ConversionError("Expected original eSEN backbone", session.report)
    _angular_basis(session, source)
    for name in (
        "max_num_elements",
        "sphere_channels",
        "lmax",
        "mmax",
        "grid_resolution",
        "cutoff",
        "edge_channels",
        "distance_function",
        "num_distance_basis",
        "direct_forces",
        "regress_forces",
        "regress_stress",
        "num_layers",
        "hidden_channels",
        "norm_type",
        "act_type",
        "mlp_type",
        "use_envelope",
        "activation_checkpointing",
    ):
        if getattr(source, name) != getattr(target, name):
            raise ConversionError(
                f"eSEN backbone declaration differs at {name}", session.report
            )
    for name in ("sphere_embedding", "source_embedding", "target_embedding"):
        for option in (
            "padding_idx",
            "max_norm",
            "norm_type",
            "scale_grad_by_freq",
            "sparse",
        ):
            if getattr(getattr(source, name), option) != getattr(
                getattr(target, name), option
            ):
                raise ConversionError("eSEN embedding policy differs", session.report)
        session.common(getattr(source, name), getattr(target, name))
    if hasattr(source, "force_embedding") != hasattr(target, "force_embedding"):
        raise ConversionError("eSEN force conditioning policy differs", session.report)
    if hasattr(source, "force_embedding"):
        session.so3_linear(source.force_embedding, target.force_embedding)
        if (
            target.force_harmonics.l_max != source.lmax
            or target.force_harmonics.normalization != "component"
            or not target.force_harmonics.normalize_input
        ):
            raise ConversionError("eSEN force angular encoding differs", session.report)
        session.report.generate(
            session.target_name(target.force_harmonics, "_scales"),
            "Component-normalized force harmonics have fixed unit scales",
        )
    if source.distance_function == "bessel":
        map_bessel_basis(session, source.distance_expansion, target.distance_expansion)
    else:
        a, b = source.distance_expansion, target.distance_expansion
        if a.coeff != b.coeff:
            raise ConversionError("Gaussian exponent differs", session.report)
        session.constant_buffer(
            a, "offset", b, "offset", operation="actual Gaussian centers"
        )
    session.common(
        source.edge_degree_embedding.rad_func, target.edge_degree_embedding.rad_func
    )
    _scalar_sequence(
        session,
        source.edge_degree_embedding.rad_func.net,
        target.edge_degree_embedding.rad_func.net,
    )
    if (
        source.edge_degree_embedding.use_envelope
        != target.edge_degree_embedding.use_envelope
    ):
        raise ConversionError("eSEN initial envelope policy differs", session.report)
    if source.edge_degree_embedding.use_envelope:
        _envelope(
            session, source.edge_degree_embedding, target.edge_degree_embedding.envelope
        )
    if (
        source.edge_degree_embedding.rescale_factor
        != target.edge_degree_embedding.rescale_factor
    ):
        raise ConversionError("eSEN initial aggregation scale differs", session.report)
    for a, b in zip(source.blocks, target.blocks):
        map_block(session, a, b)
    _normalization(session, source.norm, target.norm)


def convert_weights(source, target):
    r"""向已构造的主干或物理模型加载完整来源状态。

    Args:
        source (torch.nn.Module): 实际来源主干或Hydra模型。
        target (torch.nn.Module): 与来源配置、训练属性和输出结构匹配的原生目标。

    Returns:
        ConversionReport: 覆盖全部声明状态的可执行参数映射报告。
            完整模型需要时记录来源输出schema元数据。

    Note:
        target具有backbone时规划整模型，否则规划独立主干。
        需要从实际配置自动构造目标时使用from_reference。
    """
    session = _plan(source, target)
    report = session.finish(
        source_constant=lambda name: (
            "Fixed source angular basis"
            if name.rsplit(".", 1)[-1].startswith("Jd_")
            else angular_constant(name)
        ),
        target_constant=lambda name: (
            "Fixed canonical rotation representation"
            if "rotation." in name
            else (
                "Actual persistent Gaussian exponent validated against source"
                if name.endswith("distance_expansion.coefficient")
                else (
                    "Fixed rank2 harmonic/factorize definition"
                    if any(
                        part in name
                        for part in (".harmonics.", ".quadrupole.", ".reconstruction.")
                    )
                    else angular_constant(name)
                )
            )
        ),
    )
    if hasattr(target, "backbone") and not getattr(
        target, "reference_schema_output", False
    ):
        target.reference_output_schema = _heads(source)[3]
        target.reference_pass_through = source.pass_through_head_outputs
    return report


def _heads(reference):
    energy, force, mode = None, None, "energy"
    schema = {}
    for name, head in reference.output_heads.items():
        kind = type(head).__name__
        if (type(head).__module__, kind) == (
            "fairchem.core.models.esen.nn.rank2",
            "Rank2SymmetricTensorHead",
        ):
            continue
        if type(head).__module__ not in (
            "fairchem.core.models.esen.esen",
            "fairchem.core.models.esen.esen_dens",
        ):
            raise ValueError("Unsupported eSEN output head")
        if kind in ("MLP_Energy_Head", "MLP_EFS_Head"):
            if energy is not None:
                raise ValueError("Declare exactly one energy head")
            energy = head
            schema["energy"] = name
            if kind == "MLP_EFS_Head":
                mode = "gradient"
                schema.update(forces=name, stress=name)
        elif kind in ("Linear_Force_Head", "Linear_Force_Head_DeNS"):
            force = head
            schema["forces"] = name
        else:
            raise ValueError("Unsupported eSEN output head")
    if (energy is None and force is not None) or (
        mode == "gradient" and force is not None
    ):
        raise ValueError("Unsupported eSEN head combination")
    if energy is None:
        mode = "rank2"
    if force is not None:
        mode = "direct"
    return energy, force, mode, schema


def map_model(session, reference, target):
    r"""在外围会话连接来源主干与具名物理头。

    Args:
        session (ConversionSession): 当前规划会话。
        reference (torch.nn.Module): 具有backbone及output_heads的原始HydraModel。
        target (torch.nn.Module): 匹配的ESENModel、ESENDeNSModel或ESENHydraModel。

    Note:
        具名Hydra目标的头名、顺序及包装策略须匹配来源。
        单能量/直接力/梯度读出及DeNS支路按其实际配置登记，
        提交由外围会话负责。
    """
    from ...nn.models.esen import ESENHydraModel

    if isinstance(target, ESENHydraModel):
        if tuple(reference.output_heads) != tuple(target.output_heads):
            raise ConversionError("eSEN head names or order differ", session.report)
        map_backbone(session, reference.backbone, target.backbone)
        for name, head in target.output_heads.items():
            source_head = reference.output_heads[name]
            if _head_kind(source_head) == "rank2":
                map_rank2_head(session, source_head, head)
            else:
                _map_readout(session, source_head, head)
        return
    energy, force, mode, _ = _heads(reference)
    if mode != target.mode or getattr(energy, "reduce", "sum") != target.reduce:
        raise ConversionError("eSEN physical output policy differs", session.report)
    map_backbone(session, reference.backbone, target.backbone)
    session.common(energy.energy_block, target.energy_block)
    _scalar_sequence(session, energy.energy_block, target.energy_block)
    if mode == "gradient" and (
        energy.regress_forces != reference.backbone.regress_forces
        or energy.regress_stress != reference.backbone.regress_stress
        or energy.regress_forces != target.regress_forces
        or energy.regress_stress != target.regress_stress
    ):
        raise ConversionError(
            "eSEN cached head regression policy differs", session.report
        )
    if force is not None:
        session.so3_linear(force.linear, target.force_linear)
    denoising_head = force if force is not None else energy
    if hasattr(denoising_head, "denoising_linear"):
        enabled = denoising_head.denoising_linear is not None
        if (
            hasattr(denoising_head, "denoising_pos")
            and denoising_head.denoising_pos != enabled
        ):
            raise ConversionError(
                "Inconsistent source denoising head state", session.report
            )
        if not hasattr(target, "denoising_pos") or target.denoising_pos != enabled:
            raise ConversionError("eSEN denoising head policy differs", session.report)
        if enabled:
            session.so3_linear(denoising_head.denoising_linear, target.denoising_linear)
    elif hasattr(target, "denoising_pos"):
        raise ConversionError("Unexpected eSEN denoising head", session.report)


def _head_kind(head):
    module, kind = type(head).__module__, type(head).__name__
    if (module, kind) == (
        "fairchem.core.models.esen.nn.rank2",
        "Rank2SymmetricTensorHead",
    ):
        return "rank2"
    if module not in (
        "fairchem.core.models.esen.esen",
        "fairchem.core.models.esen.esen_dens",
    ):
        raise ValueError("Unsupported eSEN output head")
    kinds = {
        "MLP_Energy_Head": "energy",
        "MLP_EFS_Head": "gradient",
        "Linear_Force_Head": "force",
        "Linear_Force_Head_DeNS": "force",
    }
    if kind not in kinds:
        raise ValueError("Unsupported eSEN output head")
    return kinds[kind]


def _make_readout(source, backbone):
    import torch
    from ...nn.models.esen import ESENReadout, ESENDeNSReadout, ESENRank2Head

    kind = _head_kind(source)
    if kind == "rank2":
        network = (
            source.block.scalar_MLP if source.decompose else source.block.r2tensor_MLP
        )
        return ESENRank2Head(
            backbone,
            source.output_name,
            source.decompose,
            source.block.edge_level,
            sum(isinstance(layer, torch.nn.Linear) for layer in network),
            source.use_source_target_embedding,
            source.block.extensive,
            source.avg_num_nodes,
        )
    readout = ESENDeNSReadout if hasattr(source, "denoising_linear") else ESENReadout
    options = {}
    if readout is ESENDeNSReadout:
        options["denoising_pos"] = source.denoising_linear is not None
    target = readout(backbone, kind, getattr(source, "reduce", "sum"), **options)
    if kind == "gradient":
        target.regress_forces = source.regress_forces
        target.regress_stress = source.regress_stress
    return target


def _map_readout(session, source, target):
    kind = _head_kind(source)
    if kind != target.mode or getattr(source, "reduce", "sum") != target.reduce:
        raise ConversionError("eSEN independent head policy differs", session.report)
    if kind in ("energy", "gradient"):
        _scalar_sequence(session, source.energy_block, target.energy_block)
        session.common(source.energy_block, target.energy_block)
    if kind == "gradient" and (
        source.regress_forces != target.regress_forces
        or source.regress_stress != target.regress_stress
    ):
        raise ConversionError(
            "eSEN independent gradient policy differs", session.report
        )
    if kind == "force":
        session.so3_linear(source.linear, target.force_linear)
    if hasattr(source, "denoising_linear"):
        enabled = source.denoising_linear is not None
        if (
            getattr(source, "denoising_pos", enabled) != enabled
            or not hasattr(target, "denoising_pos")
            or target.denoising_pos != enabled
        ):
            raise ConversionError("eSEN denoising head policy differs", session.report)
        if enabled:
            session.so3_linear(source.denoising_linear, target.denoising_linear)
    elif hasattr(target, "denoising_pos"):
        raise ConversionError("Unexpected eSEN denoising head", session.report)


def from_reference(reference):
    r"""从实际来源配置构造原生主干或多头模型并转换状态。

    Args:
        reference (torch.nn.Module): 原始eSEN主干、DeNS主干或公开HydraModel。

    Returns:
        tuple[torch.nn.Module, ConversionReport]: 原生模块及完整状态报告。
            单一能量链及可组合直接力头使用ESENModel或ESENDeNSModel，
            多能量、纯力、二阶或独立头模式使用ESENHydraModel。

    Note:
        构造使用来源首参数dtype/device，退出构造上下文后恢复默认dtype。
        Bessel频率按来源实际dtype及训练属性单独设置，Gaussian保留实际系数。
        参数冻结标志及具名头的training状态沿来源继承，输出schema随目标实例记录。
    """
    import torch
    from ...nn.models.esen import (
        ESENBackbone,
        ESENModel,
        ESENDeNSBackbone,
        ESENDeNSModel,
        ESENHydraModel,
    )

    whole = hasattr(reference, "output_heads")
    original = reference.backbone if whole else reference
    config = {
        name: getattr(original, name)
        for name in (
            "max_num_elements",
            "sphere_channels",
            "lmax",
            "mmax",
            "grid_resolution",
            "cutoff",
            "edge_channels",
            "distance_function",
            "num_distance_basis",
            "direct_forces",
            "regress_forces",
            "regress_stress",
            "num_layers",
            "hidden_channels",
            "norm_type",
            "act_type",
            "mlp_type",
            "use_envelope",
            "activation_checkpointing",
        )
    }
    parameter = next(original.parameters())
    previous = torch.get_default_dtype()
    torch.set_default_dtype(parameter.dtype)
    try:
        backbone_class = (
            ESENDeNSBackbone if hasattr(original, "force_embedding") else ESENBackbone
        )
        target = backbone_class(**config)
        if whole:
            kinds = [_head_kind(head) for head in reference.output_heads.values()]
            independent = (
                "rank2" in kinds
                or kinds.count("energy") + kinds.count("gradient") != 1
                or ("gradient" in kinds and "force" in kinds)
                or kinds.count("force") > 1
                or any(
                    head.training != reference.training
                    for head in reference.output_heads.values()
                )
            )
            if independent:
                target = ESENHydraModel(
                    target,
                    {
                        name: _make_readout(head, target)
                        for name, head in reference.output_heads.items()
                    },
                    reference.pass_through_head_outputs,
                )
            else:
                head, force, mode, schema = _heads(reference)
                denoising_head = force if force is not None else head
                if hasattr(denoising_head, "denoising_linear"):
                    target = ESENDeNSModel(
                        target,
                        mode,
                        getattr(head, "reduce", "sum"),
                        denoising_pos=denoising_head.denoising_linear is not None,
                    )
                else:
                    target = ESENModel(target, mode, getattr(head, "reduce", "sum"))
                target.reference_output_schema = schema
                target.reference_pass_through = reference.pass_through_head_outputs
    finally:
        torch.set_default_dtype(previous)
    backbone = target.backbone if whole else target
    if original.distance_function == "gaussian":
        backbone.distance_expansion.coeff = original.distance_expansion.coeff
    else:
        source_frequency = original.distance_expansion.rbf.frequencies
        backbone.distance_expansion.rbf.frequencies = torch.nn.Parameter(
            backbone.distance_expansion.rbf.frequencies.to(source_frequency.dtype),
            requires_grad=source_frequency.requires_grad,
        )
    target = target.to(parameter.device)
    planned = _plan(reference, target)
    for item in planned.report.transforms:
        if planned.report.target[item.target].trainable is None:
            continue
        flags = {planned.report.source[name].trainable for name in item.sources}
        if len(flags) != 1 or None in flags:
            raise ConversionError(
                "eSEN parameter map mixes trainability policies", planned.report
            )
        target.get_parameter(item.target).requires_grad_(flags.pop())
    report = convert_weights(reference, target)
    target.train(reference.training)
    if getattr(target, "reference_schema_output", False):
        target.backbone.train(original.training)
        for name, head in target.output_heads.items():
            head.train(reference.output_heads[name].training)
    return target, report


def convert_atomic_data(source, *, reference=None):
    r"""将来源图的周期字段组织为原生显式图。

    Args:
        source (Mapping | torch_geometric.data.Data): 含位置、元素、图归属、
            晶胞及预计算边/周期信息的来源输入。
        reference (torch.nn.Module | None): 实际来源主干或Hydra模型。
            启用otf_graph时通过该主干的真实generate_graph生成边及full字段。

    Returns:
        dict: 外层浅副本，unit_shifts=-cell_offsets，连续pos/cell引用来源张量。
            现算图更新edge_index、cell_offsets、atomic_numbers_full和batch_full。

    Note:
        图计数及其他任务字段按来源输入准备。邻居上限及距离并列政策由给定来源
        构图器执行，原生主干接收由此形成的显式图。
    """
    data = dict(source.to_dict() if hasattr(source, "to_dict") else source)
    if reference is not None:
        backbone = reference.backbone if hasattr(reference, "backbone") else reference
        if backbone.otf_graph:
            from torch_geometric.data import Data

            graph = backbone.generate_graph(
                source if hasattr(source, "to_dict") else Data(**data)
            )
            for name in (
                "edge_index",
                "cell_offsets",
                "atomic_numbers_full",
                "batch_full",
            ):
                data[name] = graph[name]
    data["unit_shifts"] = -data["cell_offsets"]
    return data


def convert_output(output, target):
    r"""按目标记录的来源基与头schema组织结果。

    Args:
        output (dict): 原生主干或完整模型输出。
        target (torch.nn.Module): 来自相应转换/构造的原生目标及其来源schema元数据。

    Returns:
        dict: 独立主干的新映射中，node_embedding(N,D,C)左乘coefficient_basis。
            简单物理模型将total_energy组织为来源energy并恢复具名头或展开形式。
            reference_schema_output目标直接返回其原输出对象。

    Note:
        物理向量及二阶量按实际头求值，输出组织沿来源字段和对象结构执行。
    """
    import torch

    if getattr(target, "reference_schema_output", False):
        return output

    if not hasattr(target, "reference_output_schema"):
        return {
            **output,
            "node_embedding": torch.matmul(
                target.coefficient_basis.to(output["node_embedding"]),
                output["node_embedding"],
            ),
        }
    result = {}
    for name, value in output.items():
        if name == "node_embedding":
            continue
        key = "energy" if name == "total_energy" else name
        if target.reference_pass_through:
            result[key] = value
        else:
            result.setdefault(target.reference_output_schema[key], {})[key] = value
    return result


def verify_conversion(
    reference,
    target,
    data,
    *,
    conversion=None,
    parameter_check=None,
    parameter_hvp_projections=3,
    seed=0,
    atol=None,
    rtol=None,
):
    r"""比较实际公开输出、位置导数及来源参数坐标中的导数。

    Args:
        reference (torch.nn.Module): 原始主干或Hydra模型。
        target (torch.nn.Module): 已转换的原生目标。
        data (Mapping | torch_geometric.data.Data): 来源图输入，含浮点pos及相应任务字段。
        conversion (ConversionReport | None): 参数报告，给出时建立自动参数梯度、
            输入–参数混合及参数HVP检查。
        parameter_check (Callable | None): 显式参数检查回调，与conversion择一。
        parameter_hvp_projections (int): 自动参数检查的方向数，缺省为3。
        seed (int): 来源和目标随机边坐标架的共同种子。
        atol (float | None): 每表示向量的绝对误差预算。
        rtol (float | None): 相应参考范数的相对误差预算。

    Returns:
        VerificationReport: 按主干或具名头解析的必需输出、位置梯度/HVP，
            及声明时的参数观测。多头报告合并比较项并保留共同scope及未检查原因。

    Raises:
        ValueError: 同时提供conversion与parameter_check。

    Note:
        求值重建当前图和来源输出schema，按调用保存/恢复各模块训练状态。
        需要来源梯度头的参数二阶观测时，使用实际来源一阶结果的收敛有限差分，
        其余支路按解析AD处理。二阶头的来源等价性与旋转作用律分别检查。
    """
    import torch
    from ..base.verification import (
        verify_pair,
        clone_data,
        parameter_gradient_check,
        required_output_objective,
    )

    if conversion is not None and parameter_check is not None:
        raise ValueError("Declare conversion or parameter_check")
    data = dict(data.to_dict() if hasattr(data, "to_dict") else data)
    whole = hasattr(target, "backbone")
    hydra = getattr(target, "reference_schema_output", False)
    schema = {}
    if hydra:
        for name, head in reference.output_heads.items():
            if hasattr(head, "output_name"):
                fields = [head.output_name]
                if head.decompose:
                    fields = [
                        head.output_name + "_isotropic",
                        head.output_name + "_anisotropic",
                        head.output_name,
                    ]
            elif hasattr(head, "energy_block"):
                fields = ["energy"]
                if type(head).__name__ == "MLP_EFS_Head":
                    if head.regress_forces or head.regress_stress:
                        fields.append("forces")
                    if head.regress_stress:
                        fields.append("stress")
            else:
                fields = ["forces"]
            for field in fields:
                key = (
                    field if reference.pass_through_head_outputs else name + "/" + field
                )
                schema[key] = (
                    name,
                    field,
                    hasattr(head, "output_name") and not head.decompose,
                )
    outputs = {"node_embedding": (1,)}
    if hydra:
        outputs = {
            key: () if field == "energy" else (-1,)
            for key, (_, field, _) in schema.items()
        }
    elif whole:
        outputs = {"total_energy": ()}
        if target.mode == "direct" or (
            target.mode == "gradient" and target.backbone.regress_forces
        ):
            outputs["forces"] = (-1,)
        if target.mode == "gradient" and target.backbone.regress_stress:
            outputs.update(forces=(-1,), stress=(-1,))
    devices = [data["pos"].device.index or 0] if data["pos"].is_cuda else []

    def call(model, position, native=False, keep_graph=False):
        states = {module: module.training for module in model.modules()}
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(seed)
            for index in devices:
                torch.cuda.default_generators[index].manual_seed(seed)
            if keep_graph:
                model.train()
            try:
                inputs = clone_data(data)
                inputs["pos"] = position
                if native:
                    inputs = convert_atomic_data(inputs, reference=reference)
                else:
                    backbone = reference.backbone if whole else reference
                    if (
                        backbone.otf_graph
                        or hasattr(backbone, "force_embedding")
                        or hydra
                    ):
                        from torch_geometric.data import Data

                        inputs = Data(**inputs)
                result = model(inputs)
                if hydra:
                    observed = {}
                    for key, (name, field, reshape) in schema.items():
                        tensor = (
                            result[field]
                            if reference.pass_through_head_outputs
                            else result[name][field]
                        )
                        observed[key] = tensor.reshape(-1, 9) if reshape else tensor
                    return observed
                if not whole:
                    return convert_output(result, model) if native else result
                if native:
                    return {name: result[name] for name in outputs}
                if not reference.pass_through_head_outputs:
                    result = {
                        key: value
                        for head in result.values()
                        for key, value in head.items()
                    }
                return {
                    ("total_energy" if key == "energy" else key): value
                    for key, value in result.items()
                }
            finally:
                for module, mode in states.items():
                    module.training = mode

    derivative_head = whole and not hydra and target.mode == "gradient"
    noisy = data.get("denoising_pos_forward", False)
    if not hydra and hasattr(target, "denoising_pos") and noisy:
        derivative_head = False
    groups = {"outputs": outputs}
    if hydra and conversion is not None:
        groups = {}
        for key, axes in outputs.items():
            groups.setdefault(schema[key][0], {})[key] = axes

    reports = {}
    for group, selected in groups.items():
        check = parameter_check
        if conversion is not None:
            numerical_source = derivative_head
            if hydra:
                head = target.output_heads[group]
                numerical_source = getattr(head, "mode", None) == "gradient" and not (
                    hasattr(head, "denoising_pos") and noisy
                )
            check = parameter_gradient_check(
                conversion,
                reference,
                target,
                variable=data["pos"],
                reference_objective=lambda module, value, selected=selected: (
                    required_output_objective(
                        call(module, value, keep_graph=True), selected
                    )
                ),
                target_objective=lambda module, value, selected=selected: (
                    required_output_objective(call(module, value, True, True), selected)
                ),
                parameter_hvp_projections=parameter_hvp_projections,
                seed=seed,
                reference_second_order=(
                    "finite_difference" if numerical_source else "autograd"
                ),
                reference_fd_dtype=(data["pos"].dtype if numerical_source else None),
            )
        key = "total_energy" if whole else "node_embedding"
        scalar_energy = whole
        if hydra:
            energies = [name for name in selected if schema[name][1] == "energy"]
            key = energies[0] if energies else next(iter(selected))
            scalar_energy = bool(energies)
        reports[group] = verify_pair(
            reference,
            target,
            variable=data["pos"],
            outputs=selected,
            loss_key=key,
            reference_call=lambda value: call(reference, value),
            target_call=lambda value: call(target, value, True),
            reference_energy=lambda value: call(reference, value, keep_graph=True),
            target_energy=lambda value: call(target, value, True, True),
            energy_is_scalar=scalar_energy,
            parameter_check=check,
            seed=seed,
            atol=atol,
            rtol=rtol,
        )
    if len(reports) == 1:
        return next(iter(reports.values()))
    from ..base.verification import VerificationReport

    merged = VerificationReport()
    merged.scope = set.intersection(*(report.scope for report in reports.values()))
    for group, report in reports.items():
        merged.comparisons.update(
            {group + "/" + name: value for name, value in report.comparisons.items()}
        )
        merged.not_checked.update(
            {group + "/" + name: value for name, value in report.not_checked.items()}
        )
    merged.derivative_objective = " + ".join(
        report.derivative_objective for report in reports.values()
    )
    merged.parameter_objective = " + ".join(
        report.parameter_objective for report in reports.values()
    )
    return merged


def map_bessel_basis(session, source, target):
    r"""登记当前无量纲Bessel频率及固定幅值定义。

    Args:
        session (ConversionSession): 当前规划会话。
        source (torch.nn.Module): 实际来源EnvelopedBesselBasis。
        target (torch.nn.Module): 匹配的原生EnvelopedBesselBasis。

    Note:
        核对inv_cutoff、sqrt(2/cutoff^3)、p=5和频率形状，
        使用当前frequencies参数值。正距离(E,)映射为(E,K)不变径向特征。
    """
    import math
    from ...nn.models.esen import EnvelopedBesselBasis

    if type(
        source
    ).__module__ != "fairchem.core.models.esen.nn.radial" or not isinstance(
        target, EnvelopedBesselBasis
    ):
        raise ConversionError("Expected original eSEN Bessel basis", session.report)
    if (
        source.inv_cutoff != 1 / target.cutoff
        or source.rbf.norm_const != math.sqrt(2 / target.cutoff**3)
        or source.envelope.p != 5
        or source.rbf.frequencies.shape != target.rbf.frequencies.shape
    ):
        raise ConversionError("eSEN Bessel declaration differs", session.report)
    session.common(source, target)


def convert_bessel_basis(source, target):
    r"""提交独立Bessel组件的参数及固定定义映射。

    Args:
        source (torch.nn.Module): 实际来源EnvelopedBesselBasis。
        target (torch.nn.Module): 相同基数与cutoff的原生组件。

    Returns:
        ConversionReport: 完整状态覆盖及当前频率参数坐标报告。

    Note:
        输入距离为正，零距离遵循来源直接商的未定义域。
    """
    session = ConversionSession(source, target)
    with session.planning():
        map_bessel_basis(session, source, target)
    return session.finish(
        source_constant=lambda name: None, target_constant=lambda name: None
    )


def map_block(session, source, target):
    r"""在同一会话登记双残差块的局部消息和全局前馈。

    Args:
        session (ConversionSession): 当前规划会话。
        source (torch.nn.Module): 实际来源eSEN残差块。
        target (torch.nn.Module): 匹配策略及系数基的原生ESENBlock。

    Note:
        核对前置归一化、两次SO(2)卷积、门或球面激活、包络及全局前馈。
        局部网格与全局网格按各自坐标和integral规范转移实际矩阵，
        全局网格还包含目标声明的固定基变换。外围负责状态提交。
    """
    _normalization(session, source.norm_1, target.norm_1)
    _normalization(session, source.norm_2, target.norm_2)
    for name in ("so2_conv_1", "so2_conv_2"):
        map_so2_convolution(
            session, getattr(source.edge_wise, name), getattr(target.edge_wise, name)
        )
    if source.edge_wise.act_type != target.edge_wise.act_type:
        raise ConversionError("eSEN edge activation differs", session.report)
    if source.edge_wise.use_envelope != target.edge_wise.use_envelope:
        raise ConversionError("eSEN envelope differs", session.report)
    if source.edge_wise.use_envelope:
        _envelope(session, source.edge_wise, target.edge_wise.envelope)
    if source.edge_wise.act_type == "gate":
        _gate(
            session,
            source.edge_wise.act,
            source.lmax,
            source.mmax,
            source.edge_wise.hidden_channels,
        )
    if source.edge_wise.act_type == "s2":
        from torch import nn

        if (
            type(source.edge_wise.act.scalar_act) is not nn.SiLU
            or type(source.edge_wise.act.s2_act.act) is not nn.SiLU
            or source.edge_wise.act.scalar_act.inplace
            or source.edge_wise.act.s2_act.act.inplace
        ):
            raise ConversionError("eSEN spherical activation differs", session.report)
        map_spherical_grid(
            session,
            source.edge_wise.SO3_grid["lmax_mmax"],
            target.edge_wise.act.network.projection,
            storage="coefficient_last",
            normalization="integral",
        )
    if hasattr(source.atom_wise, "grid_mlp"):
        if not hasattr(target.atom_wise, "network"):
            raise ConversionError("eSEN feedforward differs", session.report)
        session.common(source.atom_wise.grid_mlp, target.atom_wise.network.activation)
        _scalar_sequence(
            session, source.atom_wise.grid_mlp, target.atom_wise.network.activation
        )
        map_spherical_grid(
            session,
            source.atom_wise.SO3_grid["lmax_lmax"],
            target.atom_wise.network.projection,
            storage="coefficient_last",
            normalization="integral",
            basis=target.atom_wise.coefficient_basis,
        )
    else:
        if not hasattr(target.atom_wise, "so3_linear_1"):
            raise ConversionError("eSEN feedforward differs", session.report)
        session.common(source.atom_wise.scalar_mlp, target.atom_wise.scalar_mlp)
        _gate(
            session,
            source.atom_wise.act,
            source.lmax,
            source.lmax,
            source.atom_wise.hidden_channels,
        )
        _scalar_sequence(
            session, source.atom_wise.scalar_mlp, target.atom_wise.scalar_mlp
        )
        for name in ("so3_linear_1", "so3_linear_2"):
            session.so3_linear(
                getattr(source.atom_wise, name), getattr(target.atom_wise, name)
            )


def convert_block(source, target):
    r"""提交独立双残差块的学习参数及固定状态。

    Args:
        source (torch.nn.Module): 实际来源残差块。
        target (torch.nn.Module): 按同一通道、几何及非线性策略构造的原生块。

    Returns:
        ConversionReport: 完整参数与固定状态覆盖报告。

    Note:
        degree路由及网格采样元数据在结构验证后按其角色登记。
        独立前向还需按两端系数基提供节点、边、径向值及几何矩阵。
    """
    session = ConversionSession(source, target)
    with session.planning():
        map_block(session, source, target)
    return session.finish(
        source_constant=lambda name: (
            "Declared coefficient degree routing"
            if name.endswith("expand_index")
            else None
        ),
        target_constant=lambda name: (
            "Declared fixed grid sampling metadata"
            if name.rsplit(".", 1)[-1] in ("points", "quadrature_weights")
            else None
        ),
    )


def map_so2_convolution(session, source, target):
    r"""登记来源零频矩阵、正频复矩阵及径向网络。

    Args:
        session (ConversionSession): 当前规划会话。
        source (torch.nn.Module): 原始eSEN的SO2_Convolution实例。
        target (torch.nn.Module): 匹配配置的ESENSO2Convolution。

    Note:
        核对L/M、输入输出通道、内部权重、extra零频和径向层宽。
        来源mappingReduced须与声明的l_major到m_block路由及频率副本数一致。
        来源输入(E,D_M,C_in)和系数输出(E,D_M,C_out)采用保留域l_major，
        原生采用m_block。以P=mappingReduced.to_m连接x_native=P*x_source和
        y_source=P.T*y_native，按配置另返回(E,S)零频值，其槽位保持。
        来源内部权重模式仍传首轴为E的x_edge以取得边数。
    """
    from ...nn.models.esen import ESENSO2Convolution
    from ...irreps import SphericalLayout
    import torch

    if (type(source).__module__, type(source).__name__) != (
        "fairchem.core.models.esen.nn.so2_layers",
        "SO2_Convolution",
    ) or not isinstance(target, ESENSO2Convolution):
        raise ConversionError(
            "Expected original eSEN and native ESENSO2Convolution", session.report
        )
    for name in (
        "sphere_channels",
        "m_output_channels",
        "lmax",
        "mmax",
        "internal_weights",
        "extra_m0_output_channels",
    ):
        if getattr(source, name) != getattr(target, name):
            raise ConversionError(
                f"eSEN SO2 declaration differs at {name}", session.report
            )
    expected = target.edge_channels_list
    if not target.internal_weights:
        expected = expected + [target.rad_func.net[-1].out_features]
    if source.edge_channels_list != expected:
        raise ConversionError("eSEN radial widths differ", session.report)
    l_layout = SphericalLayout(source.lmax, source.mmax)
    order = [
        l_layout.components.index(label)
        for label in target.coefficient_layout.components
    ]
    expected_matrix = torch.eye(l_layout.dim).index_select(0, torch.tensor(order))
    if not torch.equal(
        source.mappingReduced.to_m.detach().cpu(), expected_matrix
    ) or list(source.mappingReduced.m_size) != list(
        target.coefficient_layout.order_multiplicities
    ):
        raise ConversionError("eSEN local coefficient routing differs", session.report)
    session.common(source, target)
    if source.rad_func is not None:
        _scalar_sequence(session, source.rad_func.net, target.rad_func.net)
    for original, native in zip(source.so2_m_conv, target.so2_m_conv):
        session.so2_blocks([original], native.fc)


def convert_so2_convolution(source, target):
    r"""提交独立局部卷积的完整状态映射。

    Args:
        source (torch.nn.Module): 原始eSEN的SO2_Convolution。
        target (torch.nn.Module): 按相同配置构造的原生ESENSO2Convolution。

    Returns:
        ConversionReport: 覆盖零频、正频、径向和固定路由的参数转换报告。
    """
    session = ConversionSession(source, target)
    with session.planning():
        map_so2_convolution(session, source, target)
    return session.finish(
        source_constant=lambda name: None, target_constant=lambda name: None
    )
