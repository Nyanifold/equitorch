r"""QHFlow2的轨道条件、球面主干与矩阵读出状态转换。

来源为 [QHFlow2 原始实现](https://github.com/seongsukim-ml/QHFlow2/blob/67af4bfe499459039cd2a9b4b3cd7ff3dbc04bd5/src/models/QHFlow2_equivariant.py)。
支持实际QHFlow2_order_fixed与QHFlow2_O3，按固定轨道模板、来源CG数值及
参数尺度构造映射。输入保持消息端点并规范pair，验证联合全部连续条件。
"""

import math

import torch

from ...irreps import IrrepsLayout
from ...nn.models.qhflow2 import QHFlow2
from ..base.session import ConversionSession
from .qhnet import _linear, _norm, _tp, _scalar, OrbitalExpansionConversionPlan
from .esen import _scalar_sequence, _normalization, _gate, _angular_basis, _envelope
from ..modules.so2_snapshot import map_so2_module


def _matrix_condition(session, source, target):
    """把实际矩阵缩并路径映射到固定 CG 投影后的标量矩阵。"""
    channels = target.linear.out_features
    if [(m, ir.l) for m, ir in source.irrep_in_1] != [(3, 0), (2, 1), (1, 2)]:
        raise ValueError("QHFlow2 matrix orbital declarations differ")
    if not source.use_bias or len(source.instructions) != 3:
        raise ValueError("QHFlow2 requires the declared three scalar contraction paths")
    identity = torch.eye(196, dtype=torch.float64).reshape(196, 14, 14)
    # 从实际路径、实际耦合常量产生逐路径投影，保留全部独立权重。
    source_columns = []
    blocks = list(source.irrep_in_1.slices())
    for ins in source.instructions:
        a, b, out, l1, l2, l3, (mu1, mu2, mu3) = ins
        if (out, l3, mu3) != (0, 0, channels):
            raise ValueError("Matrix conditioning must output scalars")
        matrix = identity[:, blocks[a], blocks[b]].reshape(
            196, mu1, 2 * l1 + 1, mu2, 2 * l2 + 1
        )
        cg = getattr(source, f"_cg_{l1}_{l2}_{l3}").detach().cpu().double()
        source_columns.append(torch.einsum("buivj,ijk->buvk", matrix, cg).flatten(1))
    original = torch.cat(source_columns, dim=-1)
    with torch.no_grad():
        matrix = target.order.mul_ir_to_ir_mul(identity)
        matrix = target.order.mul_ir_to_ir_mul(matrix.mT).mT
        basis = matrix.flatten(-2) @ target.product.to_irreps.detach().cpu().double().T
        basis = basis[:, list(target.scalars.plan.source_indices)]
    transform = original.T @ basis
    residual = original - basis @ transform.T
    if torch.linalg.vector_norm(residual) > 2e-6:
        raise ValueError("Matrix conditioning CG constants leave the scalar subspace")
    count = source.path_counts.detach().cpu().double().item()
    if not math.isfinite(count) or count <= 0:
        raise ValueError(
            "Matrix conditioning path normalization must be finite and positive"
        )
    shapes = tuple((ins[-1][0], ins[-1][1]) for ins in source.instructions)

    def weight(value):
        offset, parts = 0, []
        for first, second in shapes:
            size = first * second * channels
            parts.append(
                value[offset : offset + size].reshape(channels, first * second)
            )
            offset += size
        return torch.cat(parts, dim=-1) @ transform.to(value) / count

    session.add(
        session.source_name(source, "path_weights"),
        session.target_name(target.linear, "weight"),
        operation="actual scalar CG path projection and path-count normalization",
        transform=weight,
    )
    session.add(
        session.source_name(source, "bias_weights"),
        session.target_name(target, "bias_paths"),
        operation="independent per-path scalar biases and path-count normalization",
        transform=lambda value: value.reshape(3, channels).T / count,
    )


def _radial_head(session, source, target, head):
    """读取当前来源无法 TorchScript 化的 shifted-softplus 全局常量。"""
    from ...core.scalar_functions import shifted_softplus

    if tuple(source.hs) != target.widths:
        raise ValueError("QHFlow2 normalized radial widths differ")
    for index, layer in enumerate(target):
        original = source[index]
        if (original.var_in, original.var_out) != (
            layer.variance_in,
            layer.variance_out,
        ):
            raise ValueError("QHFlow2 scalar variance differs")
        if (original.act is None) != (layer.activation is None):
            raise ValueError("QHFlow2 scalar activation placement differs")
        if original.act is not None:
            function = original.act.f
            if (function.__module__, function.__name__) != (
                "models.modules",
                "shifted_softplus",
            ):
                raise ValueError("Expected current QHFlow2 shifted softplus")
            if function.__globals__.get("_LOG2") != math.log(2.0):
                raise ValueError("Source shifted softplus offset differs")
            gain = 1.0 if original.act._is_id else original.act.cst
            if (
                layer.activation.activation is not shifted_softplus
                or gain != layer.activation.scale
            ):
                raise ValueError("Normalized shifted softplus scale differs")
        transform = head if index == len(target) - 1 else None
        session.add(
            session.source_name(original, "weight"),
            session.target_name(layer, "weight"),
            operation="normalized radial channel paths" if transform else "identity",
            transform=transform,
        )


def _tensor_product(session, source, target):
    """迁移路径权重和来源实际保存的固定 CG。"""
    plan = _tp(session, source, target)
    for backend in (target.backend._tp, target.backend._tp_shared):
        for name, value in backend.named_buffers():
            parent, _, member = name.rpartition(".")
            if member.startswith("_w3j_"):
                original = source.get_buffer(name)
                if original.shape != value.shape:
                    raise ValueError("QHFlow2 actual CG shapes differ")
                session.constant_buffer(
                    source.get_submodule(parent),
                    member,
                    backend.get_submodule(parent),
                    member,
                    operation="actual serialized CG coefficients",
                )
    return plan


def _orbital_constants(session, source, target):
    """由来源固定 CG 表装配轨道 Factorize 的实际矩阵。"""
    left, right = [IrrepsLayout(factor) for factor in target.factors]
    output = IrrepsLayout(target.factorize.irreps_out)
    matrix = torch.zeros(output.dim, left.dim * right.dim, dtype=torch.float64)
    for path in target.product_plan.copy_paths:
        first, second = [
            layout.blocks[index]
            for layout, index in zip((left, right), path.input_blocks)
        ]
        last = output.blocks[path.output_block]
        cg = (
            source.get_buffer(f"_cg_{first.irrep.l}_{second.irrep.l}_{last.irrep.l}")
            .detach()
            .cpu()
            .double()
        )
        first_index = (
            first.start
            + torch.arange(first.irrep.dim) * first.multiplicity
            + path.input_copies[0]
        )
        second_index = (
            second.start
            + torch.arange(second.irrep.dim) * second.multiplicity
            + path.input_copies[1]
        )
        rows = (
            last.start
            + torch.arange(last.irrep.dim) * last.multiplicity
            + path.output_copy
        )
        columns = (first_index[:, None] * right.dim + second_index).flatten()
        matrix[rows[:, None], columns[None, :]] = cg.flatten(0, 1).T * math.sqrt(
            last.irrep.dim
        )
    session.constant_buffer(
        source,
        "_cg_0_0_0",
        target.factorize,
        "to_irreps",
        operation="assemble orbital product matrix from actual source fixed CG tables",
        transform=lambda anchor: matrix.to(device=anchor.device),
    )


def _block(session, source, target, *, pair=False):
    """复用现有归一化、SO(2) 和 SO(3) 线性的转换计划。"""
    for name in ("norm_1", "norm_2"):
        _normalization(session, getattr(source, name), getattr(target, name))
    for name in ("so2_conv_1", "so2_conv_2"):
        map_so2_module(
            session, getattr(source.edge_wise, name), getattr(target.edge_wise, name)
        )
    expected = [degree - 1 for degree, _, _ in target.edge_wise.act.plan.components[1:]]
    if source.edge_wise.act.expand_index.cpu().tolist() != expected:
        raise ValueError("QHFlow2 local scalar gate degree routing differs")
    _gate(session, source.atom_wise.act, 4, 4, target.atom_wise.hidden_channels)
    _envelope(session, source.edge_wise, target.edge_wise.envelope)
    if pair:
        for name in ("fc1", "fc2"):
            _scalar(
                session,
                getattr(source.edge_wise, name),
                getattr(target.edge_wise, name),
            )
    session.common(source.atom_wise.scalar_mlp, target.atom_wise.scalar_mlp)
    _scalar_sequence(session, source.atom_wise.scalar_mlp, target.atom_wise.scalar_mlp)
    for name in ("so3_linear_1", "so3_linear_2"):
        session.so3_linear(
            getattr(source.atom_wise, name), getattr(target.atom_wise, name)
        )


def _conversion_session(reference, target):
    """为完整模型建立结构和参数映射计划。"""
    session = ConversionSession(reference, target)
    with session.planning():
        if type(reference).__name__ not in ("QHFlow2_order_fixed", "QHFlow2_O3"):
            raise ValueError(
                "Expected the current corrected spectral QHFlow2 reference"
            )
        for name, value in target.config.items():
            actual = (
                type(reference).__name__ == "QHFlow2_O3"
                if name == "o3"
                else getattr(reference, name)
            )
            if value != actual:
                raise ValueError(f"QHFlow2 configuration differs at {name}")
        if target.config["o3"] and not torch.equal(
            reference.ao_parity.detach().cpu(), target.ao_parity.detach().cpu()
        ):
            raise ValueError("QHFlow2 physical orbital inversion parity differs")
        if reference.order != 4 or reference.basis != "def2-svp":
            raise ValueError("QHFlow2 matrix heads require L=4 and def2-svp")
        for name in (
            "contraction_layer_H",
            "contraction_layer_H_init",
            "contraction_layer_S",
        ):
            if hasattr(target, name):
                _matrix_condition(
                    session, getattr(reference, name), getattr(target, name)
                )
        session.common(reference.norm, target.norm)
        source, native = reference.node_attr_backbone, target.node_attr_backbone
        _angular_basis(session, source)
        if (
            source.ff_type != "spectral"
            or source.act_type != "gate"
            or source.otf_graph
        ):
            raise ValueError("Expected explicit-graph spectral QHFlow2 backbone")
        for name in (
            "sphere_embedding",
            "charge_embedding",
            "spin_embedding",
            "mix_csd",
            "node_feats_H_embedding",
            "node_feats_H_init_embedding",
            "node_feats_S_embedding",
            "mix_matrix",
            "source_embedding",
            "target_embedding",
        ):
            if hasattr(native, name):
                session.common(getattr(source, name), getattr(native, name))
        session.constant_buffer(
            source.distance_expansion,
            "offset",
            native.distance_expansion,
            "offset",
            operation="actual source Gaussian centers",
        )
        if source.distance_expansion.coeff != native.distance_expansion.coeff:
            raise ValueError("Gaussian conditioning exponent differs")
        session.common(
            source.edge_degree_embedding.rad_func, native.edge_degree_embedding.rad_func
        )
        _envelope(
            session, source.edge_degree_embedding, native.edge_degree_embedding.envelope
        )
        for first, second in zip(source.blocks, native.blocks):
            _block(session, first, second)
        for first, second in zip(source.xy_blocks, native.xy_blocks):
            _block(session, first, second, pair=True)
        _normalization(session, source.norm, native.norm)
        _normalization(session, source.xy_norm, native.xy_norm)
        for first, second in zip(reference.e3_gnn_node_layer, target.e3_gnn_node_layer):
            for name in ("linear_node_1", "linear_node_2", "linear_node_3"):
                _linear(session, getattr(first, name), getattr(second, name))
            for name in ("norm_gate", "norm_gate_1", "norm_gate_2"):
                _norm(session, getattr(first, name), getattr(second, name))
            _tensor_product(session, first.tp, second.tp)
        for first, second in zip(
            reference.e3_gnn_node_pair_layer, target.e3_gnn_node_pair_layer
        ):
            for name in (
                "linear_node_pair",
                "linear_node_pair_n",
                "linear_node_pair_inner",
                "linear_node_pair_2",
            ):
                _linear(session, getattr(first, name), getattr(second, name))
            for name in ("norm_gate", "norm_gate_pre"):
                _norm(session, getattr(first, name), getattr(second, name))
            _tensor_product(session, first.tp_node_pair_2, second.tp_node_pair_2)
            plan = _tensor_product(session, first.tp_node_pair, second.tp_node_pair)
            _radial_head(session, first.fc_node_pair, second.fc_node_pair, plan.flat)
            _scalar(
                session,
                first.fc,
                second.fc,
                lambda value, p=plan: p.flat(value, scale=False),
            )
        _tensor_product(session, reference.pre_output_ij, target.pre_output_ij)
        for suffix, second in (
            ("ii", target.readout.onsite),
            ("ij", target.readout.offsite),
        ):
            _linear(
                session,
                getattr(reference, "output_" + suffix),
                getattr(target, "output_" + suffix),
            )
            first = getattr(reference, "expand_" + suffix)["hamiltonian"]
            plan = OrbitalExpansionConversionPlan(first, second)
            _orbital_constants(session, first, second)
            session.add(
                session.source_name(first, "weights"),
                session.target_name(second, "weights"),
                operation="orbital expansion channel paths",
                transform=plan,
            )
            _scalar(
                session,
                getattr(reference, "fc_" + suffix)["hamiltonian"],
                getattr(target, "fc_" + suffix)["hamiltonian"],
                plan.weight,
            )
            _scalar(
                session,
                getattr(reference, "fc_" + suffix + "_bias")["hamiltonian"],
                getattr(target, "fc_" + suffix + "_bias")["hamiltonian"],
                plan.bias,
            )
        session.common(reference.distance_expansion, target.distance_expansion)
        for first, second in (
            ("cutoff", "cutoff"),
            ("log_binomial_coeff", "logc"),
            ("n_indices", "n"),
            ("v_indices", "v"),
        ):
            session.add("distance_expansion." + first, "distance_expansion." + second)
    return session


def convert_weights(reference, target):
    r"""在同一会话提交轨道条件及完整模型状态。

    Args:
        reference (torch.nn.Module): 实际QHFlow2_order_fixed或QHFlow2_O3。
        target (QHFlow2): 配置、轨道基及参数训练策略匹配的原生模型。

    Returns:
        ConversionReport: 包括当前矩阵条件尺度、实际CG常量、主干及轨道展开的
            可执行参数映射报告。

    Note:
        来源主干使用显式图、spectral前馈与gate激活，L=M=4且轨道基为def2-svp。
    """
    session = _conversion_session(reference, target)
    return session.finish(
        source_constant=lambda _: "Fixed source angular, norm and CG definitions",
        target_constant=lambda _: (
            "Declared current rotation, Gaussian and CG definitions"
        ),
    )


def from_reference(reference):
    r"""从实际来源构造匹配的SO(3)或O(3)矩阵模型。

    Args:
        reference (torch.nn.Module): 实际QHFlow2来源对象。

    Returns:
        tuple[QHFlow2, ConversionReport]: 原生网络及完整报告。
            使用来源锚点dtype/device，继承参数训练角色和模型training。

    Note:
        Gaussian实际系数及Bernstein显式构造的参数/缓冲区精度分别保留。
        来源矩阵条件的path_counts吸收入原生实际weight和bias参数。
    """
    config = {
        name: getattr(reference, name)
        for name in (
            "hidden_size",
            "bottle_hidden_size",
            "num_gnn_layers",
            "num_ham_gnn_layers",
            "max_radius",
            "radius_embed_dim",
            "use_block_S",
            "use_block_H",
            "esen_max_radius",
            "max_num_neighbors",
        )
    }
    config["o3"] = type(reference).__name__ == "QHFlow2_O3"
    parameter = reference.node_attr_backbone.sphere_embedding.weight
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(parameter.dtype)
        target = QHFlow2(**config).to(device=parameter.device, dtype=parameter.dtype)
    finally:
        torch.set_default_dtype(previous_dtype)
    target.node_attr_backbone.distance_expansion.coeff = (
        reference.node_attr_backbone.distance_expansion.coeff
    )
    # 来源 Bernstein 构造器显式创建 FP32 状态，可能与其余参数精度不同。
    source_radial, radial = reference.distance_expansion, target.distance_expansion
    radial._alpha = torch.nn.Parameter(
        radial._alpha.to(dtype=source_radial._alpha.dtype)
    )
    for original, member in (
        ("cutoff", "cutoff"),
        ("log_binomial_coeff", "logc"),
        ("n_indices", "n"),
        ("v_indices", "v"),
    ):
        setattr(
            radial,
            member,
            getattr(radial, member).to(dtype=getattr(source_radial, original).dtype),
        )
    session = _conversion_session(reference, target)
    for item in session.report.transforms:
        if session.report.target[item.target].trainable is None:
            continue
        flags = {session.report.source[name].trainable for name in item.sources}
        if len(flags) != 1 or None in flags:
            raise ValueError(
                "Each parameter map must preserve a single trainability policy"
            )
        target.get_parameter(item.target).requires_grad_(flags.pop())
    report = convert_weights(reference, target)
    target.train(reference.training)
    return target, report


def convert_atomic_data(source, *, target):
    r"""准备显式消息图与规范矩阵pair域。

    Args:
        source (Mapping | object): 含pos、atoms或atomic_numbers、t及按配置启用的
            diagonal_init_ham、diagonal_overlap，可附batch/ptr和预给图。
        target (QHFlow2): 提供构图参数、邻居上限及布局的原生模型。

    Returns:
        dict: 消息edge_index保持来源行定义，full_edge_index翻转后写pair_index。
            target.prepare补齐反向与pair_message_index及当前几何。
            连续位置和条件保持其实际计算图。

    Note:
        H作为独立(N,14,14)前向参数传入，t可按节点或按图声明。
    """
    data = source.to_dict() if hasattr(source, "to_dict") else dict(source)
    data["atomic_numbers"] = data.get("atomic_numbers", data.get("atoms")).reshape(-1)
    # 来源顶层把 radius_graph 的第一行解释为 dst，原生矩阵 pair 翻转端点。
    if "full_edge_index" in data:
        data["pair_index"] = data["full_edge_index"].flip(0)
    return target.prepare(data)


def convert_output(output, target):
    r"""把原生pair、特征布局与矩阵字段组织为来源输出。

    Args:
        output (dict): 原生Hamiltonian块、pair_index、pair_vectors，
            以及SO(3)分支中存在的node_attr、node_attr_init、fii、fij。
        target (QHFlow2): 持有隐藏和瓶颈特征布局计划的目标模型。

    Returns:
        dict: 新映射，pair_index翻转写full_edge_index，pair_vectors写
            full_edge_distance_vec，node_attr/fii/fij恢复来源mul_ir。
            Hamiltonian及几何张量的计算图保留，node_attr_init沿原值返回。
    """
    result = {
        key: value
        for key, value in output.items()
        if key not in ("pair_index", "pair_vectors")
    }
    for key, order in (
        ("node_attr", target.hidden_order),
        ("fii", target.bottle_order),
        ("fij", target.bottle_order),
    ):
        if key in result:
            result[key] = order.ir_mul_to_mul_ir(result[key])
    result["full_edge_index"] = output["pair_index"].flip(0)
    result["full_edge_distance_vec"] = output["pair_vectors"]
    return result


def verify_conversion(
    reference,
    target,
    data,
    H,
    *,
    conversion,
    seed=0,
    atol=None,
    rtol=None,
    parameter_hvp_projections=3,
):
    r"""联合连续端点验证矩阵输出及来源参数坐标中的导数。

    Args:
        reference (torch.nn.Module): 实际来源模型。
        target (QHFlow2): 已转换目标。
        data (Mapping | object): 来源几何与时间，及按配置启用的矩阵条件。
        H (torch.Tensor): 当前Hamiltonian块(N,14,14)。
        conversion (ConversionReport): 可执行参数映射。
        seed (int): 两端相同的随机坐标架种子。
        atol (float | None): 每表示向量的绝对误差预算。
        rtol (float | None): 相应参考范数的相对预算。
        parameter_hvp_projections (int): 参数HVP方向数，缺省为3。

    Returns:
        VerificationReport: 全部声明输出、联合输入梯度/单方向HVP、
            来源参数梯度、输入–参数混合及所选参数HVP方向。

    Note:
        pos、t、启用H_init/S和H按原形状拼接为同一连续变量。原生回调复用prepare图，
        来源前向按实际几何例程重新构图，AD沿各次选定拓扑处理连续量。
        输入目标对角块全部元素求和，参数目标以固定协向量投影全部声明浮点输出。
        该方向检查按报告scope解释。
    """
    from torch_geometric.data import Data
    from ..base.verification import verify_module_conversion

    raw = data.to_dict() if hasattr(data, "to_dict") else dict(data)
    names = ["pos", "t"]
    names.extend(
        key
        for key, enabled in (
            ("diagonal_init_ham", target.config["use_block_H"]),
            ("diagonal_overlap", target.config["use_block_S"]),
        )
        if enabled
    )
    values = [raw[name] for name in names] + [H]
    shapes = [value.shape for value in values]
    sizes = [value.numel() for value in values]
    variable = torch.cat([value.reshape(-1) for value in values])
    prepared = convert_atomic_data(raw, target=target)

    def unpack(value):
        parts = [part.reshape(shape) for part, shape in zip(value.split(sizes), shapes)]
        return dict(zip(names, parts[:-1])), parts[-1]

    def call_source(module, value):
        continuous, matrix = unpack(value)
        inputs = dict(raw, **continuous)
        inputs["atoms"] = prepared["atomic_numbers"].reshape(-1, 1)
        inputs.setdefault("batch", prepared["batch"])
        inputs.setdefault("ptr", prepared["ptr"])
        inputs.setdefault("natoms", prepared["ptr"][1:] - prepared["ptr"][:-1])
        inputs.setdefault(
            "cell", continuous["pos"].new_zeros(prepared["ptr"].numel() - 1, 3, 3)
        )
        return module(Data(**inputs), matrix, keep_blocks=True)

    def call_target(module, value):
        continuous, matrix = unpack(value)
        return convert_output(module(dict(prepared, **continuous), matrix), module)

    outputs = {
        "hamiltonian_diagonal_blocks": (-2, -1),
        "hamiltonian_non_diagonal_blocks": (-2, -1),
        "full_edge_distance_vec": (-1,),
    }
    if not target.config["o3"]:
        outputs.update(node_attr=(-1,), node_attr_init=(), fii=(-1,), fij=(-1,))

    return verify_module_conversion(
        reference,
        target,
        variable,
        reference_forward=call_source,
        target_forward=call_target,
        outputs=outputs,
        loss_key="hamiltonian_diagonal_blocks",
        conversion=conversion,
        input_axes=(-1,),
        seed=seed,
        atol=atol,
        rtol=rtol,
        parameter_hvp_projections=parameter_hvp_projections,
    )
