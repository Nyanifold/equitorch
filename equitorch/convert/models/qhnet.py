r"""QHNet来源指令、轨道展开及显式图输入的参数转换。

来源为 [QHNet 原始实现](https://github.com/divelab/AIRS/blob/594e8bad8cd0b24a207c818e09b39ccc0aebcd4d/OpenDFT/QHNet/models/QHNet.py)。
通道路径与CG尺度由实际e3nn指令读取，轨道展开连接权重生产者和输出通道为1
的逐表示线性。工厂按来源配置构造目标，输入和数值验证分别声明消息、pair及矩阵域。
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import torch
from torch import nn

from ...core._indexing import gather_axis
from ...nn.models.qhnet import QHNet
from ...nn.scalar_network import ScalarFeedForward
from ...processing import pair_matrix_indices, prepare_edge_domain
from ..modules.linear import LinearConversionPlan
from ..base.session import ConversionSession
from ..base.verification import verify_pair


class QHNetTPConversionPlan:
    r"""按实际来源指令规划副本/通道列及CG尺度。

    目标u1u对应来源uvu，其余支持的目标uuu对应来源uuu。
    每条来源路径的参数数为独立通道数C，角阶三元组唯一，路径权重有限且非零。

    Args:
        source (nn.Module): 实际e3nn带权张量积。
        target (nn.Module): 匹配路径及显式通道的TensorProduct。

    Attributes:
        weight_indices (tuple[int, ...]): 目标路径优先列读取的来源位置。
        weight_scales (tuple[float, ...]): 来源path_weight与目标wigner3j_scale之比。
        C (int): 逐一匹配的独立通道数。

    Shape:
        flat消费(...,P*C)并保持路径优先末轴，直接调用计划返回(...,C,P)。
    """

    def __init__(self, source, target):
        offset, source_paths = 0, {}
        expected_mode = "uvu" if target.mode == "u1u" else "uuu"
        for instruction in source.instructions:
            if (
                instruction.connection_mode != expected_mode
                or not instruction.has_weight
            ):
                raise ValueError("QHNet TP channel declarations differ")
            key = tuple(
                blocks[index][1].l
                for blocks, index in zip(
                    (source.irreps_in1, source.irreps_in2, source.irreps_out),
                    (instruction.i_in1, instruction.i_in2, instruction.i_out),
                )
            )
            if key in source_paths or math.prod(instruction.path_shape) != target.C:
                raise ValueError(
                    "QHNet TP requires independent single-base-copy channel paths"
                )
            if (
                not math.isfinite(instruction.path_weight)
                or instruction.path_weight == 0
            ):
                raise ValueError(
                    "QHNet TP scales must preserve independent parameter coordinates"
                )
            source_paths[key] = (offset, instruction.path_weight)
            offset += math.prod(instruction.path_shape)
        indices, scales = [], []
        for path in target.plan.copy_paths:
            key = tuple(ir.l for ir in path.irreps)
            start, scale = source_paths.pop(key)
            indices.extend(start + c for c in range(target.C))
            scales.extend([scale / path.wigner3j_scale] * target.C)
        if source_paths or sorted(indices) != list(range(source.weight_numel)):
            raise ValueError("Source and target TP parameter paths differ")
        self.weight_indices, self.weight_scales, self.C = (
            tuple(indices),
            tuple(scales),
            target.C,
        )

    def flat(self, value, *, scale=True):
        r"""重排权重生产者的路径优先末轴。

        Args:
            value (torch.Tensor): 来源权重坐标位于最后一轴，宽度为P*C。
            scale (bool): 是否同时乘来源/目标CG尺度比，缺省开启。

        Returns:
            torch.Tensor: 相同前导轴及末轴宽度的目标路径优先坐标。

        Note:
            两个标量分支相乘生成权重时，尺度在选定分支吸收一次，
            另一分支使用scale=False执行相同列排列。
        """
        result = gather_axis(
            value, torch.tensor(self.weight_indices, device=value.device), dim=-1
        )
        return result * value.new_tensor(self.weight_scales) if scale else result

    def __call__(self, value):
        r"""将来源路径优先权重连接到原生通道/路径布局。

        Args:
            value (torch.Tensor): 来源权重，最后一轴为P*C。

        Returns:
            torch.Tensor: 前导轴保持，末部为(C,P)的重排及缩放权重。
        """
        return (
            self.flat(value)
            .unflatten(-1, (len(self.weight_indices) // self.C, self.C))
            .transpose(-1, -2)
        )


class OrbitalExpansionConversionPlan:
    r"""把轨道展开的外部wuv坐标映射为逐角阶矩阵。

    Args:
        source (nn.Module): 实际QHNet Expansion及其instructions。
        target (nn.Module): 匹配轨道因子及输入副本的OrbitalExpansion。

    Attributes:
        weight_indices (tuple[int, ...]): 逐表示矩阵读取的来源wuv位置。
        weight_scales (tuple[float, ...]): 矩阵系数1/(C_in*sqrt(2*L+1))。
        bias_indices (tuple[int, ...]): 零阶耦合副本的来源偏置位置。
        bias_scales (tuple[float, ...]): 零阶偏置系数1/C_in。
        num_path_weight (int): 来源内部参数中矩阵坐标的前缀长度。

    Shape:
        weight和bias映射各自的末轴。直接调用计划消费一维组合参数，
        返回目标矩阵与预留偏置坐标的一维拼接。
    """

    def __init__(self, source, target):
        weight_indices = [None] * target.num_path_weight
        weight_scales = [None] * target.num_path_weight
        bias_indices = [None] * target.num_bias
        bias_scales = [None] * target.num_bias
        lookup = {
            (p.input_blocks, p.input_copies, p.irreps[2].l): p
            for p in target.product_plan.copy_paths
        }
        offset, bias_offset = 0, 0
        for ins in source.instructions:
            i, j, k = ins[:3]
            L = source.irrep_in[i][1].l
            if (i, j, k) != (L, source.irrep_out_1[j][1].l, source.irrep_out_2[k][1].l):
                raise ValueError(
                    "Source Expansion indexes must match its angular labels"
                )
            count, left, right = ins[-1]
            start, _ = target.linear.weight_offsets[str(L)]
            if target.linear.weight_shapes[str(L)][1] != count:
                raise ValueError("Expansion input multiplicities differ")
            for u in range(left):
                for v in range(right):
                    path = lookup[((j, k), (u, v), L)]
                    for channel in range(count):
                        destination = start + path.output_copy * count + channel
                        weight_indices[destination] = (
                            offset + (channel * left + u) * right + v
                        )
                        weight_scales[destination] = 1 / (count * math.sqrt(2 * L + 1))
                    if L == 0:
                        bias_indices[path.output_copy] = bias_offset + u * right + v
                        bias_scales[path.output_copy] = 1 / count
            offset += count * left * right
            if L == 0:
                bias_offset += left * right
        if sorted(weight_indices) != list(range(source.num_path_weight)) or sorted(
            bias_indices
        ) != list(range(source.num_bias)):
            raise ValueError("Expansion orbital parameter coordinates differ")
        self.weight_indices, self.weight_scales = (
            tuple(weight_indices),
            tuple(weight_scales),
        )
        self.bias_indices, self.bias_scales = tuple(bias_indices), tuple(bias_scales)
        self.num_path_weight = source.num_path_weight

    def weight(self, value):
        r"""重排并缩放外部展开矩阵权重的末轴。

        Args:
            value (torch.Tensor): 最后一轴为来源num_path_weight个wuv坐标。

        Returns:
            torch.Tensor: 前导轴保持的目标逐角阶矩阵参数。
        """
        return gather_axis(
            value, torch.tensor(self.weight_indices, device=value.device), dim=-1
        ) * value.new_tensor(self.weight_scales)

    def bias(self, value):
        r"""把来源零阶轨道对偏置映射至耦合副本。

        Args:
            value (torch.Tensor): 最后一轴为来源num_bias个外部偏置。

        Returns:
            torch.Tensor: 同一前导轴下的目标偏置坐标。
        """
        return gather_axis(
            value, torch.tensor(self.bias_indices, device=value.device), dim=-1
        ) * value.new_tensor(self.bias_scales)

    def __call__(self, value):
        r"""映射来源内部矩阵与预留偏置的组合参数。

        Args:
            value (torch.Tensor): 一维来源权重，矩阵坐标在前、偏置坐标在后。

        Returns:
            torch.Tensor: 对应目标矩阵及预留偏置的一维拼接。
        """
        return torch.cat(
            (
                self.weight(value[: self.num_path_weight]),
                self.bias(value[self.num_path_weight :]),
            ),
            -1,
        )


def _linear(session, source, target):
    primitive = target.linear
    labels = {str(ir): str(ir.l) for _, ir in source.irreps_out}
    if len(set(labels.values())) != len(labels):
        raise ValueError(
            "QHNet source linear requires one parity label per angular degree"
        )
    metadata = SimpleNamespace(
        weight_shapes={
            key: primitive.weight_shapes[value]
            for key, value in labels.items()
            if value in primitive.weight_shapes
        },
        weight_offsets={
            key: primitive.weight_offsets[value]
            for key, value in labels.items()
            if value in primitive.weight_offsets
        },
        channel_normalize=primitive.channel_normalize,
        weight_numel=primitive.weight_numel,
    )
    plan = LinearConversionPlan(source, metadata)
    session.add(
        session.source_name(source, "weight"),
        session.target_name(primitive, "weights"),
        operation="SO(3) linear copy transpose and source path normalization",
        transform=plan,
    )
    if primitive.bias is not None:
        session.add(
            session.source_name(source, "bias"), session.target_name(primitive, "bias")
        )


def _scalar(session, source, target, head=None):
    if isinstance(target, ScalarFeedForward):
        if len(source) != 3 or not isinstance(source[1], nn.SiLU):
            raise ValueError(
                "QHNet scalar branch requires the actual Linear/SiLU/Linear structure"
            )
        for source_layer, target_layer in zip(
            (source[0], source[2]), (target.linear_1, target.linear_2)
        ):
            final = source_layer is source[2]
            for member in ("weight", "bias"):
                if head is not None and final:
                    transform = (
                        (lambda value: head(value.T).T) if member == "weight" else head
                    )
                else:
                    transform = None
                session.add(
                    session.source_name(source_layer, member),
                    session.target_name(target_layer, member),
                    operation="scalar head coordinate map" if transform else "identity",
                    transform=transform,
                )
    else:
        layers = list(target.children())
        if tuple(source.hs) != target.widths or len(source) != len(layers):
            raise ValueError("QHNet normalized scalar MLP widths differ")
        for index, layer in enumerate(layers):
            reference = getattr(source, f"layer{index}")
            if (reference.var_in, reference.var_out) != (
                layer.variance_in,
                layer.variance_out,
            ):
                raise ValueError("QHNet scalar variance budgets differ")
            if (reference.act is None) != (layer.activation is None):
                raise ValueError("QHNet scalar activation placement differs")
            if reference.act is not None:
                source_code = torch.jit.script(reference.act.f).code.split("\n", 1)[1]
                target_code = torch.jit.script(layer.activation.activation).code.split(
                    "\n", 1
                )[1]
                expected_scale = 1.0 if reference.act._is_id else reference.act.cst
                if (
                    source_code != target_code
                    or expected_scale != layer.activation.scale
                ):
                    raise ValueError(
                        "QHNet scalar activation formula or normalization differs"
                    )
            transform = head if head is not None and index == len(layers) - 1 else None
            session.add(
                session.source_name(reference, "weight"),
                session.target_name(layer, "weight"),
                operation="normalized scalar head coordinate map"
                if transform
                else "identity",
                transform=transform,
            )


def _norm(session, source, target):
    if source.norm.squared:
        raise ValueError("QHNet norm gates require vector magnitudes")
    _scalar(session, source.fc, target.fc)


def _tp(session, source, target):
    plan = QHNetTPConversionPlan(source, target)
    if target.internal_weights:
        session.add(
            session.source_name(source, "weight"),
            session.target_name(target, "weights"),
            operation="channel/path weights and actual source CG normalization",
            transform=plan,
        )
    return plan


def _conversion_session(reference, target):
    r"""规划完整QHNet的结构、参数和固定定义会话。

    Args:
        reference (nn.Module): 实际QHNet来源对象。
        target (QHNet): 配置匹配的原生目标。

    Returns:
        ConversionSession: 已完成规划的会话，状态由外围入口提交。
    """
    session = ConversionSession(reference, target)
    with session.planning():
        if (
            type(reference).__name__ != "QHNet"
            or type(reference).__module__.split(".")[-1] != "QHNet"
        ):
            raise ValueError("Conversion requires the current clean QHNet reference")
        if (
            reference.hs,
            reference.hbs,
            reference.num_gnn_layers,
            reference.order,
            reference.max_radius,
            reference.radius_embed_dim,
        ) != tuple(
            target.config[key]
            for key in (
                "hidden_size",
                "bottle_hidden_size",
                "num_gnn_layers",
                "sh_lmax",
                "max_radius",
                "radius_embed_dim",
            )
        ):
            raise ValueError("QHNet configurations differ")
        session.add("node_embedding.weight", "node_embedding.weight")
        if reference.start_layer != target.start_layer:
            raise ValueError("QHNet pair-head start layer differs")
        for name in (
            "padding_idx",
            "max_norm",
            "norm_type",
            "scale_grad_by_freq",
            "sparse",
        ):
            if getattr(reference.node_embedding, name) != getattr(
                target.node_embedding, name
            ):
                raise ValueError("QHNet embedding index/gradient policy differs")
        session.add("distance_expansion._alpha", "distance_expansion._alpha")
        for member in ("cutoff", "logc", "n", "v"):
            session.add("distance_expansion." + member, "distance_expansion." + member)
        if (
            reference.distance_expansion.fix_alpha
            != target.distance_expansion.fixed_alpha
        ):
            raise ValueError("Bernstein alpha policy differs")
        for ref_layer, layer in zip(reference.e3_gnn_layer, target.e3_gnn_layer):
            source = ref_layer.conv
            if source.edge_wise:
                raise ValueError("QHNet node convolutions require node aggregation")
            if (
                source.use_norm_gate != layer.use_norm_gate
                or ref_layer.resnet != layer.resnet
            ):
                raise ValueError("QHNet gate or residual policy differs")
            for name in ("linear_out", "linear_node", "linear_node_pre"):
                _linear(session, getattr(source, name), getattr(layer, name))
            _norm(session, source.norm_gate, layer.norm_gate)
            plan = _tp(session, source.tp_node, layer.messages.tensor_product)
            _scalar(session, source.fc_node, layer.fc_node, plan.flat)
            _scalar(
                session,
                source.layer_l0,
                layer.layer_l0,
                lambda value, p=plan: p.flat(value, scale=False),
            )
        for source, layer in zip(reference.e3_gnn_node_layer, target.e3_gnn_node_layer):
            if not source.resnet:
                raise ValueError("QHNet diagonal residual policy differs")
            for name in ("linear_node_1", "linear_node_2", "linear_node_3"):
                _linear(session, getattr(source, name), getattr(layer, name))
            for name in ("norm_gate", "norm_gate_1", "norm_gate_2"):
                _norm(session, getattr(source, name), getattr(layer, name))
            _tp(session, source.tp, layer.tp)
        for source, layer in zip(
            reference.e3_gnn_node_pair_layer, target.e3_gnn_node_pair_layer
        ):
            if not source.resnet:
                raise ValueError("QHNet pair residual policy differs")
            for name in (
                "linear_node_pair",
                "linear_node_pair_n",
                "linear_node_pair_inner",
                "linear_node_pair_2",
            ):
                _linear(session, getattr(source, name), getattr(layer, name))
            for name in ("norm_gate", "norm_gate_pre"):
                _norm(session, getattr(source, name), getattr(layer, name))
            _tp(session, source.tp_node_pair_2, layer.tp_node_pair_2)
            plan = _tp(session, source.tp_node_pair, layer.tp_node_pair)
            _scalar(session, source.fc_node_pair, layer.fc_node_pair, plan.flat)
            _scalar(
                session,
                source.fc,
                layer.fc,
                lambda value, p=plan: p.flat(value, scale=False),
            )
        for suffix, expansion in (
            ("ii", target.readout.onsite),
            ("ij", target.readout.offsite),
        ):
            _linear(
                session,
                getattr(reference, "output_" + suffix),
                getattr(target, "output_" + suffix),
            )
            source = getattr(reference, "expand_" + suffix)["hamiltonian"]
            plan = OrbitalExpansionConversionPlan(source, expansion)
            session.add(
                session.source_name(source, "weights"),
                session.target_name(expansion, "weights"),
                operation="internal expansion matrices and unused internal bias coordinates",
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
    return session


def convert_weights(reference, target):
    r"""提交匹配配置的完整QHNet状态及参数映射。

    Args:
        reference (nn.Module): 实际models.QHNet.QHNet来源实例。
        target (QHNet): 配置与参数训练属性匹配的原生模型。

    Returns:
        ConversionReport: 连接消息权重头、张量积、轨道展开及固定定义的完整报告。
    """
    session = _conversion_session(reference, target)
    return session.finish(
        source_constant=lambda _: "Actual fixed e3nn CG/layout state",
        target_constant=lambda _: "Declared mathematical CG/layout plan",
    )


def from_reference(reference):
    r"""读取实际来源配置构造原生QHNet并转换参数。

    Args:
        reference (nn.Module): [QHNet 原始实现](https://github.com/divelab/AIRS/blob/594e8bad8cd0b24a207c818e09b39ccc0aebcd4d/OpenDFT/QHNet/models/QHNet.py) 中的模型。

    Returns:
        tuple[QHNet, ConversionReport]: 原生模型与完整报告，继承来源参数训练标志、
            模型training及锚点的设备/dtype。
    """
    anchor = reference.node_embedding.weight
    target = QHNet(
        sh_lmax=reference.order,
        hidden_size=reference.hs,
        bottle_hidden_size=reference.hbs,
        num_gnn_layers=reference.num_gnn_layers,
        max_radius=reference.max_radius,
        num_nodes=reference.node_embedding.num_embeddings,
        radius_embed_dim=reference.radius_embed_dim,
    ).to(anchor)
    session = _conversion_session(reference, target)
    for item in session.report.transforms:
        if session.report.target[item.target].trainable is None:
            continue
        flags = {session.report.source[name].trainable for name in item.sources}
        if len(flags) != 1 or None in flags:
            raise ValueError(
                "A QHNet parameter map requires one source trainability policy"
            )
        target.get_parameter(item.target).requires_grad_(flags.pop())
    target.train(reference.training)
    return target, convert_weights(reference, target)


def _prepare_qhnet_domain(data, cutoff=15.0):
    graph = prepare_edge_domain(
        data, cutoff, shifts_key=None, max_num_neighbors=32,
        flow="target_to_source", contiguous=True,
    )
    graph = prepare_edge_domain(
        graph, edge_index_key="pair_index", shifts_key=None,
        reverse_key="pair_reverse", complete=True, require_complete=True,
        contiguous=True,
    )
    slots = [
        (0, 1, 3, 4, 5) if z <= 2 else tuple(range(14))
        for z in graph["atomic_numbers"].detach().cpu().tolist()
    ]
    try:
        plan = pair_matrix_indices(
            graph["pair_index"], graph["ptr"], block_width=14, node_slots=slots, layout="stack"
        )
        graph["matrix_index"], graph["matrix_shape"] = plan["gather_index"], plan["matrix_shape"]
    except ValueError:
        graph["matrix_index"], graph["matrix_shape"] = graph["pair_index"].new_empty(0), None
    return graph


def convert_atomic_data(source, *, cutoff=15.0):
    r"""把来源消息/pair端点组织为规范显式图。

    Args:
        source (dict | object): 来源pos、atoms或atomic_numbers及可选batch、ptr、
            edge_index、full_edge_index。
        cutoff (float): 消息图半径。

    Returns:
        dict: 消息edge_index翻转两端行，full_edge_index翻转后写pair_index，
            再由prepare_qhnet_inputs准备反向、matrix_index和matrix_shape等字段。
            连续位置沿输入引用保留其计算图。
    """
    data = dict(source) if isinstance(source, dict) else source.to_dict()
    if "edge_index" in data:
        data["edge_index"] = data["edge_index"].flip(0)
    if "full_edge_index" in data:
        data["pair_index"] = data["full_edge_index"].flip(0)
    return _prepare_qhnet_domain(data, cutoff)


def convert_output(output):
    r"""返回已经使用相同物理输出键的原生预测。

    Args:
        output (dict): 原生Hamiltonian块或完整矩阵结果。

    Returns:
        dict: 输入结果对象自身。
    """
    return output


def verify_conversion(
    reference, target, data, *, keep_blocks=True, parameter_check=None
):
    r"""按双轨道轴比较矩阵及位置导数。

    Args:
        reference (nn.Module): 实际QHNet来源模型。
        target (QHNet): 已转换的原生模型。
        data (dict | object): 来源位置、原子序数及可选batch/ptr。
        keep_blocks (bool): True比较对角、非对角及拼接块，False比较完整矩阵。
        parameter_check (Callable | None): 显式来源参数坐标检查回调。

    Returns:
        VerificationReport: 前向、位置梯度及单方向输入HVP，按声明附加参数观测。

    Note:
        回调根据位置/原子序数重新准备图，表示轴为(-2,-1)。
        输入目标为hamiltonian_blocks或hamiltonian的固定协向量投影。
        参数梯度、混合和参数HVP通过parameter_gradient_check构造后传入，
        来源Expansion求值按匹配的Torch默认精度上下文执行。
    """
    raw = dict(data) if isinstance(data, dict) else data.to_dict()
    numbers = raw.get("atomic_numbers", raw.get("atoms")).reshape(-1)
    batch = raw.get("batch", numbers.new_zeros(numbers.shape[0]))
    counts = torch.bincount(batch)
    ptr = raw.get("ptr", torch.cat((counts.new_zeros(1), counts.cumsum(0))))
    native = _prepare_qhnet_domain(
        {"pos": raw["pos"], "atomic_numbers": numbers, "batch": batch, "ptr": ptr},
        target.max_radius,
    )
    anchor = target.node_embedding.weight

    def output_values(result):
        if keep_blocks:
            a, b = (
                result["hamiltonian_diagonal_blocks"],
                result["hamiltonian_non_diagonal_blocks"],
            )
            return {
                "hamiltonian_diagonal_blocks": a,
                "hamiltonian_non_diagonal_blocks": b,
                "hamiltonian_blocks": torch.cat((a, b), 0),
            }
        return {"hamiltonian": result["hamiltonian"]}

    def reference_call(value):
        result = reference(
            SimpleNamespace(pos=value, atoms=numbers[:, None], batch=batch, ptr=ptr),
            keep_blocks=keep_blocks,
        )
        return output_values(result)

    def target_call(value):
        inputs = {
            key: item.to(anchor.device) if isinstance(item, torch.Tensor) else item
            for key, item in native.items()
        }
        inputs["pos"] = value.to(anchor)
        result = target(inputs, keep_blocks=keep_blocks)
        return {
            key: item.to(value.device) for key, item in output_values(result).items()
        }

    keys = (
        (
            "hamiltonian_diagonal_blocks",
            "hamiltonian_non_diagonal_blocks",
            "hamiltonian_blocks",
        )
        if keep_blocks
        else ("hamiltonian",)
    )
    return verify_pair(
        reference,
        target,
        reference_call=reference_call,
        target_call=target_call,
        variable=raw["pos"],
        outputs={key: (-2, -1) for key in keys},
        loss_key="hamiltonian_blocks" if keep_blocks else "hamiltonian",
        energy_is_scalar=False,
        parameter_check=parameter_check,
    )
