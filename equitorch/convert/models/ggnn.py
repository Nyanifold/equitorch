r"""GGNN EquFlash 两种架构的完整准备图、物种/路径参数及边导数验证。

来源为 [EquFlash 源码](https://github.com/SamsungDS/GGNN/tree/f57619d9f5d91bb703af573436ac71d66166d356/GGNN/model/EquFlash) 与 [EquFlashV2 源码](https://github.com/SamsungDS/GGNN/tree/f57619d9f5d91bb703af573436ac71d66166d356/GGNN/model/EquFlashV2)。输入保留实际来源后端
完成的edge_vec，参数计划连接模型物种行、线性/TP/多体基、门与后继消费者。
"""

from __future__ import annotations

from ..base.report import ConversionError, ConversionReport
from ..modules.linear import LinearConversionPlan
from ..base.session import ConversionSession
from ..modules.contraction import ProjectedContractionConversionPlan
from ..modules.tensor_product import ChannelwiseTPConversionPlan, PolynomialTPConversionPlan
from ...irreps import IrrepsOrderPlan
from ...core._indexing import gather_axis
from ...data import SpeciesTable
from ...nn.polynomial import SymmetricPolynomial
from ...nn.models.ggnn._irreps import so3_blocks
from ..base.verification import (
    VerificationReport,
    clone_data,
    verify_pair,
    parameter_gradient_check,
)


import torch
import sys


def convert_atomic_data(src: dict, *, species: SpeciesTable) -> dict:
    r"""复制实际已准备GGNN图并按全局物种表写atom_types。

    Args:
        src (dict): 必含atomic_numbers/pos/edge_index/edge_vec/batch/natoms/cell，
            edge_vec已含来源后端实际周期几何并保留其连续连接。
        species (SpeciesTable): 所有图共用的模型物种顺序。

    Returns:
        dict: 新映射，atom_types按表编码，其余张量、计数及AD连接沿原引用保存。

    Raises:
        ValueError: 缺少必需准备字段。
        TypeError: species为其他对象类型。
    """
    data = dict(src)
    required = {
        "atomic_numbers",
        "pos",
        "edge_vec",
        "edge_index",
        "batch",
        "natoms",
        "cell",
    }
    missing = required - data.keys()
    if missing:
        raise ValueError(
            "GGNN prepared graph requires fields: " + ", ".join(sorted(missing))
        )
    if not isinstance(species, SpeciesTable):
        raise TypeError("species must be an explicit SpeciesTable")
    data["atom_types"] = species.encode(data["atomic_numbers"])
    return data


def convert_output(out: dict) -> dict:
    r"""直接返回传入的GGNN输出映射对象。

    Args:
        out (dict): energy/atomic_energy及配置的forces/stress。

    Returns:
        dict: 原映射对象，物理键按该GGNN模型schema使用。
    """
    return out


# ---------------------------------------------------------------------------
# 权重映射
# ---------------------------------------------------------------------------


def _check_edge_readout(reference, target, *, symmetrize):
    r"""要求目标匹配实际来源的固定边应力归约策略。
    """
    if (
        target.force_output.symmetrize != symmetrize
        or target.force_output.per_graph != reference.force_output._is_batch_data
    ):
        raise ValueError("GGNN edge stress symmetry/reduction policy differs")


def _source_representation_map(reference, target):
    source_sh = reference.edge_embedding.spherical
    target_sh = target.edge_embedding.spherical
    source_parity = bool(reference.config.get("is_parity", True))
    target_parity = target_sh.parity is not None
    if (
        source_parity != target_parity
        or tuple((mul, ir.l, ir.p) for mul, ir in source_sh.irreps_in)
        != ((1, 1, -1 if source_parity else 1),)
    ):
        raise ValueError("GGNN source/target rotation and inversion policies differ")
    source_blocks = list if target_parity else so3_blocks
    source_output = IrrepsOrderPlan(source_blocks(source_sh.irreps_out)).canonical_irreps
    if source_output != target_sh.irreps_out:
        raise ValueError("GGNN source/target spherical harmonic declarations differ")
    return source_blocks


def species_row_order(reference, target):
    r"""将目标显式物种次序映到来源模型类型行。

    Args:
        reference (nn.Module): 具有实际原子序数查表的来源节点嵌入。
        target (nn.Module): 具有明确SpeciesTable的equitorch节点嵌入。

    Returns:
        tuple[int, ...]: 目标各类型行读取的来源行，覆盖模型全部物种并形成双射。

    Raises:
        ValueError: 元素集合不同或来源行号未形成模型级双射。
    """
    source_types = reference.type_map.detach().cpu()
    species = target.species.atomic_numbers
    present = tuple(torch.where(source_types >= 0)[0].tolist())
    if set(present) != set(species):
        raise ValueError("Source/target model species differ")
    order = tuple(int(source_types[z]) for z in species)
    if sorted(order) != list(range(len(species))):
        raise ValueError("Source species rows must form a model-wide bijection")
    return order


def map_linear(
    session,
    source,
    target,
    *,
    input_copy_order=None,
    output_copy_order=None,
    source_blocks=list,
):
    r"""登记GGNN实际块矩阵及独立标量偏置的参数映射。

    Args:
        session (ConversionSession): 所属完整会话。
        source (nn.Module): 保留原始块、线性指令和偏置元数据的来源模块。
        target (nn.Module): 规范扁平存储的equitorch GGNN Linear组合。
        input_copy_order (dict | None): 各表示的目标输入副本到来源副本排列。
        output_copy_order (dict | None): 对应输出副本排列。
        source_blocks (Callable): 保留来源块序的表示标签映射。

    Note:
        矩阵使用LinearConversionPlan，偏置可登记到共享核心bias或独立unmatched_bias。
        生产者/消费者的实际副本变化在同一数学计划中连接。
    """
    inputs = IrrepsOrderPlan(source_blocks(source.irreps_in)).canonical_irreps
    outputs = IrrepsOrderPlan(source_blocks(source.irreps_out)).canonical_irreps
    if inputs != target.irreps_in or outputs != target.irreps_out:
        raise ValueError("GGNN linear source/target representation declarations differ")
    if target.linear is None:
        if source.weight.numel():
            raise ValueError("Target GGNN linear is missing source matrix paths")
    else:
        plan = LinearConversionPlan(
            source,
            target.linear,
            input_copy_order=input_copy_order,
            output_copy_order=output_copy_order,
            source_blocks=source_blocks,
        )
        session.add(
            session.source_name(source, "weight"),
            session.target_name(target.linear, "weights"),
            operation="canonical block transpose/merge; path scales="
            + str([p.scale for p in plan.paths])
            + "; output copies="
            + str(output_copy_order or {})
            + "; input copies="
            + str(input_copy_order or {}),
            transform=plan,
        )
    bias_owner, member = (
        (target, "unmatched_bias")
        if target.unmatched_bias is not None
        else (target.linear, "bias")
    )
    if bias_owner is not None and getattr(bias_owner, member) is not None:
        scalar_key = "0e" if target.irreps_out.has_parity else "0"
        permutation = (output_copy_order or {}).get(scalar_key)
        if permutation is None:
            session.add(
                session.source_name(source, "bias"),
                session.target_name(bias_owner, member),
            )
        else:
            indices = tuple(permutation)
            session.add(
                session.source_name(source, "bias"),
                session.target_name(bias_owner, member),
                operation="Gate scalar-copy permutation " + str(indices),
                transform=lambda value: gather_axis(
                    value, torch.tensor(indices, device=value.device), dim=0
                ),
            )


def _convert_v1_weights(reference, target) -> ConversionReport:
    r"""转换来源EquFlash模块，并要求完整状态覆盖。

    来源模块元数据确定路径归一化和重复表示块的次序。
    不接受缺少表示元数据的state_dict。完整报告通过校验后才加载目标状态。
    """
    session = ConversionSession(reference, target)
    with session.planning():
        _map_v1_weights(session)
    return session.finish(
        source_constant=_v1_source_constant, target_constant=_v1_target_constant
    )


def _map_v1_weights(session):
    r"""在共享事务内登记V1的精确映射，随后由该事务统一提交一次。
    """
    reference, target = session.reference, session.target
    _check_edge_readout(reference, target, symmetrize=False)
    report, source = session.report, session.source_state
    source_blocks = _source_representation_map(reference, target)
    scalar_key = "0" if source_blocks is so3_blocks else "0e"

    def copy_state(source_key, target_key, operation="identity"):
        session.add(source_key, target_key, operation=operation)

    def gate_order(prefix):
        if prefix.endswith(".feed_forward.linear_1"):
            parent = prefix.rsplit(".", 1)[0]
        elif prefix.endswith((".sc", ".self_interaction_2")):
            parent = prefix.rsplit(".", 1)[0]
        else:
            return {}
        ref_act = reference.get_submodule(parent).act
        eqt_act = target.get_submodule(parent).act
        if isinstance(eqt_act, SymmetricPolynomial):
            if not hasattr(ref_act, "sym_contraction"):
                report.unsupported.append(
                    "GGNN source/target polynomial activation differs"
                )
                raise ConversionError(report.unsupported[-1], report)
            return {}
        if hasattr(ref_act, "sym_contraction"):
            report.unsupported.append(
                "GGNN source/target polynomial activation differs"
            )
            raise ConversionError(report.unsupported[-1], report)
        ref_gate = ref_act.gate if hasattr(ref_act, "gate") else ref_act
        eqt_gate = target.get_submodule(parent).act
        scalar_count = sum(
            mul for mul, ir in ref_gate.irreps_scalars if ir.l == 0 and ir.p == 1
        )
        offsets = {}
        offset = scalar_count
        for mul, ir in source_blocks(ref_gate.irreps_gated):
            offsets.setdefault((ir.l, ir.p), []).extend(range(offset, offset + mul))
            offset += mul
        permutation = list(range(scalar_count))
        for _, ir in eqt_gate.irreps_gated:
            permutation.extend(offsets[(ir.l, ir.p)])
        return (
            {scalar_key: permutation} if permutation != list(range(len(permutation))) else {}
        )

    species_order = species_row_order(reference.node_embedding, target.node_embedding)
    input_orders = {"node_embedding.input_linear": {scalar_key: species_order}}

    def convolution_plan(ref_conv, eqt_conv):
        config = ref_conv.convolution_kwargs
        message = eqt_conv.tp_scatter
        if ref_conv.conv_type == "e3nn":
            plan = ChannelwiseTPConversionPlan(
                ref_conv.convolution, message, source_blocks=source_blocks
            )
            return plan, plan.input_copy_order
        if ref_conv.conv_type == "cueq":
            import cuequivariance as cue

            descriptor = cue.descriptors.channelwise_tensor_product(
                cue.Irreps("O3", config["irreps_in1"]),
                cue.Irreps("O3", config["irreps_in2"]),
                cue.Irreps("O3", config["irreps_out"]),
            )
            if descriptor.outputs[0].irreps != cue.Irreps(
                "O3", config["irreps_out"]
            ) or descriptor.inputs[1].irreps != cue.Irreps("O3", config["irreps_in1"]):
                report.unsupported.append(
                    "Reference cueq tensor-product storage differs from its consumers"
                )
                raise ConversionError(report.unsupported[-1], report)
            plan = PolynomialTPConversionPlan(
                descriptor.polynomial,
                descriptor.inputs[1].irreps,
                descriptor.inputs[2].irreps,
                descriptor.outputs[0].irreps,
                message,
                source_blocks=source_blocks,
            )
            return plan, plan.output_copy_order
        if ref_conv.conv_type == "flashtp" and not getattr(
            sys.modules[type(ref_conv).__module__], "FLASHTP_AVAILABLE", False
        ):
            report.unsupported.append(
                "Reference flashtp execution backend is unavailable"
            )
            report.require_complete()
        inputs = source_blocks(config["irreps_in1"])
        attributes = source_blocks(config["irreps_in2"])
        outputs = source_blocks(config["irreps_out"])
        channel = eqt_conv.C

        def label(ir):
            return ir.l, ir.p

        source_slots = {}
        source_outputs = {}
        out_offsets = []
        out_totals = {}
        for mul, ir in outputs:
            key = label(ir)
            first = out_totals.get(key, 0)
            out_offsets.append(first)
            out_totals[key] = first + mul
        instructions = [
            (i, j, k, n * channel)
            for n, (i, j, k, mode, _) in enumerate(config["instructions"])
            if mode == "uvu"
        ]
        for i, j, k, weight_offset in instructions:
            if (
                inputs[i][0] != channel
                or attributes[j][0] != 1
                or outputs[k][0] != channel
            ):
                report.unsupported.append(
                    "GGNN convolution requires a per-copy plan for nonuniform multiplicities"
                )
                report.require_complete()
            key = (label(inputs[i][1]), label(attributes[j][1]), label(outputs[k][1]))
            if key in source_slots:
                raise ValueError(
                    "Duplicate GGNN source paths require an explicit copy plan"
                )
            source_slots[key] = weight_offset
            source_outputs[key] = tuple(range(out_offsets[k], out_offsets[k] + channel))
        plan = message.plan
        if any(path.input_copies != (0, 0) for path in plan.copy_paths):
            report.unsupported.append(
                "GGNN convolution base multiplicities require a per-copy path plan"
            )
            report.require_complete()
        permutation = []
        input_order = {
            str(ir): [None] * (mul * channel) for mul, ir in plan.irreps_out
        }
        for path in plan.copy_paths:
            a, b, c = path.irreps
            key = (label(a), label(b), label(c))
            first = source_slots[key]
            permutation.extend(range(first, first + channel))
            start = path.output_copy * channel
            input_order[str(c)][start:start + channel] = source_outputs[key]
        input_order = {name: tuple(order) for name, order in input_order.items()}
        if sorted(permutation) != list(range(len(permutation))):
            raise ValueError("GGNN convolution path map is not a bijection")

        def head_map(value):
            return gather_axis(
                value, torch.tensor(permutation, device=value.device), dim=-1
            )

        return head_map, input_order

    def linear(prefix):
        map_linear(
            session,
            reference.get_submodule(prefix),
            target.get_submodule(prefix),
            input_copy_order=input_orders.get(prefix, {}),
            output_copy_order=gate_order(prefix),
            source_blocks=source_blocks,
        )

    linear("node_embedding.input_linear")
    copy_state(
        "edge_embedding.basis_function.coeffs", "edge_embedding.basis_function.coeffs"
    )
    if len(reference.interaction_blocks) != len(target.interaction_blocks):
        raise ValueError("Reference/target interaction counts differ")
    for index, block in enumerate(target.interaction_blocks):
        prefix = f"interaction_blocks.{index}"
        head_transform, copy_order = convolution_plan(
            reference.interaction_blocks[index].conv, block.conv
        )
        input_orders[prefix + ".self_interaction_2"] = copy_order
        for name in ("sc", "self_interaction_1", "self_interaction_2"):
            linear(prefix + "." + name)
        if isinstance(block.act, SymmetricPolynomial):
            original = reference.interaction_blocks[index].act.sym_contraction
            try:
                plan = ProjectedContractionConversionPlan(
                    original, block.act.contraction, source_blocks=source_blocks
                )
            except ValueError as error:
                report.unsupported.append(str(error))
                raise ConversionError(str(error), report) from error
            src, dst = prefix + ".act.sym_contraction.weight", prefix + ".act.weights"
            session.add(
                (src, prefix + ".act.sym_contraction.projection"),
                dst,
                operation="actual projected polynomial basis with retained null coordinates",
                transform=plan.apply,
            )
        copy_state(prefix + ".conv.denominator", prefix + ".conv.denominator")
        weight_keys = [
            key
            for key in source
            if key.startswith(prefix + ".conv.weight_nn.layer")
            and key.endswith(".weight")
        ]
        final = max(
            weight_keys, key=lambda key: int(key.split(".layer")[-1].split(".")[0])
        )
        for key in weight_keys:
            if key == final:
                session.add(
                    key,
                    key,
                    operation="Actual CG copy/path normalization map to canonical gates",
                    transform=head_transform,
                )
            else:
                copy_state(key, key)
        if block.feed_forward is not None:
            for name in ("linear_1", "linear_2"):
                linear(prefix + ".feed_forward." + name)
    for name in ("linear_out1", "linear_out2"):
        linear("atomic_reduce." + name)
    for name in ("shift", "scale"):
        key = "atomic_reduce.rescale_atomic_energy." + name
        session.add(
            key,
            key,
            operation="actual global species row permutation",
            transform=lambda value: gather_axis(
                value, torch.tensor(species_order, device=value.device), dim=0
            ),
        )


def _v1_source_constant(key):
    if key.endswith(".output_mask"):
        return "e3nn structural reachability mask; target block plan encodes paths"
    if ".act.sym_contraction." in key:
        return "Actual projection absorbed into weight basis; fixed polynomial coefficients checked"
    if ".convolution._compiled_main_left_right._w3j_" in key:
        return "Fixed e3nn CG coefficients rebuilt by the target TP coupling basis"
    return None


def _v1_target_constant(key):
    if key.endswith("._c") or key.endswith("sph.harmonics._scales"):
        return "Activation/SH normalization reconstructed from mathematical definition"
    if ".tensor_product.backend." in key:
        return "CG coefficients and execution plan rebuilt by the target TP backend"
    if ".act.contraction.execution." in key:
        return "Fixed execution coefficients rebuilt from contraction plan"
    return None


def convert_weights(reference, target) -> ConversionReport:
    r"""按目标实际EquFlash或EquFlashV2架构执行完整转换。

    Args:
        reference (nn.Module): 保留实际线性/TP/多体元数据及物理读出的来源整网。
        target (nn.Module): 同一数学结构与数据语义的equitorch EquFlash或EquFlashV2。

    Returns:
        ConversionReport: 完整覆盖检查并提交后的可执行映射。
    """
    from ...nn.models.ggnn.model_v2 import EquFlashV2

    if isinstance(target, EquFlashV2):
        from .ggnn_v2 import convert_weights as convert_v2

        return convert_v2(reference, target)
    return _convert_v1_weights(reference, target)


def verify_conversion(
    ref_model,
    eqt_model,
    data: dict,
    *,
    outputs=None,
    parameter_check=None,
    conversion=None,
    atol=None,
    rtol=None,
) -> VerificationReport:
    r"""比较GGNN物理输出及边位移端点的能量导数。

    默认要求energy/atomic_energy及目标启用的forces/stress。独立变量是edge_vec，
    纯能量回调重建嵌入、交互及V2前馈/原子归约，以sum(energy)求边梯度和单方向HVP。
    传conversion时自动检查来源参数梯度和混合导数，默认参数HVP方向数为0。

    Args:
        ref_model (nn.Module): 实际来源EquFlash/EquFlashV2。
        eqt_model (nn.Module): 对应equitorch模型。
        data (dict): 已完成的图及实际edge_vec。
        outputs (typing.Mapping[str, typing.Sequence[int]] | None): 必需物理输出与表示轴。
        parameter_check (typing.Callable | None): 显式来源坐标参数/高阶检查回调。
        conversion (ConversionReport | None): 自动能量参数检查使用的可执行映射。
        atol (float | None): 最大表示向量绝对预算。
        rtol (float | None): 参考表示范数上的相对预算。

    Returns:
        VerificationReport: 实际完成的前向、边变量及来源参数坐标导数范围。

    Raises:
        ValueError: 同时给conversion与parameter_check。
        VerificationError: 声明输出及所需数值/导数检查失败。
    """
    if outputs is None:
        outputs = {"energy": (), "atomic_energy": ()}
        if eqt_model.regress_forces:
            outputs["forces"] = (-1,)
        if eqt_model.regress_stress:
            outputs["stress"] = (-1,)

    def prepare(edges):
        value = clone_data(data)
        value["edge_vec"] = edges
        return value

    def energy(model, edges):
        value = prepare(edges)
        value = model.node_embedding(value)
        value = model.edge_embedding(value)
        for index, block in enumerate(model.interaction_blocks):
            value = block(value)
            from ...nn.models.ggnn.model_v2 import EquFlashV2

            if isinstance(eqt_model, EquFlashV2):
                value = model.ff_blocks[index](value)
        value = model.atomic_reduce(value)
        return {"energy": value["total_energy"]}

    if conversion is not None:
        if parameter_check is not None:
            raise ValueError(
                "Declare conversion or an explicit parameter_check, not both"
            )
        parameter_check = parameter_gradient_check(
            conversion,
            ref_model,
            eqt_model,
            reference_objective=lambda model, edges: energy(model, edges)[
                "energy"
            ].sum(),
            target_objective=lambda model, edges: energy(model, edges)["energy"].sum(),
            variable=data["edge_vec"],
        )
    return verify_pair(
        ref_model,
        eqt_model,
        reference_call=lambda edges: ref_model(prepare(edges)),
        target_call=lambda edges: eqt_model(prepare(edges)),
        variable=data["edge_vec"],
        outputs=outputs,
        loss_key="energy",
        reference_energy=lambda edges: energy(ref_model, edges),
        target_energy=lambda edges: energy(eqt_model, edges),
        parameter_check=parameter_check,
        atol=atol,
        rtol=rtol,
    )


__all__ = [
    "convert_atomic_data",
    "convert_output",
    "convert_weights",
    "verify_conversion",
]
