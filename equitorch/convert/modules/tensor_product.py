r"""从来源指令或实际分段系数建立TP权重列及输出副本映射。
"""

from __future__ import annotations

import math
from collections import Counter
import torch
from ...core._indexing import gather_axis


class ChannelwiseTPConversionPlan:
    r"""把e3nn uvu独立输出的标量权重列映射为目标u1u顺序。

    每条来源属性term的multiplicity为一，输出实际副本数与该输入相同。
    目标每个输出基础副本恰有一条路径，独立通道C由目标计划声明。

    $$
     w'_a=\gamma_aw_{\pi(a)},\qquad
     \gamma_a=s_{source}^{path}/s_{target}^{Wigner}.
    $$

    构造期核对权重列和输出副本的双射。来源固定CG的实际数值状态由相应框架入口
    按其约定迁移或生成，比例由标准e3nn指令元数据与目标路径尺度确定。

    Args:
        source (nn.Module): 具有实际irreps、instructions和weight_numel的来源张量积。
        target (nn.Module | TensorProductPlan): 独立输出的完整TP、带权TP、消息组合或计划。

        source_blocks (Callable): 保留块序和副本数的来源表示标签映射。

    Attributes:
        weight_indices: 每个目标权重列所选择的来源扁平列。
        weight_scales: 对应路径系数比，按Python双精度保存。
        input_copy_order: TP目标输出副本到来源输出副本的映射，用作后继线性的input_copy_order。
        weight_numel: 路径数乘独立通道C的权重列数。

    Note:
        列索引与输出副本检查一一对应。比例直接读取来源path_weight，
        零来源系数生成零列，各比例有限且非零时参数映射可逆。
    """

    def __init__(self, source, target, *, source_blocks=list):
        plan = target.plan if hasattr(target, "plan") else target
        if plan.mode != "u1u" or (
            len(plan.copy_paths) != plan.output_layout.num_copies
            or {path.output for path in plan.copy_paths}
            != set(range(plan.output_layout.num_copies))
        ):
            raise ValueError("Requires independent single-channel-attribute outputs")
        inputs = source_blocks(source.irreps_in1)
        attrs = source_blocks(source.irreps_in2)
        outputs = source_blocks(source.irreps_out)

        def ranges(blocks):
            offsets = []
            counts = Counter()
            for mul, ir in blocks:
                offsets.append(counts[str(ir)])
                counts[str(ir)] += mul
            return offsets, counts

        in_offsets, _ = ranges(inputs)
        attr_offsets, _ = ranges(attrs)
        out_offsets, out_counts = ranges(outputs)
        slots = {}
        offset = 0
        for instruction in source.instructions:
            i, j, k = instruction.i_in1, instruction.i_in2, instruction.i_out
            if (
                instruction.connection_mode != "uvu"
                or not instruction.has_weight
                or attrs[j][0] != 1
                or outputs[k][0] != inputs[i][0]
            ):
                raise ValueError(
                    "Source requires an explicit constrained copy-sum plan, not independent FullTP outputs"
                )
            for copy in range(inputs[i][0]):
                key = (
                    str(inputs[i][1]),
                    in_offsets[i] + copy,
                    str(attrs[j][1]),
                    attr_offsets[j],
                    str(outputs[k][1]),
                )
                if key in slots:
                    raise ValueError(
                        "Duplicate source CG outputs are not independent full-product paths"
                    )
                slots[key] = (
                    offset + copy,
                    out_offsets[k] + copy,
                    instruction.path_weight,
                )
            offset += math.prod(instruction.path_shape)
        if offset != source.weight_numel:
            raise ValueError("Source instruction/weight metadata inconsistent")
        indices = [None] * (plan.output_layout.num_copies * plan.channels)
        scales = [None] * len(indices)
        orders = {
            str(block.irrep): [None] * (block.multiplicity * plan.channels)
            for block in plan.output_layout.blocks
        }
        for path_index, path in enumerate(plan.copy_paths):
            left, right, out = path.irreps
            for channel in range(plan.channels):
                key = (
                    str(left),
                    path.input_copies[0] * plan.channels + channel,
                    str(right),
                    path.input_copies[1],
                    str(out),
                )
                if key not in slots:
                    raise ValueError(f"Source lacks target CG copy path {key}")
                source_weight, source_copy, source_scale = slots[key]
                column = path.output if plan.full else path_index
                target_weight = column * plan.channels + channel
                indices[target_weight] = source_weight
                scales[target_weight] = source_scale / path.wigner3j_scale
                orders[str(out)][path.output_copy * plan.channels + channel] = (
                    source_copy
                )
        if sorted(indices) != list(range(source.weight_numel)):
            raise ValueError("Source/target TP weight map is not a bijection")
        for key, order in orders.items():
            if sorted(order) != list(range(out_counts.get(key, 0))):
                raise ValueError("Source/target output-copy freedom differs")
        self.weight_indices = tuple(indices)
        self.weight_scales = tuple(scales)
        self.input_copy_order = {key: tuple(value) for key, value in orders.items()}
        self.weight_numel = len(indices)

    def __call__(self, value: torch.Tensor) -> torch.Tensor:
        r"""对末尾标量权重列轴执行gather与路径缩放。

        Args:
            value: 末轴长度为weight_numel的权重、偏置或读出矩阵。

        Returns:
            torch.Tensor: 相同前导轴、目标列顺序的张量，保留AD连接。
        """
        if value.shape[-1] != self.weight_numel:
            raise ValueError("Source TP head has wrong final dimension")
        return gather_axis(
            value, torch.tensor(self.weight_indices, device=value.device), dim=-1
        ) * value.new_tensor(self.weight_scales)


class PolynomialTPConversionPlan:
    r"""读取实际分段多项式系数并构造TP列与输出副本映射。

    操作数角色为权重、第一输入、第二输入、输出。实际来源ir_mul坐标按
    原始块序展开，每列系数核对其声明标签、输入副本和输出副本。
    与component规范CG张量的比例在给定系数残差预算内求出，路径列及完整输出
    副本存储分别检查一一对应关系。

    Args:
        polynomial (cuequivariance.SegmentedPolynomial): 一个加权双线性操作的实际多项式。
        irreps_in1 (Iterable): 来源第一输入的原始ir_mul块序。
        irreps_in2 (Iterable): 来源第二输入块序。
        irreps_out (Iterable): 来源实际输出块序及副本数。
        target (nn.Module): 提供plan及独立ProductCopyPath的目标TP或消息组合。
        routes (IrrepsRoute | None): 输出副本路由及有效系数，None读取path.component_scale。
        paths (Sequence[ProductCopyPath] | None): 目标实际副本路径记录的可选子集。
        source_blocks (Callable): 保留块序和副本数的来源表示标签映射。

    Attributes:
        weight_indices: 每个目标路径/通道参数列对应的来源权重列。
        weight_scales: 依据实际来源系数得到的CG比例与目标有效尺度之比。
        output_copy_order: 按标签排列的目标输出副本到来源输出副本映射。

    Shape:
        任意前导轴 (...,W_source) 权重列张量映射为 (...,W_target)。
    """

    def __init__(
        self,
        polynomial,
        irreps_in1,
        irreps_in2,
        irreps_out,
        target,
        *,
        routes=None,
        paths=None,
        source_blocks=list,
    ):
        import numpy as np
        import cuequivariance as cue

        if len(polynomial.operations) != 1:
            raise ValueError("Expected one weighted bilinear source polynomial")
        operation, descriptor = polynomial.operations[0]
        if operation.buffers != (0, 1, 2, 3):
            raise ValueError("Source polynomial operand roles differ")
        descriptor = descriptor.flatten_coefficient_modes()
        if descriptor.coefficient_subscripts:
            raise ValueError("Source coefficient modes could not be flattened")

        def coordinates(blocks):
            result = []
            counts = Counter()
            for mul, ir in blocks:
                label = (ir.l, getattr(ir, "p", None))
                for m in range(ir.dim):
                    for copy in range(mul):
                        result.append((label, counts[label] + copy, m))
                counts[label] += mul
            return result

        output_blocks = source_blocks(irreps_out)
        coordinate_sets = [
            None,
            coordinates(source_blocks(irreps_in1)),
            coordinates(source_blocks(irreps_in2)),
            coordinates(output_blocks),
        ]
        for i in (1, 2, 3):
            if descriptor.operands[i].size != len(coordinate_sets[i]):
                raise ValueError(
                    "Actual source polynomial size differs from declared representations"
                )
        slices = [operand.segment_slices() for operand in descriptor.operands]
        records = {}
        for path in descriptor.paths:
            shapes = [
                operand.segments[index]
                for operand, index in zip(descriptor.operands, path.indices)
            ]
            modes = [modes for _, modes in descriptor.operands_and_subscripts]
            if any(
                mode not in modes[0]
                for operand_modes in modes[1:]
                for mode in operand_modes
            ):
                raise ValueError(
                    "Source weight does not declare all channel sharing modes"
                )
            for indices in np.ndindex(*shapes[0]):
                assignments = dict(zip(modes[0], indices))
                flat = [
                    int(
                        np.ravel_multi_index(tuple(assignments[m] for m in mode), shape)
                    )
                    if shape
                    else 0
                    for mode, shape in zip(modes, shapes)
                ]
                offsets = [slices[i][path.indices[i]].start + flat[i] for i in range(4)]
                a, b, out = (coordinate_sets[i][offsets[i]] for i in (1, 2, 3))
                key = (a[0], a[1], b[0], b[1], out[0])
                weight = offsets[0]
                if weight not in records:
                    tensor = np.zeros(
                        (2 * a[0][0] + 1, 2 * b[0][0] + 1, 2 * out[0][0] + 1),
                        dtype=np.float64,
                    )
                    records[weight] = (key, out[1], tensor)
                prior, copy, tensor = records[weight]
                if prior != key or copy != out[1]:
                    raise ValueError(
                        "Source weight mixes declared irrep/copy labels; actual source layout is inconsistent"
                    )
                tensor[a[2], b[2], out[2]] += float(path.coefficients)
        groups = {}
        scales = {}
        for weight, (key, copy, tensor) in records.items():
            if key in groups:
                raise ValueError(
                    "Source has multiple parameter coordinates for the same independent path"
                )
            a, _, b, _, out = key
            group = cue.O3 if a[1] is not None else cue.SO3

            def make(label):
                return group(*label) if label[1] is not None else group(label[0])

            cg = np.asarray(
                cue.clebsch_gordan(make(a), make(b), make(out))[0], dtype=np.float64
            )
            cg = cg * math.sqrt(2 * out[0] + 1) / np.linalg.norm(cg)
            ratio = float((cg * tensor).sum() / (cg * cg).sum())
            if np.linalg.norm(tensor - ratio * cg) > 1e-10 + 1e-7 * np.linalg.norm(
                tensor
            ):
                raise ValueError(
                    "Actual source coefficients do not match declared CG labels"
                )
            if not math.isfinite(ratio) or ratio == 0:
                raise ValueError(
                    "Source declares a zero or invalid weighted CG parameter"
                )
            groups[key] = (weight, copy)
            scales[key] = ratio
        plan = target.plan
        C = plan.channels
        selected = plan.copy_paths if paths is None else tuple(paths)
        routing = (
            {
                (route.irrep, route.source): (route.destination, route.scale)
                for route in routes.plan.routes
            }
            if routes is not None
            else None
        )
        output_irreps = (
            routes.plan.output_layout.irreps if routes is not None else plan.irreps_out
        )
        destinations = {str(ir): [None] * (mul * C) for mul, ir in output_irreps}
        indices = []
        factors = []
        for path in selected:
            out = path.irreps[2]
            dst, normalization = (
                routing[(out, path.output_copy)]
                if routing is not None
                else (path.output_copy, path.component_scale)
            )
            for channel in range(C):
                a, b = path.irreps[:2]
                # uuu shares channel; u1u's second operand has one independent C.
                second = (
                    path.input_copies[1] * C + channel
                    if plan.mode == "uuu"
                    else path.input_copies[1]
                )
                key = (
                    (a.l, a.p),
                    path.input_copies[0] * C + channel,
                    (b.l, b.p),
                    second,
                    (out.l, out.p),
                )
                if key not in groups:
                    raise ValueError("Source is missing a target CG copy path")
                index, source_copy = groups[key]
                indices.append(index)
                factors.append(scales[key] / normalization)
                previous = destinations[str(out)][dst * C + channel]
                if previous is not None and previous != source_copy:
                    raise ValueError(
                        "Constrained target routes disagree with source output sharing"
                    )
                destinations[str(out)][dst * C + channel] = source_copy
        if sorted(indices) != list(range(descriptor.operands[0].size)):
            raise ValueError(
                "Source/target CG parameter coordinates are not a bijection"
            )
        source_counts = Counter()
        for mul, ir in output_blocks:
            source_counts[str(ir)] += mul
        for key, values in destinations.items():
            if source_counts.get(key) != len(values):
                raise ValueError("Source/target output-copy storage dimensions differ")
            assigned = [value for value in values if value is not None]
            if len(set(assigned)) != len(assigned):
                raise ValueError(
                    "Source output sharing differs from target copy storage"
                )
            unused = iter(
                index for index in range(len(values)) if index not in assigned
            )
            # Both actual polynomials leave these copies identically zero. Keep
            # their full storage and consuming-linear coordinates, rather than
            # dropping source parameters or inventing additional TP paths.
            for index, value in enumerate(values):
                if value is None:
                    values[index] = next(unused)
        self.weight_indices = tuple(indices)
        self.weight_scales = tuple(factors)
        self.output_copy_order = {
            key: tuple(value) for key, value in destinations.items()
        }

    def __call__(self, weight):
        r"""置换并缩放径向读出头或外部权重的末尾参数列轴。

        Args:
            weight (torch.Tensor): 末轴为来源权重列的张量。

        Returns:
            torch.Tensor: 目标路径列张量，保留传入权重的计算图。
        """
        if weight.shape[-1] != len(self.weight_indices):
            raise ValueError("Source weight-column count changed")
        return gather_axis(
            weight, torch.tensor(self.weight_indices, device=weight.device), dim=-1
        ) * weight.new_tensor(self.weight_scales)
