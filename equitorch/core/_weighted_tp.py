r"""按副本连接关系分组执行带权TP并连接规范参数列。
"""

import numpy as np
import cuequivariance_torch as cuet
import torch
from torch import nn

from .tensor_product import _CuetExecution
import cuequivariance as cue


# 三端的副本轴由关系定义，通道轴独立于这些轴。
_AXES = {
    "cartesian": ("abc", "a", "b", "c"),
    "aligned": ("a", "a", "a", "a"),
    "pair_to_output": ("ab", "a", "b", "ab"),
    "pair_to_first": ("bc", "bc", "b", "c"),
    "pair_to_second": ("ac", "a", "ac", "c"),
}


class _WeightedGroup(nn.Module):
    def __init__(self, plan, layouts, group, coefficient):
        super().__init__()
        self.group = group
        self.blocks = tuple(
            layout.blocks[index] for layout, index in zip(layouts, group.blocks)
        )
        self.channels = tuple(layout.channels for layout in layouts)
        self.register_buffer(
            "weight_indices",
            torch.tensor(group.path_indices, dtype=torch.long),
            persistent=False,
        )
        self.weight_identity = group.path_indices == tuple(range(len(plan.copy_paths)))
        scales = [
            plan.copy_paths[i].coefficient_scale
            if hasattr(plan.copy_paths[i], "coefficient_scale")
            else plan.copy_paths[i].wigner3j_scale
            for i in group.path_indices
        ]
        relative = np.asarray(scales, dtype=np.float64) / scales[0]
        self.weight_ratios = tuple(float(value) for value in relative)
        self.register_buffer(
            "weight_scale",
            None if np.all(relative == 1) else torch.tensor(relative),
            persistent=False,
        )
        self.identities = tuple(
            copies == tuple(range(block.multiplicity))
            for copies, block in zip(group.copies, self.blocks)
        )
        for axis, copies in enumerate(group.copies[:2]):
            self.register_buffer(
                f"input_{axis}",
                None
                if self.identities[axis]
                else torch.tensor(copies, dtype=torch.long),
                persistent=False,
            )
        mode = plan.mode
        if group.pattern == "sparse":
            subs = {
                "uuu": "u,iu,ju,ku+ijk",
                "u1u": "u,iu,jv,ku+ijk",
                "uu1": "u,iu,ju,k+ijk",
            }[mode]
            descriptor = cue.SegmentedTensorProduct.from_subscripts(subs)
            for operand, (copies, block, C) in enumerate(
                zip(group.copies, self.blocks, self.channels), start=1
            ):
                for _ in copies:
                    descriptor.add_segment(
                        operand,
                        (block.irrep.dim,)
                        + (() if operand == 3 and mode == "uu1" else (C,)),
                    )
            for local in group.local_paths:
                descriptor.add_path((plan.channels,), *local, c=coefficient)
        else:
            weight_axes, left_axes, right_axes, out_axes = _AXES[group.pattern]
            names = (
                weight_axes + "u",
                "i" + left_axes + "u",
                "j" + right_axes + ("v" if mode == "u1u" else "u"),
                "k" + out_axes + ("" if mode == "uu1" else "u"),
            )
            descriptor = cue.SegmentedTensorProduct.from_subscripts(
                ",".join(names) + "+ijk"
            )
            if group.pattern == "aligned":
                sizes = {"a": len(group.copies[0])}
            elif group.pattern == "pair_to_first":
                sizes = {"b": len(group.copies[1]), "c": len(group.copies[2])}
            elif group.pattern == "pair_to_second":
                sizes = {"a": len(group.copies[0]), "c": len(group.copies[2])}
            else:
                sizes = {
                    "a": len(group.copies[0]),
                    "b": len(group.copies[1]),
                    "c": len(group.copies[2]),
                }
            weight_shape = tuple(sizes[a] for a in weight_axes) + (plan.channels,)
            descriptor.add_segment(0, weight_shape)
            for operand, (axes, block, C) in enumerate(
                zip((left_axes, right_axes, out_axes), self.blocks, self.channels),
                start=1,
            ):
                descriptor.add_segment(
                    operand,
                    (block.irrep.dim,)
                    + tuple(sizes[a] for a in axes)
                    + (() if operand == 3 and mode == "uu1" else (C,)),
                )
            descriptor.add_path(0, 0, 0, 0, c=coefficient)
        self._poly = cue.SegmentedPolynomial.eval_last_operand(descriptor)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        if self.weight_scale is not None:
            self.weight_scale = self.weight_scale.new_tensor(self.weight_ratios)
        return self

    def forward(self, x, y, weight):
        values = []
        for axis, value in enumerate((x, y)):
            block = self.blocks[axis]
            value = value[:, block.start : block.stop, :].unflatten(
                1, (block.irrep.dim, block.multiplicity)
            )
            if not self.identities[axis]:
                value = value.index_select(2, getattr(self, f"input_{axis}"))
            if self.group.pattern == "sparse":
                value = value.transpose(1, 2)
            values.append(value.reshape(value.shape[0], -1))
        weights = (
            weight
            if self.weight_identity
            else weight.index_select(-1, self.weight_indices)
        )
        if self.weight_scale is not None:
            weights = weights * self.weight_scale.to(weights)
        weights = weights.transpose(-1, -2).flatten(-2)
        return [weights, *values]


class _WeightedPattern(_CuetExecution):
    """把同一副本关系的基础耦合块合并到一个执行描述符。"""

    execution_members = ("_tp", "_bf16_execution")

    def __init__(self, groups):
        super().__init__()
        first = groups[0]._poly.operations[0][1]
        descriptor = cue.SegmentedTensorProduct.from_subscripts(str(first.subscripts))
        output_segments = {}
        output_indices = []
        for group in groups:
            source = group._poly.operations[0][1]
            offsets = [operand.num_segments for operand in descriptor.operands[:3]]
            for index, operand in enumerate(source.operands[:3]):
                for segment in operand.segments:
                    descriptor.add_segment(index, segment)
            block = group.blocks[2]
            copies = group.group.copies[2]
            coordinate_sets = (
                [
                    tuple(
                        block.start + m * block.multiplicity + copy
                        for m in range(block.irrep.dim)
                    )
                    for copy in copies
                ]
                if group.group.pattern == "sparse"
                else [
                    tuple(
                        block.start + m * block.multiplicity + copy
                        for m in range(block.irrep.dim)
                        for copy in copies
                    )
                ]
            )
            outputs = []
            for shape, coordinates in zip(
                source.operands[-1].segments, coordinate_sets
            ):
                key = (tuple(shape), coordinates)
                if key not in output_segments:
                    output_segments[key] = descriptor.add_segment(3, shape)
                    output_indices.extend(coordinates)
                outputs.append(output_segments[key])
            for path in source.paths:
                descriptor.add_path(
                    *(
                        index + offset
                        for index, offset in zip(path.indices[:3], offsets)
                    ),
                    outputs[path.indices[-1]],
                    c=path.coefficients,
                )
        self.output_indices = tuple(output_indices)
        self._initialize_execution(
            cue.SegmentedPolynomial.eval_last_operand(descriptor)
        )

    def forward(self, inputs):
        executor = self._tp
        if self._bf16_execution is not None and any(
            value.dtype == torch.bfloat16 for value in inputs
        ):
            executor = self._bf16_execution
        return executor([value.contiguous() for value in inputs])[0]

    def _build_execution(self):
        self._bf16_execution = None
        super()._build_execution()
        anchor = self._execution_anchor
        if (
            anchor.is_cuda
            and self.execution_policy == "auto"
            and torch.cuda.get_device_capability(anchor.device)[0] < 8
        ):
            # SM75 的原 PyTorch uuu 支持 BF16，保留该精度的可用性及 AMP 入口。
            math_dtype = (
                torch.float64 if anchor.dtype == torch.float64 else torch.float32
            )
            self._bf16_execution = cuet.SegmentedPolynomial(
                self._poly, method="naive", math_dtype=math_dtype
            ).to(anchor)
            self._finalize_execution()


class GroupedWeightedTP(nn.Module):
    r"""用结构化副本关系组织同一带权张量积的执行。

    每组使用其权重列选择、基础输入块及路径尺度比，相同模式的组共用分段
    多项式执行器。输出贡献按规范输出索引累加，通道匹配仍由计划模式声明。

    Args:
        plan: 包含execution_groups、副本路径及通道模式的SO(3)或SO(2)计划。
        layouts: 两输入和输出的三个IrrepsLayout。
        coefficients: 与execution_groups对应的固定耦合系数张量。

    Shape:
        forward的inputs依次为路径优先/通道在内的扁平权重、
        (N,D1*C1)及(N,D2*C2)特征，输出为(N,D3*C3)。
        权重可共享或逐样本提供，公共TP负责从(C,P)或(N,C,P)桥接。

    Note:
        本执行器消费已由计划确认的路径关系，参数列与输出副本具有同一数学定义。
    """

    def __init__(self, plan, layouts, coefficients):
        super().__init__()
        self.layouts = layouts
        self.C = plan.channels
        self.path_count = len(plan.copy_paths)
        self.weight_numel = self.C * self.path_count
        self.groups = nn.ModuleList(
            _WeightedGroup(plan, layouts, group, coefficient)
            for group, coefficient in zip(plan.execution_groups, coefficients)
        )
        by_pattern = {}
        for index, group in enumerate(plan.execution_groups):
            by_pattern.setdefault(group.pattern, []).append(index)
        self.pattern_groups = tuple(tuple(indices) for indices in by_pattern.values())
        self.executors = nn.ModuleList(
            _WeightedPattern([self.groups[index] for index in indices])
            for indices in self.pattern_groups
        )
        indices = [
            coordinate
            for executor in self.executors
            for coordinate in executor.output_indices
        ]
        self.register_buffer(
            "output_indices", torch.tensor(indices, dtype=torch.long), persistent=False
        )
        self.output_identity = tuple(indices) == tuple(range(layouts[2].dim))

    def forward(self, inputs):
        r"""按已有副本分组收缩输入并累加至规范输出。

        Args:
            inputs: 权重与两端特征组成的序列，权重按(path,channel)展平，
                特征按各自声明展平为(N,D*C)。

        Returns:
            torch.Tensor: 规范系数与通道展平的(N,D_out*C_out)。
        """
        weight, x, y = inputs
        x, y = (
            value.reshape(value.shape[0], layout.dim, layout.channels)
            for value, layout in zip((x, y), self.layouts[:2])
        )
        weight = weight.reshape(-1, self.path_count, self.C).transpose(-1, -2)
        operands = [group(x, y, weight) for group in self.groups]
        parts = []
        for indices, executor in zip(self.pattern_groups, self.executors):
            combined = [
                operands[indices[0]][axis]
                if len(indices) == 1
                else torch.cat([operands[index][axis] for index in indices], dim=-1)
                for axis in range(3)
            ]
            parts.append(
                executor(combined).reshape(x.shape[0], -1, self.layouts[2].channels)
            )
        layout = self.layouts[2]
        contributions = parts[0] if len(parts) == 1 else torch.cat(parts, 1)
        result = (
            contributions
            if self.output_identity
            else contributions.new_zeros(
                x.shape[0], layout.dim, layout.channels
            ).index_add(1, self.output_indices, contributions)
        )
        return result.flatten(1)
