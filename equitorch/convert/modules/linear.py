"""在规范表示块中可微地组装参考线性层权重。"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from ...irreps import IrrepsOrderPlan
from ...core._indexing import gather_axis


@dataclass(frozen=True)
class LinearPath:
    r"""记录一个来源矩阵切片及其目标副本区间和尺度。

    Args:
        source_slice: 来源扁平权重的半开区间。
        source_shape: 转置前的 (mul_in,mul_out) 形状。
        target_key: 目标规范表示标签字符串。
        input_copies: 该原始输入块在同标签副本中的半开区间。
        output_copies: 原始输出块在同标签副本中的半开区间。
        scale: 来源路径系数除以目标显式归一化系数。
    """

    source_slice: tuple[int, int]
    source_shape: tuple[int, int]
    target_key: str
    input_copies: tuple[int, int]
    output_copies: tuple[int, int]
    scale: float


class LinearConversionPlan:
    r"""从实际线性指令组装规范块矩阵的参数坐标映射。

    每条来源路径按 (mul_in,mul_out) 存储，先转置并缩放，再放入完整目标
    矩阵的副本矩形。原始块序及重复项由 IrrepsOrderPlan 显式记录。

    数学定义为

    $$
     W^{path}_{target}=(s_{source}/s_{target})(W^{path}_{source})^{\mathsf T}.
    $$

    目标channel_normalize=True时，s_target为该标签实际输入副本数的平方根倒数。
    构造期核对重复非空路径、有限非零尺度、输入/输出multiplicity和参数数目。
    偏置路径由外围状态转换单独处理。

    Args:
        source (object): 提供irreps_in/out、instructions及实际weight的来源线性对象。
        target (nn.Module): 提供weight_shapes、weight_offsets、weight_numel的PerIrrepLinear。
        input_copy_order (Mapping[str,Sequence[int]] | None): 同标签目标输入副本到来源副本的列排列。
        output_copy_order (Mapping[str,Sequence[int]] | None): 对应输出副本的行排列。
        source_numel (int | None): 外部参数列表的显式权重数，None读取source.weight.numel()。

        source_blocks (Callable): 保留块序和副本数的来源表示标签映射。

    Shape:
        一维来源权重 (source_numel,) 映射为 (target_numel,)，按目标块顺序拼接。
    """

    def __init__(
        self,
        source,
        target,
        *,
        input_copy_order=None,
        output_copy_order=None,
        source_numel=None,
        source_blocks=list,
    ):
        inputs = source_blocks(source.irreps_in)
        outputs = source_blocks(source.irreps_out)

        self.input_order = IrrepsOrderPlan(inputs)
        self.output_order = IrrepsOrderPlan(outputs)
        in_ranges, in_totals = (
            self.input_order.copy_ranges,
            self.input_order.copy_totals,
        )
        out_ranges, out_totals = (
            self.output_order.copy_ranges,
            self.output_order.copy_totals,
        )
        self.weight_shapes = dict(target.weight_shapes)
        self.weight_offsets = dict(target.weight_offsets)
        self.input_copy_order = dict(input_copy_order or {})
        self.output_copy_order = dict(output_copy_order or {})
        for ordering, axis in ((self.input_copy_order, 1), (self.output_copy_order, 0)):
            sizes = in_totals if axis == 1 else out_totals
            for key, indices in ordering.items():
                if key not in sizes or sorted(indices) != list(range(sizes[key])):
                    raise ValueError(f"Invalid linear copy permutation for {key}")
        paths = []
        source_paths = set()
        offset = 0
        for instruction in source.instructions:
            if instruction.i_in < 0:
                continue
            i, j = instruction.i_in, instruction.i_out
            shape = (inputs[i][0], outputs[j][0])
            size = math.prod(shape)
            if size == 0:
                # Raw source block/instruction indices retain zero copies;
                # they contribute neither coefficients nor learned coordinates.
                continue
            path_key = (i, j)
            if path_key in source_paths:
                raise ValueError("Repeated source linear paths are not an independent coordinate map")
            source_paths.add(path_key)
            key = str(self.output_order.blocks[j][1])
            if key not in self.weight_shapes:
                raise ValueError(f"Target linear lacks reference path output {key}")
            target_scale = (
                1 / math.sqrt(self.weight_shapes[key][1])
                if target.channel_normalize
                else 1
            )
            scale = instruction.path_weight / target_scale
            if not math.isfinite(scale) or scale == 0:
                raise ValueError("Linear path scaling must preserve independent coordinates")
            paths.append(
                LinearPath(
                    (offset, offset + size),
                    shape,
                    key,
                    in_ranges[i],
                    out_ranges[j],
                    scale,
                )
            )
            offset += size
        actual_numel = source.weight.numel() if source_numel is None else source_numel
        if offset != actual_numel:
            raise ValueError("Source linear weight shape/instructions are unsupported")
        for key, (d_out, d_in) in self.weight_shapes.items():
            if out_totals.get(key) != d_out:
                raise ValueError(
                    f"Source/target output multiplicity mismatch for {key}"
                )
            if in_totals.get(key) != d_in:
                raise ValueError(f"Source/target input multiplicity mismatch for {key}")
        self.paths = tuple(paths)
        if offset != target.weight_numel:
            raise ValueError("Source/target linear free parameter dimensions differ")
        self.source_numel = offset
        self.target_numel = target.weight_numel

    def __call__(self, weight: torch.Tensor) -> torch.Tensor:
        r"""转置、缩放并合并来源路径，应用声明的输入/输出副本排列。

        Args:
            weight: 一维来源权重张量，长度为source_numel。

        Returns:
            torch.Tensor: 目标规范块顺序的扁平权重，保留输入权重AD连接。
        """
        if weight.ndim != 1 or weight.numel() != self.source_numel:
            raise ValueError("Expected a flat source linear weight vector")
        matrices = {
            key: weight.new_zeros(shape) for key, shape in self.weight_shapes.items()
        }
        for path in self.paths:
            first, last = path.source_slice
            matrix = weight[first:last].reshape(path.source_shape).T * path.scale
            row, endrow = path.output_copies
            col, endcol = path.input_copies
            matrices[path.target_key][row:endrow, col:endcol] = (
                matrices[path.target_key][row:endrow, col:endcol] + matrix
            )
        for key, indices in self.input_copy_order.items():
            if key not in matrices:
                continue  # Valid input block not consumed by any output.
            matrices[key] = gather_axis(
                matrices[key], torch.tensor(indices, device=weight.device), dim=1
            )
        for key, indices in self.output_copy_order.items():
            if key not in matrices:
                continue  # Declared but structurally zero output block.
            matrices[key] = gather_axis(
                matrices[key], torch.tensor(indices, device=weight.device), dim=0
            )
        return (
            torch.cat([matrices[key].flatten() for key in self.weight_shapes])
            if matrices
            else weight[:0]
        )


class ScalarBilinearConversionPlan:
    r"""将第二输入全为偶标量的e3nn uvw路径组装为块双线性权重。

    来源三轴为 (mul_in,mul_attr,mul_out)，目标为 (actual_out,actual_in,actual_attr)。
    路径比例为来源path_weight除以输出表示维数平方根及目标显式归一化系数。

    $$
     W_{target}=\frac{s_{source}}{\sqrt{2l_{out}+1}\,s_{target}}
     \operatorname{Permute}_{(2,0,1)}W_{source}.
    $$

    构造期核对全部属性term为0e、三端multiplicity、唯一非空路径、有限非零尺度
    及参数数目。偏置和其他状态由外围转换登记。

    Args:
        source (object): 提供实际irreps_in1/in2/out、uvw指令和weight的来源张量积。
        target (nn.Module): 公开权重形状、偏移及channel_normalize的PerIrrepsBilinear。
        output_copy_order (Mapping[str,Sequence[int]] | None): 每个目标输出副本对应的来源编号。

    Shape:
        来源一维权重向量映射为目标扁平三轴矩阵序列。
    """

    def __init__(self, source, target, *, output_copy_order=None):
        inputs = list(source.irreps_in1)
        attributes = list(source.irreps_in2)
        outputs = list(source.irreps_out)
        if any(ir.l != 0 or ir.p != 1 for _, ir in attributes):
            raise ValueError(
                "Scalar bilinear conversion requires even scalar attributes"
            )

        self.input_order = IrrepsOrderPlan(inputs)
        self.output_order = IrrepsOrderPlan(outputs)
        self.attribute_order = IrrepsOrderPlan(attributes)
        in_ranges = self.input_order.copy_ranges
        out_ranges = self.output_order.copy_ranges
        attr_ranges = self.attribute_order.copy_ranges
        self.weight_shapes = dict(target.weight_shapes)
        self.weight_offsets = dict(target.weight_offsets)
        self.output_copy_order = dict(output_copy_order or {})
        for key, indices in self.output_copy_order.items():
            if (
                key not in self.weight_shapes
                or sorted(indices) != list(range(self.weight_shapes[key][0]))
            ):
                raise ValueError(f"Invalid bilinear output copy permutation for {key}")
        self.paths = []
        for key, (mu_out, mu_in, mu_attr) in self.weight_shapes.items():
            if (
                self.input_order.copy_totals.get(key, 0) != mu_in
                or self.output_order.copy_totals.get(key, 0) != mu_out
                or self.attribute_order.layout.num_copies != mu_attr
            ):
                raise ValueError("Source/target bilinear multiplicity declarations differ")
        source_paths = set()
        offset = 0
        for inst in source.instructions:
            if inst.connection_mode != "uvw":
                raise ValueError("Expected uvw scalar bilinear paths")
            i, j, k = inst.i_in1, inst.i_in2, inst.i_out
            shape = (inputs[i][0], attributes[j][0], outputs[k][0])
            size = math.prod(shape)
            if size == 0:
                continue
            path_key = (i, j, k)
            if path_key in source_paths:
                raise ValueError("Repeated source bilinear paths are not an independent coordinate map")
            source_paths.add(path_key)
            key = str(outputs[k][1])
            out_dim, mu_in, mu_attr = self.weight_shapes[key]
            target_scale = (
                1 / math.sqrt(mu_in * mu_attr) if target.channel_normalize else 1.0
            )
            scale = inst.path_weight / math.sqrt(outputs[k][1].dim) / target_scale
            if not math.isfinite(scale) or scale == 0:
                raise ValueError("Bilinear path scaling must preserve independent coordinates")
            self.paths.append(
                (
                    offset,
                    offset + size,
                    shape,
                    key,
                    in_ranges[i],
                    attr_ranges[j],
                    out_ranges[k],
                    scale,
                )
            )
            offset += size
        if offset != source.weight.numel() or offset != target.weight_numel:
            raise ValueError("Scalar bilinear parameter freedom/shape mismatch")
        self.source_numel = offset

    def __call__(self, weight):
        r"""按原始副本区间排列并缩放uvw权重，保持可微参数连接。

        Args:
            weight (torch.Tensor): 来源一维权重，长度须等于source_numel。

        Returns:
            torch.Tensor: 按目标块顺序展平的双线性权重。
        """
        if weight.ndim != 1 or weight.numel() != self.source_numel:
            raise ValueError("Expected flat bilinear weights")
        arrays = {
            key: weight.new_zeros(shape) for key, shape in self.weight_shapes.items()
        }
        for start, stop, shape, key, inputs, attrs, outputs, scale in self.paths:
            value = weight[start:stop].reshape(shape).permute(2, 0, 1) * scale
            oi, oj = outputs
            ii, ij = inputs
            ai, aj = attrs
            arrays[key][oi:oj, ii:ij, ai:aj] = arrays[key][oi:oj, ii:ij, ai:aj] + value
        for key, indices in self.output_copy_order.items():
            arrays[key] = gather_axis(
                arrays[key], torch.tensor(indices, device=weight.device), dim=0
            )
        return (
            torch.cat([array.flatten() for array in arrays.values()])
            if arrays
            else weight[:0]
        )
