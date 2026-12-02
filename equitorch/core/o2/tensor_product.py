"""具有独立频率副本、耦合分支与通道声明的 SO(2) 张量积。"""

from __future__ import annotations

import math

import cuequivariance as cue
import numpy as np
import torch
from torch import nn

from ...irreps import ChanneledIrreps, IrrepsLayout, SO2RealIrreps
from ...irreps.o2_tensor_product import SO2TensorProductPlan
from .._indexing import gather_axis
from .._execution import weighted_tp_grouping_enabled
from ..tensor_product import _CuetExecution, _declared_channels


def _coefficients(path):
    """以 float64 构造 cos/sin 基下的实际双线性耦合张量。"""
    left, right, out = path.irreps
    values = np.zeros((left.dim, right.dim, out.dim), dtype=np.float64)
    if path.branch == "product":
        for component in range(out.dim):
            values[
                0 if left.m == 0 else component,
                0 if right.m == 0 else component,
                component,
            ] = 1
    elif path.branch == "pseudoproduct":
        # 0o ⊗ m -> m (cos/sin 顺序下左乘 J: (c, s) -> (-s, c))
        values[
            0 if left.m == 0 else 1,
            0 if right.m == 0 else 1,
            0,
        ] = -1
        values[
            0 if left.m == 0 else 0,
            0 if right.m == 0 else 0,
            1,
        ] = 1
    elif path.branch == "dot":
        values[0, 0, 0] = values[1, 1, 0] = 1
    elif path.branch == "cross":
        values[0, 1, 0], values[1, 0, 0] = 1, -1
    else:
        values[0, 0, 0] = 1
        if path.branch == "sum":
            values[1, 1, 0] = -1
            values[0, 1, 1] = values[1, 0, 1] = 1
        else:
            values[1, 1, 0] = 1
            sign = 1 if left.m > right.m else -1
            values[1, 0, 1], values[0, 1, 1] = sign, -sign
    return values * path.coefficient_scale


def _copy_order(layout):
    """将规范分量优先存储展开为后端的逐基础副本段。"""
    return tuple(
        block.start + component * block.multiplicity + copy
        for block in layout.blocks
        for copy in range(block.multiplicity)
        for component in range(block.irrep.dim)
    )


class _SO2TPBackend(_CuetExecution):
    """使用共享可重建 cuEq 执行器缩并固定 SO(2) 分支。"""

    def __init__(self, plan, layouts):
        super().__init__()
        subscripts = {
            "uuu": "u,iu,ju,ku+ijk",
            "u1u": "uv,iu,jv,ku+ijk",
            "uu1": "uw,iu,ju,kw+ijk",
        }
        descriptor = cue.SegmentedTensorProduct.from_subscripts(subscripts[plan.mode])
        for operand, layout in enumerate(layouts, start=1):
            for mu, ir in layout.irreps:
                for _ in range(mu):
                    descriptor.add_segment(operand, (ir.dim, layout.channels))
        for path in plan.copy_paths:
            indices = (*path.inputs, path.output)
            shape = (plan.channels,) if plan.mode == "uuu" else (plan.channels, 1)
            descriptor.add_path(shape, *indices, c=_coefficients(path))
        self._initialize_execution(
            cue.SegmentedPolynomial.eval_last_operand(descriptor)
        )

    def forward(self, inputs):
        """计算通用逐路径带权 SO(2) 多项式。"""
        return self._tp([value.contiguous() for value in inputs])[0]


class _SO2FullTPBackend(_CuetExecution):
    """按频率分支批量处理全部副本对，输出使用副本优先顺序。"""

    def __init__(self, plan, layouts):
        super().__init__()
        subscripts = {
            "uuu": "aiu,bju,abku+ijk",
            "u1u": "aiu,bjv,abku+ijk",
            "uu1": "aiu,bju,abk+ijk",
        }[plan.mode]
        descriptor = cue.SegmentedTensorProduct.from_subscripts(subscripts)
        for operand, layout in enumerate(layouts[:2]):
            for mu, ir in layout.irreps:
                descriptor.add_segment(operand, (mu, ir.dim, layout.channels))
        groups = {}
        for path in plan.copy_paths:
            groups.setdefault((*path.input_blocks, path.branch), path)
        # 输出副本由完整计划分配，按每组首个输出副本排序恢复其段序。
        for path in sorted(groups.values(), key=lambda value: value.output):
            first, second = path.input_blocks
            mu = layouts[0].blocks[first].multiplicity
            nu = layouts[1].blocks[second].multiplicity
            dim = path.irreps[2].dim
            shape = (mu, nu, dim) + (() if plan.mode == "uu1" else (plan.channels,))
            output = descriptor.add_segment(2, shape)
            descriptor.add_path(first, second, output, c=_coefficients(path))
        self._initialize_execution(cue.SegmentedPolynomial.eval_last_operand(descriptor))

    def forward(self, inputs):
        """用声明的副本批次轴缩并。"""
        return self._tp([value.contiguous() for value in inputs])[0]


class _SO2Product(nn.Module):
    """共享数学计划、布局桥接和带权缩并执行。"""

    def __init__(
        self,
        irreps_in1,
        irreps_in2,
        irreps_out,
        mode,
        paths,
        internal_weights,
        copy_paths,
        irreps_out_filter,
        irrep_normalization,
        path_normalization,
        *,
        weighted,
    ):
        super().__init__()
        self.input_layouts = tuple(
            IrrepsLayout(value, SO2RealIrreps) for value in (irreps_in1, irreps_in2)
        )
        first, second = self.input_layouts
        self.C = _declared_channels(self.input_layouts, mode)
        self.plan = SO2TensorProductPlan(
            first.irreps,
            second.irreps,
            None
            if irreps_out is None
            else IrrepsLayout(irreps_out, SO2RealIrreps).irreps,
            mode=mode,
            channels=self.C,
            paths=paths,
            copy_paths=copy_paths,
            output_filter=irreps_out_filter,
            irrep_normalization=irrep_normalization,
            path_normalization=path_normalization,
        )
        if irreps_out is None:
            irreps_out = (
                ChanneledIrreps(self.plan.irreps_out, 1 if mode == "uu1" else self.C)
                if first.channeled
                else self.plan.irreps_out
            )
        self.output_layout = IrrepsLayout(irreps_out, SO2RealIrreps)
        _declared_channels((*self.input_layouts, self.output_layout), mode)
        self.mode, self.internal_weights, self.weighted = (
            mode,
            internal_weights,
            weighted,
        )
        self.irreps_in1, self.irreps_in2 = first.irreps, second.irreps
        self.irreps_out = self.output_layout.irreps
        self.weight_numel = self.C * len(self.plan.copy_paths) if weighted else 0
        self.num_paths = len(self.plan.paths)
        self.register_parameter(
            "weights",
            nn.Parameter(torch.randn(self.C, len(self.plan.copy_paths)))
            if internal_weights
            else None,
        )
        layouts = (*self.input_layouts, self.output_layout)
        orders = tuple(_copy_order(layout) for layout in layouts)
        inverse = [0] * self.output_layout.dim
        for segment, canonical in enumerate(orders[-1]):
            inverse[canonical] = segment
        self.identity_orders = tuple(
            order == tuple(range(len(order))) for order in orders
        )
        for name, order in zip(
            ("first_order", "second_order", "output_order"), (*orders[:2], inverse)
        ):
            self.register_buffer(
                name, torch.tensor(order, dtype=torch.long), persistent=False
            )
        self.grouped_execution = weighted and weighted_tp_grouping_enabled() and any(
            group.pattern != "sparse" and len(group.path_indices) > 1
            for group in self.plan.execution_groups
        )
        if self.grouped_execution:
            from .._weighted_tp import GroupedWeightedTP

            coefficients = [
                _coefficients(self.plan.copy_paths[group.path_indices[0]])
                for group in self.plan.execution_groups
            ]
            self.backend = GroupedWeightedTP(self.plan, layouts, coefficients)
        else:
            self.backend = (
                _SO2TPBackend(self.plan, layouts) if weighted
                else _SO2FullTPBackend(self.plan, layouts)
            )

    @property
    def weight_paths(self):
        """返回各权重列的输入副本、输出副本和耦合分支。"""
        return self.plan.weight_paths

    def _evaluate(self, x1, x2, weight):
        for value, layout in zip((x1, x2), self.input_layouts):
            layout.validate(value)
        first, second = (
            value if layout.channeled else value.unsqueeze(-1)
            for value, layout in zip((x1, x2), self.input_layouts)
        )
        if self.weighted:
            weight = self.weights if weight is None else weight
            expected = (self.C, len(self.plan.copy_paths))
            if weight is None or weight.ndim < 2 or weight.shape[-2:] != expected:
                raise ValueError(
                    f"SO(2) TP requires weights with trailing shape {expected}"
                )
        shape = torch.broadcast_shapes(
            first.shape[:-2],
            second.shape[:-2],
            weight.shape[:-2] if self.weighted else (),
        )
        N = math.prod(shape)
        if N == 0:
            connection = x1.square().sum() + x2.square().sum()
            if self.weighted:
                connection = connection + weight.square().sum()
            result = (
                x1.new_zeros(
                    *shape, self.output_layout.dim, self.output_layout.channels
                )
                + connection * 0
            )
        else:
            operands = []
            for value, layout, order, identity in zip(
                (first, second),
                self.input_layouts,
                (self.first_order, self.second_order),
                self.identity_orders[:2],
            ):
                value = value.expand(*shape, layout.dim, layout.channels)
                if not identity and not self.grouped_execution:
                    value = gather_axis(value, order, dim=-2)
                operands.append(value.reshape(N, layout.flat_dim))
            if self.weighted:
                packed = weight.transpose(-1, -2).flatten(-2)
                if math.prod(packed.shape[:-1]) == 1:
                    packed = packed.reshape(1, self.weight_numel)
                else:
                    packed = packed.expand(*shape, self.weight_numel).reshape(
                        N, self.weight_numel
                    )
                operands.insert(0, packed)
            result = self.backend(operands).reshape(
                *shape, self.output_layout.dim, self.output_layout.channels
            )
            if not self.identity_orders[-1] and not self.grouped_execution:
                result = gather_axis(result, self.output_order, dim=-2)
        return result if self.output_layout.channeled else result.squeeze(-1)


class TensorProductO2(_SO2Product):
    r"""按显式副本路径直接执行带权 SO(2) 张量积。

    数学定义为

    $$
    \begin{gathered}
    z^{(m_3)}_{k\rho c}=\sum_{(i,j,k,b)\in\mathcal P}w_{ijkbc}\,s_{ijkb}\sum_{\alpha,\beta}C^{m_3,b}_{\rho\alpha\beta}x^{(m_1)}_{i\alpha c}y^{(m_2)}_{j\beta c}
    \end{gathered}
    $$

    C 为实 SO(2) 耦合分支系数，频率满足和或差选择规则。同频非零分量包括 sum、dot、cross 分支。通道连接按 uuu、u1u、uu1 声明。

    两输入共同变换时，固定 CG 映射满足交织关系
    C(rho_1(g) tensor rho_2(g))=rho_out(g)C。路径权重承载平凡表示，
    O(3) 下为偶标量，SO(3) 或 SO(2) 下为不变标量。因此对固定权重有

    $$
     F(\rho_1(g)x,\rho_2(g)y;w)=\rho_{\rm out}(g)F(x,y;w).
    $$

    若外部权重由输入生成，还须满足 w(rho_1(g)x,rho_2(g)y)=w(x,y)。

    Args:
        irreps_in1 (SO2RealIrreps | ChanneledIrreps | str | tuple): 第一输入。
        irreps_in2 (SO2RealIrreps | ChanneledIrreps | str | tuple): 第二输入。
        irreps_out (SO2RealIrreps | ChanneledIrreps | str | tuple | None): 输出声明。
            None 为每个输入副本对及耦合分支生成独立输出。
        mode (str): uuu 三端同 C，u1u 第二端 C=1，uu1 输出 C=1 并对输入通道求和。
        paths (typing.Sequence | None): 基础块四元组 (i,j,k,branch)。
        internal_weights (bool): 是否持有 (C,P) 独立路径权重。
        copy_paths (typing.Sequence | None): 规范全局副本四元组 (I,J,K,branch)。
        irreps_out_filter (typing.Iterable | None): 自动输出保留的整数频率或 SO2Irrep。
        irrep_normalization (str): component 使各耦合分量系数具有单位平方和，none 为原始复乘。
        path_normalization (str): element 按输出副本的实际入路径数归一化，none 使用原始尺度。

    Shape:
        普通表示使用 (...,D)，显式通道表示使用 (...,D,C)。前导轴与外部权重
        (...,C,P) 按 PyTorch 规则广播，各频率基础副本数独立。

    Attributes:
        plan: SO2TensorProductPlan，包含分支、副本连接及权重列坐标。
        weights: 可选内部参数 (C,P)。
        weight_numel: C*P。
        output_layout: 构造期确定的规范输出存储。
    """

    def __init__(
        self,
        irreps_in1,
        irreps_in2,
        irreps_out=None,
        mode="uuu",
        paths=None,
        internal_weights=True,
        *,
        copy_paths=None,
        irreps_out_filter=None,
        irrep_normalization="component",
        path_normalization="element",
    ):
        super().__init__(
            irreps_in1,
            irreps_in2,
            irreps_out,
            mode,
            paths,
            internal_weights,
            copy_paths,
            irreps_out_filter,
            irrep_normalization,
            path_normalization,
            weighted=True,
        )

    def forward(self, x1, x2, weight=None):
        r"""计算带权耦合，外部权重覆盖内部参数。

        Args:
            x1 (torch.Tensor): 第一输入，采用构造声明的存储。
            x2 (torch.Tensor): 第二输入，采用构造声明的存储。
            weight (torch.Tensor | None): 共享或带前导广播轴的 (...,C,P) 权重。

        Returns:
            torch.Tensor: 采用 output_layout 声明存储的张量积。

        Note:
            外部路径权重为不变标量，条件权重生成器须保持两输入共同群作用下的不变性。
        """
        return self._evaluate(x1, x2, weight)


class FullTensorProductO2(_SO2Product):
    r"""计算每个输入副本对的独立无权重 SO(2) 耦合分解。

    数学定义为

    $$
    \begin{gathered}
    z^{(m_3,b)}_{(i,j)\rho c}=s_b\sum_{\alpha,\beta}C^{m_3,b}_{\rho\alpha\beta}x^{(m_1)}_{i\alpha c}y^{(m_2)}_{j\beta c}
    \end{gathered}
    $$

    每个输入副本对及分支生成独立输出。分支及通道归一化使用构造声明。

    Args:
        irreps_in1 (SO2RealIrreps | ChanneledIrreps | str | tuple): 第一输入。
        irreps_in2 (SO2RealIrreps | ChanneledIrreps | str | tuple): 第二输入。
        mode (str): uuu、u1u 或 uu1 通道连接。
        irreps_out_filter (typing.Iterable | None): 保留的整数频率或 SO2Irrep。
        irrep_normalization (str): component 或 none。
        path_normalization (str): element 或 none。

    Shape:
        规范 cos/sin、基础副本和通道布局，前导采样轴支持广播。
        两个相同非零频率产生 sum、dot、cross 三个独立分支。
    """

    def __init__(
        self,
        irreps_in1,
        irreps_in2,
        mode="uuu",
        irreps_out_filter=None,
        *,
        irrep_normalization="component",
        path_normalization="element",
    ):
        super().__init__(
            irreps_in1,
            irreps_in2,
            None,
            mode,
            None,
            False,
            None,
            irreps_out_filter,
            irrep_normalization,
            path_normalization,
            weighted=False,
        )

    def forward(self, x1, x2):
        """将两个输入分解为规范排列的独立输出。

        Args:
            x1 (torch.Tensor): 第一输入，采用构造声明的存储。
            x2 (torch.Tensor): 第二输入，采用构造声明的存储。

        Returns:
            torch.Tensor: 构造期确定的规范耦合输出。
        """
        return self._evaluate(x1, x2, None)


SO2TensorProduct = TensorProductO2
SO2FullTensorProduct = FullTensorProductO2
