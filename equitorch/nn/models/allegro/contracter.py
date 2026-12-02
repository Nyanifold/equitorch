r"""Allegro 的节点读取、独立通道CG收缩和来源块序/参数计划。
"""

from collections import Counter
import math

import torch
from torch import nn

from ....irreps import ChanneledIrreps, IrrepsOrderPlan
from ....irreps.tensor_product import cg_couplings
from ....core.tensor_product import TensorProduct
from ....core._indexing import gather_axis


class Contracter(nn.Module):
    r"""读取第二输入的指定行并执行独立通道加权CG路径。

    $$
     y_e=\operatorname{TP}_{uuu}(x_{1,e},x_{2,idxs(e)};w).
    $$

    Args:
        irreps_in1 (Irreps | str | typing.Sequence): 按来源次序给定的基础块，每块multiplicity为1。
        irreps_in2 (Irreps | str | typing.Sequence): 第二输入的来源基础块。
        irreps_out (Irreps | str | typing.Sequence): 输出来源基础块，重复标签转为独立规范副本。
        mul (int): 三端完全对齐的正独立通道数C。
        instructions (typing.Sequence | None): 来源块索引三元组，None枚举所有CG有效路径。
        path_channel_coupling (bool): True每通道/路径独立参数，False所有通道共享路径参数。
        scatter_factor (object): 保存的来源执行元数据。
        irrep_normalization (str | None): component使用共享CG，None使用单位Wigner-3j缩放。

    Attributes:
        weights: (C,P)或(P,)参数，按规范副本路径的出现次序保存。
        path_keys: 规范全局副本三元组，重复指令保留独立参数。
        input_orders: 三端实际构造块序的IrrepsOrderPlan。
        tp: 具有显式通道/副本路径及外部权重的共享TensorProduct。

    Shape:
        x1(E,D1,C)、x2(N,D2,C)、整数idxs(E,)生成(E,Dout,C)。
        特征为规范分量/副本存储，来源特征布局转换与参数转换分别声明。

    Note:
        重复参数在前向中汇入同一数学路径，输出逐边生成。
    """

    def __init__(
        self,
        irreps_in1,
        irreps_in2,
        irreps_out,
        mul,
        instructions=None,
        path_channel_coupling=True,
        scatter_factor=None,
        irrep_normalization="component",
    ):
        super().__init__()
        if isinstance(mul, bool) or not isinstance(mul, int) or mul < 1:
            raise ValueError("Contracter channels must be a positive integer")
        if irrep_normalization not in (None, "component"):
            raise ValueError("Contracter normalization must be component or None")
        self.mul = mul
        self.path_channel_coupling = bool(path_channel_coupling)
        self.scatter_factor = scatter_factor
        self.irrep_normalization = irrep_normalization
        self.input_orders = tuple(
            IrrepsOrderPlan.from_spec(spec)
            for spec in (irreps_in1, irreps_in2, irreps_out)
        )
        if any(
            multiplicity != 1
            for order in self.input_orders
            for multiplicity, _ in order.blocks
        ):
            raise ValueError("Strided source blocks require multiplicity one")
        self.irreps_in1, self.irreps_in2, self.irreps_out = (
            order.canonical_irreps for order in self.input_orders
        )
        self.base_dim1, self.base_dim2, self.base_dim_out = (
            ir.dim for ir in (self.irreps_in1, self.irreps_in2, self.irreps_out)
        )
        blocks = tuple(order.blocks for order in self.input_orders)
        source_paths = (
            [
                (i, j, k)
                for k, (_, out) in enumerate(blocks[2])
                for i, (_, left) in enumerate(blocks[0])
                for j, (_, right) in enumerate(blocks[1])
                if out in cg_couplings(left, right)
            ]
            if instructions is None
            else list(instructions)
        )
        copies = []
        for order in self.input_orders:
            offsets = {block.irrep: block.copy_start for block in order.layout.blocks}
            copies.append(
                tuple(
                    offsets[ir] + order.copy_ranges[i][0]
                    for i, (_, ir) in enumerate(order.blocks)
                )
            )
        native_paths = []
        for path in source_paths:
            if len(path) != 3 or any(type(i) is not int for i in path):
                raise ValueError("Instructions must be integer triples")
            if any(not 0 <= i < len(blocks[axis]) for axis, i in enumerate(path)):
                raise ValueError("Instruction source block index out of range")
            i, j, k = path
            if blocks[2][k][1] not in cg_couplings(blocks[0][i][1], blocks[1][j][1]):
                raise ValueError("Instruction violates CG selection rules")
            native_paths.append(tuple(copies[axis][i] for axis, i in enumerate(path)))
        if not native_paths:
            raise ValueError("No TP paths available")
        self.path_keys = tuple(sorted(native_paths))
        self.num_paths = len(self.path_keys)
        self.tp = TensorProduct(
            *(
                ChanneledIrreps(order.canonical_irreps, mul)
                for order in self.input_orders
            ),
            mode="uuu",
            copy_paths=sorted(set(native_paths)),
            internal_weights=False,
        )
        lookup = {path: i for i, path in enumerate(self.tp.plan.weight_paths)}
        self.register_buffer(
            "path_indices",
            torch.tensor([lookup[path] for path in self.path_keys]),
            persistent=False,
        )
        output_copies = [
            ir for multiplicity, ir in self.irreps_out for _ in range(multiplicity)
        ]
        self._normalization_values = tuple(
            1.0
            if irrep_normalization == "component"
            else 1.0 / math.sqrt(output_copies[p[2]].dim)
            for p in self.tp.plan.weight_paths
        )
        self.register_buffer(
            "normalization_scale",
            torch.tensor(self._normalization_values),
            persistent=False,
        )
        shape = (
            (mul, self.num_paths) if self.path_channel_coupling else (self.num_paths,)
        )
        self.weights = nn.Parameter(torch.randn(shape))
        self.path_fans = dict(Counter(path[2] for path in self.tp.plan.weight_paths))

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        self.normalization_scale = self.weights.new_tensor(self._normalization_values)
        return self

    def forward(self, x1, x2, idxs):
        r"""在规范特征上应用独立路径参数。

        Args:
            x1 (torch.Tensor): 第一输入(E,D1,C)。
            x2 (torch.Tensor): 第二输入(N,D2,C)。
            idxs (torch.Tensor): 读取第二输入行的整数索引(E,)。

        Returns:
            torch.Tensor: 规范输出副本次序的加权收缩(E,Dout,C)。
        """
        if x1.shape[1:] != (self.base_dim1, self.mul) or x2.shape[1:] != (
            self.base_dim2,
            self.mul,
        ):
            raise ValueError("Contracter features differ from declared layouts")
        values = (
            self.weights
            if self.path_channel_coupling
            else self.weights.unsqueeze(0).expand(self.mul, -1)
        )
        core_weights = (
            values.new_zeros(self.mul, len(self.tp.plan.weight_paths)).scatter_add(
                -1, self.path_indices.expand(self.mul, -1), values
            )
            * self.normalization_scale
        )
        return self.tp(x1, gather_axis(x2, idxs, dim=0), core_weights)

    def extra_repr(self):
        r"""返回表示、独立通道数和参数路径数。
        """
        return f"{self.irreps_in1} x {self.irreps_in2} -> {self.irreps_out}; C={self.mul}, P={self.num_paths}"
