r"""相同 SO(3)/O(3) 不可约表示副本间的固定线性路由计划。

路由系数对同一副本的全部表示分量与独立通道共享。构造时生成系数索引，
运行时模块依据该计划执行选择、嵌入和求和。
"""

from __future__ import annotations

from dataclasses import dataclass
import math

from .blocks import IrrepsLayout
from .channeled import _has_o2_prefix, _representation_class
from .o2 import IrrepO2, IrrepsO2
from .o3 import Irrep, Irreps


@dataclass(frozen=True)
class CopyRoute:
    r"""同一不可约表示的两个基础副本之间的固定标量映射。

    $$
     (i,j,s)\in\mathcal R\quad\Longrightarrow\quad y_{jm}\mathrel{+}=s x_{im}.
    $$

    Attributes:
        irrep (Irrep): 来源和目标共享的 SO(3)/O(3) 标签。
        source (int): 来源块内副本索引。
        destination (int): 目标块内副本索引。
        scale (float): 对全部表示分量与独立通道共享的固定实系数。
    """

    irrep: Irrep | IrrepO2
    source: int
    destination: int
    scale: float = 1.0


class IrrepsRoutingPlan:
    r"""在构造期将固定副本路由展开为系数索引。

    $$
     R_{jm,in}=\sum_{(i,j,s)\in\mathcal R}s\delta_{mn},\qquad y=Rx.
    $$

    Args:
        irreps_in (Irreps | ChanneledIrreps | str | tuple): 普通扁平或显式通道输入。
        irreps_out (Irreps | ChanneledIrreps | str | tuple): 通道声明与输入相同的输出。
        routes (typing.Sequence[CopyRoute] | None): 固定路由。None 匹配各同标签块
            的前若干副本，舍去多余输入并对缺失输出补零。

    Attributes:
        source_indices (tuple[int, ...]): 每个路由分量读取的输入位置。
        destination_indices (tuple[int, ...]): 每个路由分量累加的输出位置。
        scales (tuple[float, ...]): 对各表示分量重复的固定系数。

    Note:
        输入与输出使用同一群，相同 irrep 的多个来源路由可在目标副本处相加。
        前导轴与独立通道保持各自索引。
    """

    def __init__(self, irreps_in, irreps_out, routes=None, *, group=None):
        def _infer_group(value):
            inner = value[0] if isinstance(value, tuple) and len(value) == 2 else value
            if isinstance(inner, IrrepsO2) or _has_o2_prefix(inner):
                return IrrepsO2
            return Irreps

        if group is not None:
            grp_cls, _ = _representation_class(group)
            in_cls = out_cls = grp_cls
        else:
            in_cls = _infer_group(irreps_in)
            out_cls = _infer_group(irreps_out)
            if in_cls is not out_cls:
                raise TypeError("Routing cannot mix O(3)/SO(3) and O(2)/SO(2) irreps")

        self.input_layout = IrrepsLayout(irreps_in, group=in_cls)
        self.output_layout = IrrepsLayout(irreps_out, group=out_cls)
        a, b = self.input_layout, self.output_layout
        if (a.channeled, a.channels) != (b.channeled, b.channels):
            raise ValueError("Routing channel declarations differ")
        if in_cls is IrrepsO2:
            if a.irreps.has_parity != b.irreps.has_parity:
                raise ValueError("Routing cannot mix O(2) and SO(2) labels")
        elif len({ir.p is None for layout in (a, b) for _, ir in layout.irreps}) > 1:
            raise ValueError("Routing cannot mix O(3) and SO(3) labels")
        inputs = {block.irrep: block for block in a.blocks}
        outputs = {block.irrep: block for block in b.blocks}
        if routes is None:
            routes = [
                CopyRoute(ir, copy, copy)
                for ir, block in outputs.items()
                if ir in inputs
                for copy in range(min(block.multiplicity, inputs[ir].multiplicity))
            ]
        self.routes = tuple(routes)
        source, destination, scales = [], [], []
        for route in self.routes:
            if route.irrep not in inputs or route.irrep not in outputs:
                raise ValueError("Routing references an absent representation")
            left, right = inputs[route.irrep], outputs[route.irrep]
            if any(
                isinstance(value, bool) or not isinstance(value, int)
                for value in (route.source, route.destination)
            ) or not (
                0 <= route.source < left.multiplicity
                and 0 <= route.destination < right.multiplicity
            ):
                raise ValueError("Routing copy index out of range")
            if not math.isfinite(route.scale):
                raise ValueError("Routing scales must be finite")
            for m in range(route.irrep.dim):
                source.append(left.start + m * left.multiplicity + route.source)
                destination.append(
                    right.start + m * right.multiplicity + route.destination
                )
                scales.append(float(route.scale))
        self.source_indices = tuple(source)
        self.destination_indices = tuple(destination)
        self.scales = tuple(scales)
