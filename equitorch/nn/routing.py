"""共享的无参数表示副本路由。"""

import torch
from torch import nn
from ..irreps.routing import IrrepsRoutingPlan
from ..core._indexing import gather_axis
from ..core.segment import segment_sum


class IrrepsRoute(nn.Module):
    r"""用固定等变映射选择、嵌入或求和表示副本。

    数学定义为

    $$
    \begin{gathered}
    y_{jmc}=\sum_{i:(i,j)\in\mathcal R}s_{ij}x_{imc}
    \end{gathered}
    $$

    路由只连接相同 irrep 的副本。未覆盖的输出坐标为零。

    Args:
        irreps_in (equitorch.irreps.Irreps | equitorch.irreps.ChanneledIrreps | str | tuple): 普通
            扁平或显式带通道输入声明。
        irreps_out (equitorch.irreps.Irreps | equitorch.irreps.ChanneledIrreps | str | tuple): 独立通道匹配的输出声明。
        routes (typing.Sequence[equitorch.irreps.CopyRoute] | None): 显式副本路由序列，
            None 选择最前方匹配副本。

    Shape: 形状
        普通布局为 (...,D)，带通道布局为 (...,D,C)，前导样本、特征组及通道
        保留各自独立含义。
    """

    def __init__(self, irreps_in, irreps_out, routes=None):
        super().__init__()
        self.plan = IrrepsRoutingPlan(irreps_in, irreps_out, routes)
        self.irreps_in = self.plan.input_layout.irreps
        self.irreps_out = self.plan.output_layout.irreps
        self.is_identity = (
            self.plan.input_layout.dim == self.plan.output_layout.dim
            and self.plan.source_indices
            == self.plan.destination_indices
            == tuple(range(self.plan.input_layout.dim))
            and all(scale == 1 for scale in self.plan.scales)
        )
        for name, values in [
            ("source_indices", self.plan.source_indices),
            ("destination_indices", self.plan.destination_indices),
        ]:
            self.register_buffer(
                name, torch.tensor(values, dtype=torch.long), persistent=False
            )
        # Python float64 route mathematics survives arbitrary dtype/device moves.
        self.register_buffer(
            "scales",
            torch.tensor(self.plan.scales, dtype=torch.float64),
            persistent=False,
        )

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        self.scales = torch.tensor(
            self.plan.scales, device=self.scales.device, dtype=self.scales.dtype
        )
        return self

    def forward(self, x):
        r"""应用固定逐分量路由并保留零梯度连接。"""
        a, b = self.plan.input_layout, self.plan.output_layout
        a.validate(x)
        if self.is_identity:
            return x
        value = x if a.channeled else x.unsqueeze(-1)
        selected = gather_axis(value, self.source_indices, dim=-2)
        weights = self.scales.to(value).reshape(*([1] * (value.ndim - 2)), -1, 1)
        output = segment_sum(
            (selected * weights).movedim(-2, 0), self.destination_indices, b.dim
        ).movedim(0, -2)
        return output if b.channeled else output.squeeze(-1)
