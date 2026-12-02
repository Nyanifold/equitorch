"""共享节点读取、带权 CG 张量积与图聚合。"""

from __future__ import annotations

from torch import nn

from ..irreps import Irreps, ChanneledIrreps, IrrepsLayout, TensorProductPlan
from ..core.tensor_product import TensorProduct
from ..core.scatter import ScatterSum
from ..core._indexing import gather_axis


class TensorProductMessage(nn.Module):
    r"""读取节点、计算声明路径上的带权u1u张量积并执行输出聚合。

    数学定义为

    $$
    \begin{gathered}
    m_e=\operatorname{TP}_{u1u}(x_{s(e)},Y_e;w_e),\qquad y_i=\operatorname{ScatterSum}_{t(e)=i}(m_e)
    \end{gathered}
    $$

    TP 路径、副本连接及聚合归一化均由构造声明。边属性保持单独的共享通道。

    Args:
        node_irreps (ChanneledIrreps | tuple): 显式节点系数与通道声明。
        edge_irreps (Irreps | str): 单通道方向表示。
        output_irreps (ChanneledIrreps | tuple | None): 显式输出声明。
            None 为每个合法输入副本对生成独立输出。
        copy_paths (typing.Sequence[tuple[int, int, int]] | None): 实际输入、输入及
            输出副本三元组，None 使用全部路径。
        normalize (str | None): 可选图聚合归一化。
        output_filter (typing.Iterable | None): 自动独立输出模式保留的表示标签。

    Shape: 形状
        特征 (N,D_node*C)，边属性 (E,D_edge)，不变权重 (E,P*C)，按副本路径
        与通道顺序排列。P 的列顺序由 plan.weight_paths 声明。
        输出为 (num_nodes,D_out*C)。

    Attributes:
        plan: 带权张量积的实际路径、权重列与输出布局计划。
        output_blocks: 自动独立输出模式合并前的路径块，显式输出模式为声明块。
    """

    def __init__(
        self,
        node_irreps,
        edge_irreps,
        output_irreps=None,
        *,
        copy_paths=None,
        normalize=None,
        output_filter=None,
    ):
        super().__init__()
        self.node_layout = IrrepsLayout(node_irreps)
        if not self.node_layout.channeled:
            raise ValueError("Weighted messages require explicit channel declarations")
        if output_irreps is None:
            if copy_paths is not None:
                raise ValueError("Explicit copy paths require an output declaration")
            full_plan = TensorProductPlan(
                self.node_layout.irreps, Irreps(edge_irreps), mode="u1u",
                channels=self.node_layout.channels, output_filter=output_filter,
            )
            output_irreps = ChanneledIrreps(
                full_plan.irreps_out, self.node_layout.channels
            )
            copy_paths = full_plan.weight_paths
            self.output_blocks = full_plan.output_blocks
        else:
            if output_filter is not None:
                raise ValueError("Output filtering requires automatic independent outputs")
            self.output_blocks = tuple(IrrepsLayout(output_irreps).irreps)
        self.output_layout = IrrepsLayout(output_irreps)
        if not self.output_layout.channeled:
            raise ValueError("Weighted messages require explicit channel declarations")
        self.edge_layout = IrrepsLayout(Irreps(edge_irreps))
        self.C = self.node_layout.channels
        self.tensor_product = TensorProduct(
            node_irreps,
            self.edge_layout.irreps,
            output_irreps,
            mode="u1u",
            internal_weights=False,
            copy_paths=copy_paths,
        )
        self.plan = self.tensor_product.plan
        self.weight_numel = self.tensor_product.weight_numel
        self.output_irreps = self.output_layout.irreps * self.C
        self.scatter = ScatterSum(normalize=normalize)

    def edge_messages(self, x, edge_attr, edge_weight, *, edge_src):
        r"""读取来源节点并按声明的带权路径生成逐边消息。"""
        if x.ndim != 2 or x.shape[-1] != self.node_layout.flat_dim:
            raise ValueError(
                "Weighted message input does not match declared node layout"
            )
        self.edge_layout.validate(edge_attr)
        E = edge_src.shape[0]
        if edge_attr.shape[0] != E or edge_weight.shape != (E, self.weight_numel):
            raise ValueError("Weighted message path-weight shape differs")
        gathered = gather_axis(x, edge_src, dim=0).unflatten(
            -1, (self.node_layout.dim, self.C)
        )
        weights = edge_weight.unflatten(
            -1, (len(self.plan.copy_paths), self.C)
        ).transpose(-1, -2)
        return self.tensor_product(gathered, edge_attr, weights).flatten(-2)

    def forward(
        self,
        x,
        edge_attr,
        edge_weight,
        *,
        edge_src,
        edge_dst,
        num_nodes,
        edge_scale=None,
    ):
        r"""按声明的 CG 连接计算消息后执行节点归约。

        Args:
            x (torch.Tensor): 规范扁平节点特征 (N,D_node*C)。
            edge_attr (torch.Tensor): 单通道边属性 (E,D_edge)。
            edge_weight (torch.Tensor): 不变逐路径权重 (E,P*C)。
            edge_src (torch.Tensor): 发送节点索引 (E,)。
            edge_dst (torch.Tensor): 接收节点索引 (E,)。
            num_nodes (int): 输出节点数 N。
            edge_scale (torch.Tensor | None): 可选不变逐边缩放，参与 ScatterSum 的加权归一化。

        Returns:
            torch.Tensor: 聚合节点特征 (num_nodes,D_out*C)。
        """
        output = self.edge_messages(x, edge_attr, edge_weight, edge_src=edge_src)
        return self.scatter(output, edge_dst, num_nodes=num_nodes, weights=edge_scale)
