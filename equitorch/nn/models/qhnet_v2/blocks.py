"""QHNetV2 的节点消息、节点局部多体更新和持久 pair 更新。"""

import torch
from torch import nn

from ....irreps import IrrepsLayout
from ....core import SO2Linear, SO2RealGate, ScatterSum
from ....core.segment import segment_extrema
from ...gating import GlobalGatedLinear
from ...gating import SO2GatedMLP
from ...polynomial import SO2Polynomial
from ...feature_normalization import IrrepsRMSNorm
from ...scalar_network import ScalarFeedForward
from .normalization import SO2MagnitudeNorm


class QHNetV2Block(nn.Module):
    r"""依次执行节点消息、局部多体与持久 pair 三条残差支路。

    数学定义为

    $$
     \begin{aligned}
     x'&=\operatorname{Norm}[x+\operatorname{after}\sum_e m_e],\\
     x_i''&=x_i'+\operatorname{Mean}_{e\in\mathcal N_{nearest}(i)}
     F_e^{-1}\operatorname{Gate}\operatorname{Polynomial}(F_ex_i'),\\
     p'&=\operatorname{MagnitudeNorm}
     [p+L_{out}\operatorname{Gate}(L_tF_px_t''+L_sF_px_s'')].
     \end{aligned}
    $$

    F 是完整 SO(3) 到边架 SO(2) 映射。m_e 由发送节点、局部线性/门、径向
    和端点逐副本内积调制产生，再逆旋转。最近邻支路对全部候选方向计算，
    按距离掩码对并列最近方向取平均，无入边节点的该增量为零。

    Args:
        irreps (Irreps): 普通无宇称节点表示，独立 C=1。
        local_irreps (SO2RealIrreps): 同一节点表示的完整局部限制。
        pair_irreps (SO2RealIrreps): 持久局部 pair 表示。
        radial_width (int): 不变径向宽度 K。
        correlation (int): 局部同输入因子数，正整数。
        nearest_rtol (float): 有限非负最近邻相对容差。

    Shape:
        输入节点 (N,D_node) 与 pair (P,D_pair)，输出为相同两种形状的元组。
        该组合消费张量参数，图字典由模型入口组织。
    """

    def __init__(
        self, irreps, local_irreps, pair_irreps, radial_width, correlation, nearest_rtol
    ):
        super().__init__()
        self.layout = IrrepsLayout(irreps)
        self.nearest_rtol = nearest_rtol
        self.before, self.after = GlobalGatedLinear(irreps), GlobalGatedLinear(irreps)
        self.message_linear = SO2Linear(local_irreps, local_irreps)
        self.message_gate = SO2GatedMLP(local_irreps)
        self.radial = nn.Linear(radial_width, radial_width)
        self.invariants = nn.Linear(self.layout.num_copies, radial_width)
        self.modulation = ScalarFeedForward(
            radial_width, radial_width, sum(mu for mu, _ in local_irreps)
        )
        self.modulation_gate = SO2RealGate(None, local_irreps)
        self.node_norm = IrrepsRMSNorm(irreps)
        self.polynomial = SO2Polynomial(local_irreps, local_irreps, correlation)
        self.node_gate = SO2GatedMLP(local_irreps)
        self.pair_left = SO2Linear(local_irreps, pair_irreps)
        self.pair_right = SO2Linear(local_irreps, pair_irreps, bias=False)
        self.pair_gate = SO2GatedMLP(pair_irreps)
        self.pair_out = SO2Linear(pair_irreps, pair_irreps)
        self.pair_norm = SO2MagnitudeNorm(pair_irreps)
        self.scatter = ScatterSum()
        self.mean = ScatterSum(normalize="weighted_avg")

    def _inner_product(self, nodes, edge):
        parts = []
        for block in self.layout.blocks:
            a = nodes[edge[0], block.start : block.stop].unflatten(
                -1, (block.irrep.dim, block.multiplicity)
            )
            b = nodes[edge[1], block.start : block.stop].unflatten(
                -1, (block.irrep.dim, block.multiplicity)
            )
            parts.append((a * b).sum(-2))
        return torch.cat(parts, -1)

    def forward(
        self,
        nodes,
        pairs,
        edge,
        pair,
        radial,
        lengths,
        edge_matrices,
        pair_matrices,
        frame,
    ):
        r"""按同一消息和 pair 坐标声明更新两种状态。

        Args:
            nodes (torch.Tensor): 全局节点 (N,D_node)。
            pairs (torch.Tensor): 持久局部 pair (P,D_pair)。
            edge (torch.Tensor): source/target 消息索引 (2,E)。
            pair (torch.Tensor): source/target pair 索引 (2,P)。
            radial (torch.Tensor): 消息距离编码 (E,K)。
            lengths (torch.Tensor): 消息距离 (E,)，用于 detached 最近邻选择。
            edge_matrices (tuple): 消息边正/逆打包表示矩阵，矩阵行域为 E。
            pair_matrices (tuple): pair 架中节点表示的正/逆矩阵，行域为 P。
            frame (LocalFrameMap): 节点表示的完整频率限制与回升组合。

        Returns:
            tuple[torch.Tensor,torch.Tensor]: 更新后的全局节点及局部 pair。
        """
        forward, inverse = edge_matrices
        transformed = self.before(nodes)
        message = frame.to_local(transformed[edge[0]], forward)
        message = self.message_gate(self.message_linear(message))
        weights = self.modulation(
            self.radial(radial) * self.invariants(self._inner_product(nodes, edge))
        )
        message = frame.to_global(self.modulation_gate(message, weights), inverse)
        update = self.after(self.scatter(message, edge[1], nodes.shape[0]))
        nodes = self.node_norm(nodes + update)

        # 对全部并列最近邻方向取平均，节点编号不会决定局部坐标。
        minimum = segment_extrema(
            lengths.detach(), edge[1], nodes.shape[0], reduce="amin"
        )
        nearest = torch.isclose(
            lengths.detach(), minimum[edge[1]], rtol=self.nearest_rtol, atol=0
        ).to(nodes)
        local = frame.to_local(nodes[edge[1]], forward)
        local = self.node_gate(self.polynomial(local))
        update = frame.to_global(local, inverse)
        nodes = nodes + self.mean(update, edge[1], nodes.shape[0], weights=nearest)

        pair_forward, _ = pair_matrices
        left = self.pair_left(frame.to_local(nodes[pair[1]], pair_forward))
        right = self.pair_right(frame.to_local(nodes[pair[0]], pair_forward))
        # 两个独立输入矩阵等价于端点拼接后的一个 SO(2) Linear。
        pairs = self.pair_norm(pairs + self.pair_out(self.pair_gate(left + right)))
        return nodes, pairs
