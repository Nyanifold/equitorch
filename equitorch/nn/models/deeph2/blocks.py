"""DeepH-2 图 2 的节点、边局部更新和双预归一化残差。"""

from torch import nn

from ....irreps import ChanneledIrreps, SO2RealIrreps
from ....core import SO2Linear, ScatterSum, ScatterSoftmax, PerIrrepLinear
from ...feature_normalization import IrrepsRMSNorm
from ...gating import SO2GatedMLP
from ...gating import GlobalGatedLinear


class ELCTBlock(nn.Module):
    r"""共享节点局部中间量的边更新与标量多头注意力组合。

    令 F_e 为完整全局到局部映射，N 为相应 RMS 归一化，G 为零频标量门

    $$
     \begin{aligned}
     u_e&=G_n(L_sF_eN_n(x_s)+L_tF_eN_n(x_t)),\\
     v_e&=F_eN_e(h_e),\quad m_e=G_m(u_e+L_mv_e),\\
     x_i'&=x_i+\sum_{e:t(e)=i}F_e^{-1}\sum_h\alpha_{eh}V(m_e)_h,\\
     h_e'&=h_e+F_e^{-1}L_{last}G_e(L_{first}v_e+L_nu_e).
     \end{aligned}
    $$

    logits 从全部局部零频系数生成，每头按接收节点的邻居边 softmax。
    两种全局状态随后分别执行前置 RMS 和全局门控 FFN 残差。

    Args:
        irreps (Irreps): 普通无宇称全局节点/边表示，multiplicity 逐阶声明。
        local_irreps (SO2RealIrreps): 同一表示的完整 SO(2) 限制。
        heads (int): 正注意力头数 H，值映射输出附加独立 H 轴。

    Shape:
        节点 (N,D)、边 (E,D) 输入与同形状输出元组。
        values 将局部 (E,D) 映射到 (E,D,H)，权重 (E,H) 共享到表示轴，
        对头求和后逆旋转并按 target 归约。
    """

    def __init__(self, irreps, local_irreps, heads=4):
        super().__init__()
        if isinstance(heads, bool) or not isinstance(heads, int) or heads < 1:
            raise ValueError("Attention heads must be a positive integer")
        self.node_norm, self.edge_norm = IrrepsRMSNorm(irreps), IrrepsRMSNorm(irreps)
        self.source = SO2Linear(local_irreps, local_irreps)
        self.target = SO2Linear(local_irreps, local_irreps, bias=False)
        self.node_gate = SO2GatedMLP(local_irreps)
        self.edge_first = SO2Linear(local_irreps, local_irreps)
        self.edge_node = SO2Linear(local_irreps, local_irreps, bias=False)
        self.edge_gate = SO2GatedMLP(local_irreps)
        self.edge_last = SO2Linear(local_irreps, local_irreps)
        self.message_edge = SO2Linear(local_irreps, local_irreps)
        self.message_gate = SO2GatedMLP(local_irreps)
        self.values = SO2Linear(local_irreps, ChanneledIrreps(local_irreps, heads))
        self.scalar_width = SO2RealIrreps(local_irreps).get_mul(0)
        self.logits = nn.Linear(self.scalar_width, heads)
        self.softmax, self.scatter = ScatterSoftmax(), ScatterSum()
        self.node_ffn_norm, self.edge_ffn_norm = (
            IrrepsRMSNorm(irreps),
            IrrepsRMSNorm(irreps),
        )
        self.node_ffn = nn.Sequential(
            GlobalGatedLinear(irreps), PerIrrepLinear(irreps, irreps)
        )
        self.edge_ffn = nn.Sequential(
            GlobalGatedLinear(irreps), PerIrrepLinear(irreps, irreps)
        )

    def forward(self, nodes, edges, index, matrices, frame):
        r"""在同一边架更新节点消息和边，再执行全局前馈残差。

        Args:
            nodes (torch.Tensor): 全局节点 (N,D)。
            edges (torch.Tensor): 同表示的全局边 (E,D)。
            index (torch.Tensor): source/target 消息索引 (2,E)。
            matrices (tuple): 每条边正、逆打包表示矩阵。
            frame (LocalFrameMap): 完整局部限制与全局回升组合。

        Returns:
            tuple[torch.Tensor,torch.Tensor]: 更新后的全局节点与边状态。
        """
        forward, inverse = matrices
        node = self.node_norm(nodes)
        edge = self.edge_norm(edges)
        source = self.source(frame.to_local(node[index[0]], forward))
        target = self.target(frame.to_local(node[index[1]], forward))
        intermediate = self.node_gate(source + target)
        local_edge = frame.to_local(edge, forward)
        edge_update = self.edge_last(
            self.edge_gate(self.edge_first(local_edge) + self.edge_node(intermediate))
        )
        message = self.message_gate(intermediate + self.message_edge(local_edge))
        alpha = self.softmax(
            self.logits(message[..., : self.scalar_width]),
            index[1],
            num_nodes=nodes.shape[0],
        )
        values = self.values(message)
        local_message = (values * alpha[:, None, :]).sum(-1)
        nodes = nodes + self.scatter(
            frame.to_global(local_message, inverse), index[1], nodes.shape[0]
        )
        edges = edges + frame.to_global(edge_update, inverse)
        return (
            nodes + self.node_ffn(self.node_ffn_norm(nodes)),
            edges + self.edge_ffn(self.edge_ffn_norm(edges)),
        )
