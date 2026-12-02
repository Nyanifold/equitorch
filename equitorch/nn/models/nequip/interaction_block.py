r"""NequIP 的方向条件消息与节点属性自连接。

参考实现为 [interaction_block.py](https://github.com/mir-group/nequip/blob/0cb886607c20c22c17a4ab7703d8eba7a13b4ad2/nequip/nn/interaction_block.py) 与 [_tp_scatter_base.py](https://github.com/mir-group/nequip/blob/0cb886607c20c22c17a4ab7703d8eba7a13b4ad2/nequip/nn/_tp_scatter_base.py)。
TensorProductMessage 执行节点读取、带权 u1u 耦合与归约。
PerIrrepsBilinear 使用偶标量属性调制相同 (l,p) 块。
此组合按其声明使用 edge_index 第 0 行为接收中心、第 1 行为发送邻居，
输入转换及几何字段与该端点定义对应。
"""

from __future__ import annotations

from typing import Optional

import torch.nn as nn

from ....data.keys import (
    EDGE_ATTRS_KEY,
    EDGE_EMBEDDING_KEY,
    EDGE_INDEX_KEY,
    NODE_ATTRS_KEY,
    NODE_FEATURES_KEY,
)
from ....irreps.channeled import ChanneledIrreps, channeled_coerce
from ....irreps.blocks import IrrepsLayout
from ....irreps.tensor_product import cg_couplings
from ....irreps.o3 import Irreps
from ....core.linears import PerIrrepLinear, PerIrrepsBilinear
from ...message_passing import TensorProductMessage
from ...mlp import ScalarMLPFunction, _resolve_keys
from .norm import AvgNumNeighborsNorm


def tp_path_exists(irreps_in1, irreps_in2, ir_out):
    r"""判断两输入表示是否具有到目标标签的 CG 路径。

    Args:
        irreps_in1 (Irreps | str): 第一输入 Irreps 或字符串。
        irreps_in2 (Irreps | str): 第二输入 Irreps 或字符串。
        ir_out (Irrep | str): 目标 Irrep 或单标签字符串。

    Returns:
        bool: 目标角动量和宇称在任一输入块的 CG 输出中出现时为 True。
    """
    irreps_in1 = Irreps(irreps_in1)
    irreps_in2 = Irreps(irreps_in2)
    if isinstance(ir_out, str):
        from ....irreps.o3 import _parse_irrep_str

        ir_out = _parse_irrep_str(ir_out)
    for _, ir1 in irreps_in1:
        for _, ir2 in irreps_in2:
            for ir in cg_couplings(ir1, ir2):
                if ir.l == ir_out.l and ir.p == ir_out.p:
                    return True
    return False


class InteractionBlock(nn.Module):
    r"""组合方向条件消息、线性通道混合与属性自连接。

    第零端点为接收中心，第一端点为发送邻居。节点归一化在发送端读取之前执行

    $$
     \begin{aligned}
     m_i&=\sum_{e:edge[0,e]=i}\operatorname{TP}_{u1u}
           (n_{z_s}L_1x_s,Y_e;\operatorname{MLP}(R_e)),\\
     y_i&=L_2m_i+\delta_{sc}\operatorname{Bilinear}(x_i,a_i),
     \qquad s=edge[1,e].
     \end{aligned}
    $$

    TensorProductMessage 使用单通道边属性和路径权重。linear_2 将独立路径
    输出映射到声明的基础副本与通道，自连接使用归一化前的原节点特征。

    字典接口

    - 读取 node_features (N,D_in*C_in)、edge_attrs (E,D_edge)、edge_embedding (E,K)、edge_index (2,E)。
    - 自连接还读偶标量 node_attrs (N,D_attr)，邻居缩放按其缓存规则读 atom_types/feature_norm_factor。
    - 写回 node_features (N,D_out*C_out)，归一化可能写 feature_norm_factor (N,1)。
    - 更新并返回传入字典。

    Args:
        irreps_in (dict): 表示字典，node_features 为 ChanneledIrreps，
            node_attrs、edge_attrs、edge_embedding 为普通 Irreps。
        irreps_out (ChanneledIrreps | dict): 输出 ChanneledIrreps，或包含 node_features 声明的字典。
        radial_mlp_depth: 径向隐藏层数。
        radial_mlp_width: 径向隐藏宽度。
        use_sc: 是否构造 PerIrrepsBilinear 自连接。
        is_first_layer: 保存的层位置元数据。
        type_names (Sequence[str] | None): 逐类型邻居统计的类型顺序。
        avg_num_neighbors (float | dict[str,float]): 必须显式给出的固定邻居统计。
        key_mapping: 本模块直接访问字段的重映射。

    Note:
        内层 avg_num_neighbors_norm 单独解析其字段名，默认消费规范字段。
        外层 key_mapping 的配置范围须与内层实际输入一致。
    """

    def __init__(
        self,
        irreps_in,
        irreps_out,
        radial_mlp_depth: int = 1,
        radial_mlp_width: int = 8,
        use_sc: bool = True,
        is_first_layer: bool = False,
        type_names=None,
        avg_num_neighbors=None,
        key_mapping: Optional[dict[str, str]] = None,
    ):
        super().__init__()
        assert isinstance(irreps_in, dict)
        if isinstance(irreps_out, dict):
            assert NODE_FEATURES_KEY in irreps_out
            irreps_out = irreps_out[NODE_FEATURES_KEY]
        feature_spec = channeled_coerce(irreps_in[NODE_FEATURES_KEY], group=Irreps)
        output_spec = channeled_coerce(irreps_out, group=Irreps)
        self.input_layout = IrrepsLayout(feature_spec)
        self.output_layout = IrrepsLayout(output_spec)
        feature_irreps_in = feature_spec.irreps * feature_spec.num_channels
        feature_irreps_out = output_spec.irreps * output_spec.num_channels
        irreps_edge_attr = Irreps(irreps_in[EDGE_ATTRS_KEY])
        # 注意：equitorch ``num_irreps`` = 块数（≠ e3nn 含重数总数）——
        # 输入维数用 ``dim``（全标量 irreps 时 dim = Σmul = 输入维）。
        edge_embedding_dim = Irreps(irreps_in[EDGE_EMBEDDING_KEY]).dim
        irreps_node_attr = Irreps(irreps_in[NODE_ATTRS_KEY])

        self._keys = _resolve_keys(
            key_mapping,
            {
                "node_features": NODE_FEATURES_KEY,
                "node_attrs": NODE_ATTRS_KEY,
                "edge_attrs": EDGE_ATTRS_KEY,
                "edge_embedding": EDGE_EMBEDDING_KEY,
                "edge_index": EDGE_INDEX_KEY,
            },
        )

        # === normalization module ===
        self.avg_num_neighbors_norm = AvgNumNeighborsNorm(
            avg_num_neighbors=avg_num_neighbors, type_names=type_names
        )

        self.use_sc = use_sc
        self.is_first_layer = is_first_layer
        self.feature_irreps_in = feature_irreps_in
        self.feature_irreps_out = feature_irreps_out

        # - Build modules -
        self.linear_1 = PerIrrepLinear(
            irreps_in=feature_spec,
            irreps_out=feature_spec,
            bias=False,
            channel_normalize=True,
        )
        self.tp_scatter = TensorProductMessage(
            feature_spec,
            irreps_edge_attr,
            output_filter={ir for _, ir in feature_irreps_out},
        )
        self.irreps_mid = self.tp_scatter.output_irreps

        # 边 MLP：edge_embedding → TP 逐边权重（按指令序分块）
        self.edge_mlp = ScalarMLPFunction(
            input_dim=edge_embedding_dim,
            output_dim=self.tp_scatter.weight_numel,
            hidden_layers_depth=radial_mlp_depth,
            hidden_layers_width=radial_mlp_width,
            nonlinearity="silu",
            bias=False,
            forward_weight_init=True,
        )

        self.linear_2 = PerIrrepLinear(
            irreps_in=ChanneledIrreps(
                self.tp_scatter.plan.irreps_out, feature_spec.num_channels
            ),
            irreps_out=output_spec,
            bias=False,
            channel_normalize=True,
        )

        self.sc = None
        if self.use_sc:
            # 参考为 FullyConnectedTensorProduct（uvw channel 耦合，第二
            # 输入 node_attrs 为标量 0e）。PerIrrepsBilinear 是其 equitorch 等价
            # 原语（约束 attr 标量、融合 einsum、内置 e3nn 归一化，2026-08-13）
            # ——输出直接 equitorch ir_mul，无布局转换。
            self.sc = PerIrrepsBilinear(
                feature_irreps_in,
                irreps_node_attr,
                feature_irreps_out,
                bias=False,  # 参考 FCTP 无 bias
                channel_normalize=True,  # e3nn FCTP 归一化在 forward（对拍）
            )

    def forward(self, data: dict) -> dict:
        r"""执行发送端缩放、带权消息归约和可选自连接。

        Args:
            data: 满足本层表示与字段声明的工作字典。

        Returns:
            更新节点字段后的同一字典对象。
        """
        x = data[self._keys["node_features"]]
        num_nodes = x.shape[0]

        if self.sc is not None:
            node_attrs = data[self._keys["node_attrs"]]
            # node_attrs 为 0e 标量块（ir_mul 与 mul_ir 展平相同）→ 直接传；
            # 输出 equitorch ir_mul（与 linear_2 一致）
            sc = self.sc(x, node_attrs)

        x = self.linear_1(x)

        # normalize before TP-scatter
        data[self._keys["node_features"]] = x
        data = self.avg_num_neighbors_norm(data)
        x = data[self._keys["node_features"]]

        # === TP and scatter ===
        edge_index = data[self._keys["edge_index"]]
        x = self.tp_scatter(
            x=x,
            edge_attr=data[self._keys["edge_attrs"]],
            edge_weight=self.edge_mlp(data[self._keys["edge_embedding"]]),
            edge_dst=edge_index[0],
            edge_src=edge_index[1],
            num_nodes=num_nodes,
        )

        x = self.linear_2(x)

        if self.sc is not None:
            x = x + sc

        data[self._keys["node_features"]] = x
        return data
