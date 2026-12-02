r"""MACE 的环境交互与标量属性自连接。

参考实现为 [blocks.py](https://github.com/ACEsuit/mace/blob/4d2da09413ac1407f37cdbb6b81fa28e4c15655e/mace/modules/blocks.py) 和 [irreps_tools.py](https://github.com/ACEsuit/mace/blob/4d2da09413ac1407f37cdbb6b81fa28e4c15655e/mace/modules/irreps_tools.py)。
TensorProductMessage 将发送节点与方向属性按实际路径耦合，并按接收节点聚合。
PerIrrepsBilinear 以标量节点属性调制相同 (l,p) 块。内部扁平系数按
(m,基础副本,通道) 组织，边索引为发送端在前、接收端在后。
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from ....data.keys import (
    EDGE_ATTRS_KEY,
    EDGE_CUTOFF_KEY,
    EDGE_EMBEDDING_KEY,
    EDGE_INDEX_KEY,
    NODE_ATTRS_KEY,
    NODE_FEATURES_KEY,
)
from ....irreps.o3 import Irreps
from ...message_passing import TensorProductMessage
from ....irreps import ChanneledIrreps
from ...mlp import _resolve_keys
from ....core.linears import PerIrrepLinear, PerIrrepsBilinear
from ._common import _base_C
from ...scalar_network import VarianceScalarMLP


class RealAgnosticResidualInteractionBlock(nn.Module):
    r"""MACE 交互块（`RealAgnosticResidualInteractionBlock` 同构）。

    模块连接为`linear_up` → `conv_tp`（TP + scatter）→ `linear`
    （/avg_num_neighbors），自连接交由产品块相加。

    数学定义为

    $$
    \begin{gathered}
    m_i=\bar d^{-1}L\sum_{e:t(e)=i}\operatorname{TP}_{u1u}(L_{\rm up}x_s,Y_e;\operatorname{MLP}(r_e)c_e),\qquad\operatorname{sc}_i=\operatorname{skip\_tp}(x_i,a_i)
    \end{gathered}
    $$

    字典接口

    - 必需读取 `node_attrs`、`node_features`、`edge_attrs`、`edge_embedding`、`edge_index`。
    - 条件读取 可选读取 `edge_cutoff`。
    - 写入与输出 `node_features`、固定键 `node_features_sc`。
    - 返回与副作用 更新并返回传入字典。
    - 字段命名 所列为默认实际键名，经过本模块 `key_mapping` 解析后使用。 `node_features_sc` 由外层 product block 消费。

    Args:
        node_attrs_irreps (Irreps | str): 节点属性 irreps（one-hot）。
        node_feats_irreps (Irreps | ChanneledIrreps | str | tuple): 节点特征 irreps（ChanneledIrreps 或 (base, C)）。
        edge_attrs_irreps (Irreps | str): 边属性 irreps（SH，mul=1）。
        edge_feats_irreps (Irreps | str): 径向不变标量的表示，multiplicity 等于输入宽度。
        target_irreps (Irreps | ChanneledIrreps | str | tuple): 消息输出声明，普通表示使用实际副本数和 C=1，显式通道表示
            分别保存基础副本与输出 C，可与边通道不同。
        hidden_irreps (Irreps | ChanneledIrreps | str | tuple): 隐藏 irreps（skip_tp 输出）。
        avg_num_neighbors: 邻居数归一化常数。
        edge_irreps (Irreps | ChanneledIrreps | str | tuple | None): 线性升维目标（默认 = node_feats_irreps）。
        radial_MLP (typing.Sequence[int] | None): 径向 MLP 维度列表。
        key_mapping: 默认键重映射。

    Attributes:
        output_layout: Declared message output layout. Forward uses flat
            (N,output_layout.flat_dim) storage. Skip output follows hidden_irreps.
    """

    def __init__(
        self,
        node_attrs_irreps,
        node_feats_irreps,
        edge_attrs_irreps,
        edge_feats_irreps,
        target_irreps,
        hidden_irreps,
        avg_num_neighbors: float,
        edge_irreps=None,
        radial_MLP=None,
        key_mapping: Optional[dict[str, str]] = None,
    ):
        super().__init__()
        if radial_MLP is None:
            radial_MLP = [64, 64, 64]
        if edge_irreps is None:
            edge_irreps = node_feats_irreps
        self.avg_num_neighbors = avg_num_neighbors
        self.radial_MLP = radial_MLP

        self._keys = _resolve_keys(
            key_mapping,
            {
                "node_attrs": NODE_ATTRS_KEY,
                "node_features": NODE_FEATURES_KEY,
                "edge_attrs": EDGE_ATTRS_KEY,
                "edge_embedding": EDGE_EMBEDDING_KEY,
                "edge_index": EDGE_INDEX_KEY,
                "edge_cutoff": EDGE_CUTOFF_KEY,
            },
        )

        base_in, C_in = _base_C(node_feats_irreps)
        self._C_in = C_in

        # 第一线性（升维）
        self.linear_up = PerIrrepLinear(
            node_feats_irreps, edge_irreps, bias=False, channel_normalize=True
        )

        base, C = _base_C(edge_irreps)
        self.conv_tp = TensorProductMessage(
            ChanneledIrreps(base, C),
            _base_C(edge_attrs_irreps)[0],
            output_filter={ir for _, ir in _base_C(target_irreps)[0]},
        )
        self.irreps_mid_unmerged = [
            (mul * C, ir) for mul, ir in self.conv_tp.output_blocks
        ]

        input_dim = Irreps(edge_feats_irreps).dim
        self.conv_tp_weights = VarianceScalarMLP(
            [input_dim] + self.radial_MLP + [self.conv_tp.weight_numel],
            torch.nn.functional.silu,
        )

        # 第二线性（mid → target）
        self.irreps_out = Irreps(_base_C(target_irreps)[0])
        self.irreps_mid = self.conv_tp.plan.irreps_out
        self.linear = PerIrrepLinear(
            (self.irreps_mid, self.conv_tp.C),
            target_irreps,
            bias=False,
            channel_normalize=True,
        )
        self.output_layout = self.linear.output_layout

        # 残差（PerIrrepsBilinear：node_attrs 为标量 0e，替代 e3nn FCTP，
        # 2026-08-13；输出直接 equitorch ir_mul，无布局转换）
        base_hidden, C_hidden = _base_C(hidden_irreps)
        base_attrs, C_attrs = _base_C(node_attrs_irreps)
        self.skip_tp = PerIrrepsBilinear(
            base_in * C_in,
            base_attrs * C_attrs,
            base_hidden * C_hidden,
            bias=False,  # 参考 FCTP 无 bias
            channel_normalize=True,  # e3nn FCTP 归一化在 forward
        )

    def forward(self, data: dict) -> dict:
        """一次消息传递（dict → dict，19 §1.5）。"""
        node_attrs = data[self._keys["node_attrs"]]
        x = data[self._keys["node_features"]]
        edge_attrs = data[self._keys["edge_attrs"]]
        edge_feats = data[self._keys["edge_embedding"]]
        edge_index = data[self._keys["edge_index"]]
        cutoff = data.get(self._keys["edge_cutoff"])
        num_nodes = x.shape[0]

        # 残差（先算，node_feats 尚未被 linear_up 覆盖）；x 为 equitorch ir_mul、
        # node_attrs 为 0e 标量（ir_mul == mul_ir）→ 直接传
        sc = self.skip_tp(x, node_attrs)

        x = self.linear_up(x)
        tp_weights = self.conv_tp_weights(edge_feats)
        if cutoff is not None:
            tp_weights = tp_weights * cutoff

        message = self.conv_tp(
            x,
            edge_attrs,
            tp_weights,
            edge_src=edge_index[0],
            edge_dst=edge_index[1],
            num_nodes=num_nodes,
        )
        message = self.linear(message) / self.avg_num_neighbors

        # 残差交予 EquivariantProductBasisBlock 相加（与参考 EPB 语义一致）
        data[self._keys["node_features"]] = message
        data["node_features_sc"] = sc
        return data
