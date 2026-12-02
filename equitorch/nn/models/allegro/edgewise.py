r"""Allegro 逐边值的中心节点归约与平均邻居数缩放。

来源为 allegro/nn/edgewise.py。图节点数由pos/atom_types显式给出，
聚合到edge_index[0]，经固定统计缩放后除以sqrt(2)。
"""

from __future__ import annotations

from math import sqrt
from typing import Dict, Optional, Sequence, Union

import torch
import torch.nn as nn

from ....data.keys import (
    ATOM_TYPE_KEY,
    EDGE_INDEX_KEY,
    NODE_FEATURES_KEY,
    POSITIONS_KEY,
)
from ....core.scatter import ScatterSum
from ....core.segment import segment_extrema
from ....irreps import Irreps
from ...mlp import _resolve_keys
from ..nequip.norm import AvgNumNeighborsNorm


def _num_nodes(data: dict, keys: dict[str, str]) -> int:
    r"""从显式节点字段的形状确定节点域，保留孤立节点及空边情形。
    """
    count = None
    for key in (keys["pos"], keys["atom_types"]):
        if key in data:
            value = data[key]
            if not isinstance(value, torch.Tensor) or value.ndim < 1:
                raise ValueError("Node metadata must be a tensor with a node axis")
            if count is not None and count != value.shape[0]:
                raise ValueError("Position and atom-type node counts differ")
            count = value.shape[0]
    if count is None:
        raise ValueError("Allegro requires pos or atom_types to declare the node count")
    return count


class EdgewiseReduce(nn.Module):
    r"""按中心归约边值并乘平均邻居数和双边贡献尺度。

    $$
     y_i=\frac{\bar N_i^{-1/2}}{\sqrt2}
           \operatorname{reduce}_{e:edge[0,e]=i}x_e.
    $$

    字典接口

    - 读取field及edge_index，pos或atom_types声明完整N，两者同时给定时行数一致。
    - 逐类型统计还读atom_types，可复用行域匹配的feature_norm_factor。
    - 写out_field、node_features_allegro_edgewise，内层可写feature_norm_factor。
    - 在同一工作字典中原位更新，字段参数和临时名经key_mapping解析。

    Args:
        field (str): 输入逐边字段。
        out_field (str | None): 输出逐节点字段，None为reduce+'_'+field。
        avg_num_neighbors (float | dict): 必需的正全局或完整逐类型平均邻居统计。
        type_names (typing.Sequence[str] | None): 类型编号顺序。
        reduce (str): sum、mean、min或max。
        irreps_in (dict | None): min/max须明确声明输入为偶标量或SO(3)标量。
        key_mapping (dict | None): 图字段映射。

    Shape:
        field(E,D)、edge_index(2,E)及N节点域生成out_field(N,D)。
        mean的未覆盖节点为零，min/max按相应正/负无穷初始化空覆盖。
    """

    reduce: str
    field: str
    out_field: str

    def __init__(
        self,
        field: str,
        out_field: Optional[str] = None,
        avg_num_neighbors: Union[float, Dict[str, float]] = None,
        type_names: Sequence[str] = None,
        reduce="sum",
        irreps_in=None,
        key_mapping: Optional[dict[str, str]] = None,
    ):
        super().__init__()
        assert reduce in ("sum", "mean", "min", "max")
        if reduce in ("min", "max"):
            if irreps_in is None or field not in irreps_in:
                raise ValueError("Scalar min/max requires explicit field irreps")
            if any(
                ir.l != 0 or ir.p not in (None, 1) for _, ir in Irreps(irreps_in[field])
            ):
                raise ValueError(
                    "Min/max aggregation is defined only for invariant scalar fields"
                )
        self.reduce = reduce
        self.field = field
        self.out_field = f"{reduce}_{field}" if out_field is None else out_field

        self._keys = _resolve_keys(
            key_mapping,
            {
                "field": field,
                "out_field": self.out_field,
                "edge_index": EDGE_INDEX_KEY,
                "pos": POSITIONS_KEY,
                "atom_types": ATOM_TYPE_KEY,
                # 中间聚合结果临时键（19 §1.5：语义化后缀，不覆盖数据中
                # 已有的 node_features；参考写 node_features 原位）
                "node_features": NODE_FEATURES_KEY + "_allegro_edgewise",
            },
        )

        # === scatter（原语复用，C17）===
        if self.reduce == "sum":
            self.scatter = ScatterSum()
        elif self.reduce == "mean":
            self.scatter = ScatterSum(normalize="avg_neighbors")
        else:
            # min/max：NN 层专属分支（19 §1.2），单算子 scatter_reduce
            self.scatter = None

        # === 归一化（经 key_mapping 重定向到临时键，仿 L3 做法）===
        self.norm_module = AvgNumNeighborsNorm(
            avg_num_neighbors=avg_num_neighbors,
            type_names=type_names,
            key_mapping={NODE_FEATURES_KEY: self._keys["node_features"]},
        )

    def forward(self, data: dict) -> dict:
        """聚合 `field` 并按中心节点归一化，写回 `out_field`（同一 dict）。"""
        # get destination nodes 🚂（参考注释；中心 = edge_index[0]）
        edge_dst = data[self._keys["edge_index"]][0]
        edge_data = data[self._keys["field"]]
        num_nodes: int = _num_nodes(data, self._keys)

        # === scatter ===
        if self.reduce in ("sum", "mean"):
            out = self.scatter(edge_data, edge_index=edge_dst, num_nodes=num_nodes)
        else:
            # min/max（torch_scatter 同语义：include_self=False，未覆盖
            # 节点为 ±inf）
            out = segment_extrema(
                edge_data,
                edge_dst,
                num_nodes,
                reduce="amin" if self.reduce == "min" else "amax",
            )

        # === scale（经临时键 + 归一化重定向，19 §1.5）===
        data[self._keys["node_features"]] = out
        data = self.norm_module(data)
        out = data[self._keys["node_features"]] / sqrt(2)
        # ^ factor of 2 to normalize dE/dr_i which includes both
        # contributions from dE/dr_ij and every other derivative against r_ji.
        # （参考注释直译：÷√2 归一化 dE/dr_i 的双边贡献）

        data[self._keys["out_field"]] = out
        return data
