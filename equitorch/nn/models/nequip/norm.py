r"""NequIP 的固定平均邻居数节点缩放。

对应 [norm.py](https://github.com/mir-group/nequip/blob/0cb886607c20c22c17a4ab7703d8eba7a13b4ad2/nequip/nn/norm.py)，因子可为全局或逐类型统计。
"""

from __future__ import annotations

from math import sqrt
from typing import Optional, Sequence, Union

import torch
import torch.nn as nn

from ....data.keys import ATOM_TYPE_KEY, FEATURE_NORM_FACTOR_KEY, NODE_FEATURES_KEY
from ...mlp import _resolve_keys


class AvgNumNeighborsNorm(nn.Module):
    r"""用固定平均邻居数缩放节点特征并缓存逐节点系数。

    数学定义为

    $$
     y_i=n_{z_i}x_i,\qquad n_z=\overline N_z^{-1/2}.
    $$

    norm_const 是非持久缓冲区，全局统计形状 (1,1)，逐类型统计形状 (T,1)。
    已有 feature_norm_factor 的首轴行数匹配时直接复用，其值、dtype 和设备
    由调用方保持适用。NequIP 在节点发送到消息张量积之前执行该缩放。

    字典接口

    - 读取 node_features，形状 (N,D)。
    - 缓存行数匹配时读取 feature_norm_factor，否则逐类型分支读取 atom_types。
    - 写回 node_features，生成新系数时还写 feature_norm_factor (N,1)。
    - 更新并返回传入字典，各默认键由本模块 key_mapping 解析。

    Args:
        type_names: 类型编号顺序，逐类型统计需与字典键完全匹配。
        avg_num_neighbors: 必须给出的正标量或完整逐类型统计字典。
        key_mapping: 本模块默认字段名的重映射。
    """

    def __init__(
        self,
        type_names: Optional[Sequence[str]] = None,
        avg_num_neighbors: Union[float, dict[str, float], None] = None,
        key_mapping: Optional[dict[str, str]] = None,
    ):
        super().__init__()
        assert avg_num_neighbors is not None, "avg_num_neighbors must be specified"
        type_names = [] if type_names is None else type_names

        self._keys = _resolve_keys(
            key_mapping,
            {
                "node_features": NODE_FEATURES_KEY,
                "atom_types": ATOM_TYPE_KEY,
                "norm_factor": FEATURE_NORM_FACTOR_KEY,
            },
        )

        # Put avg_num_neighbors in a list (global or per type)
        if isinstance(avg_num_neighbors, (float, int)):
            avg_num_neighbors = [avg_num_neighbors]
        elif isinstance(avg_num_neighbors, dict):
            assert set(type_names) == set(avg_num_neighbors.keys())
            avg_num_neighbors = [avg_num_neighbors[k] for k in type_names]
        else:
            raise RuntimeError(
                "Unrecognized format for `avg_num_neighbors`, only floats "
                "or dicts allowed."
            )
        assert isinstance(avg_num_neighbors, list)

        # Tensorize avg_num_neighbors and register as buffer
        norm_const = torch.tensor([(1.0 / sqrt(N)) for N in avg_num_neighbors])
        norm_const = norm_const.reshape(-1, 1)
        # persistent=False：与参考一致（不进 state_dict）
        self.register_buffer("norm_const", norm_const, persistent=False)

        # global 或单类型 → forward 无需查表
        self.norm_shortcut = self.norm_const.numel() == 1

    def forward(self, data: dict) -> dict:
        r"""读取或生成缩放因子并更新节点字段。

        Args:
            data: 含节点特征及所需类型或系数缓存的工作字典。

        Returns:
            更新后的同一字典对象。
        """
        features = data[self._keys["node_features"]]
        norm_size = features.size(0)

        if (
            self._keys["norm_factor"] in data
            and data[self._keys["norm_factor"]].size(0) == norm_size
        ):
            norm_factor = data[self._keys["norm_factor"]]
        else:
            if self.norm_shortcut:
                norm_factor = self.norm_const.expand(norm_size, -1)
            else:
                norm_factor = torch.nn.functional.embedding(
                    data[self._keys["atom_types"]][:norm_size],
                    self.norm_const,
                )
            data[self._keys["norm_factor"]] = norm_factor  # (N, 1)

        data[self._keys["node_features"]] = norm_factor * features
        return data
