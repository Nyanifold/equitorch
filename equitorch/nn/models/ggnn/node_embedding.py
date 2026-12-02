r"""GGNN 的模型类型 one-hot 与节点表示投影。

来源为 EquFlash/EquFlashV2 的 node_embedding.py。
SpeciesTable 固定模型行顺序，块线性将平凡表示投影到初始节点表示。
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from ....data.species import SpeciesTable, validate_type_indices
from ....irreps.o3 import Irreps
from .linear import Linear
from ...mlp import _resolve_keys


class OneHotNodeEmbedding(nn.Module):
    r"""将模型类型 one-hot 投影为初始节点特征。

    数学定义为

    $$
     h_i=L\operatorname{onehot}(z_i).
    $$

    字典接口

    - 读取零起始整数 atom_types (N,)。
    - 写规范扁平 x (N,D_out)，只有匹配偶标量块可以非零。
    - 更新并返回传入字典，键经过本模块 key_mapping 解析。

    Args:
        num_species: 模型显式物种数。
        irreps_out: 含实际副本数的输出表示。
        use_bias: 是否启用平凡表示偏置。
        type_map (dict[int,int]): 正原子序数到零起始模型行的双射。
        key_mapping: atom_types 和 x 的字段重映射。

    Note:
        one-hot 使用实际矩阵参数 dtype/device。无匹配矩阵时使用随 Module.to
        迁移的非持久 feature_anchor。
    """

    def __init__(
        self,
        num_species: int,
        irreps_out: Irreps,
        use_bias: bool,
        type_map,
        key_mapping: Optional[dict[str, str]] = None,
    ):
        super().__init__()
        self.num_species = num_species
        self.species = SpeciesTable.from_type_map(type_map)
        if len(self.species.atomic_numbers) != num_species:
            raise ValueError('num_species must match the declared type map')
        irreps_out = Irreps(irreps_out)
        scalar_parity = 1 if irreps_out.has_parity else None
        self.input_linear = Linear(
            Irreps([(num_species, (0, scalar_parity))]), irreps_out, biases=use_bias
        )
        self.register_buffer(
            "feature_anchor",
            torch.empty(0) if self.input_linear.linear is None else None,
            persistent=False,
        )

        self._keys = _resolve_keys(
            key_mapping,
            {
                "atom_types": "atom_types",
                "x": "x",
            },
        )

    def forward(self, batch):
        mapper = batch[self._keys["atom_types"]]
        if mapper.ndim != 1:
            raise ValueError("Canonical atom_types require (N,) storage")
        mapper = validate_type_indices(mapper, self.num_species)
        anchor = (
            self.feature_anchor
            if self.input_linear.linear is None
            else self.input_linear.linear.weights
        )
        x = torch.nn.functional.one_hot(mapper,self.num_species).to(anchor)
        x = self.input_linear(x)

        batch[self._keys["x"]] = x
        return batch


__all__ = ["OneHotNodeEmbedding"]
