r"""Allegro 归一化径向特征与有向中心/邻居类型嵌入的乘积。

来源为 allegro/nn/_edgeembed.py。edge_index[0]为接收中心，第一行邻居
在edge_index[1]读取，edge_type以同一端点次序存储。字段和表示宽度在构造时声明。
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn

from ....data.keys import ATOM_TYPE_KEY, EDGE_INDEX_KEY
from ....data.species import edge_type_pairs
from ....irreps import ChanneledIrreps, Irreps, IrrepsLayout
from ...mlp import ScalarMLPFunction, _resolve_keys


def _scalar_field_layout(irreps_in: Optional[dict], field: str) -> IrrepsLayout:
    r"""在构造参数前声明不变标量特征链的扁平布局。
    """
    if irreps_in is None or field not in irreps_in:
        raise ValueError(f"requires invariant field {field!r} in `irreps_in`")
    specification = irreps_in[field]
    if isinstance(specification, ChanneledIrreps):
        raise ValueError("Allegro invariant fields require flat scalar multiplicities")
    irreps = Irreps(specification)
    if not irreps or any(ir.l != 0 or ir.p not in (None, 1) for _, ir in irreps):
        raise ValueError(f"Field {field!r} requires nonempty even or SO(3) scalars")
    return IrrepsLayout(irreps)


def _validate_scalar_rows(layout, value, rows):
    layout.validate(value, name="invariant field")
    if value.ndim != 2 or value.shape[0] != rows or not value.is_floating_point():
        raise ValueError(
            "Invariant fields require floating (E,D) storage with one row per edge"
        )


def _edge_types(data: dict, keys: dict[str, str], num_types: int) -> torch.Tensor:
    r"""校验已提供的端点类型，或从节点类型中收集端点类型，保持输入字典不变。
    """
    return edge_type_pairs(
        data.get(keys["atom_types"]),
        data.get(keys["edge_index"]),
        num_types,
        provided=data.get(keys["edge_type"]),
    )


class ProductTypeEmbedding(nn.Module):
    r"""将有向两端类型嵌入与径向标量投影相乘。

    $$
    s_e=[E_{center}(\tau_0)\oplus E_{neighbor}(\tau_1)]\odot W_{basis}b_e.
    $$

    其中 $\tau_0, \tau_1$ 为边两端原子类型（中心/邻居），$b_e$
    为标量径向嵌入，$E_*$ 为 $\mathbb{R}^{\text{num\_types}
    \times d/2}$ 类型嵌入表，$\oplus$ 为拼接。

    字典接口

    - 必需读取 `radial_features_in_field`，默认 `edge_embedding`。
    - 条件读取 优先读取 `edge_type_field`，否则读取 `atom_types`、`edge_index` 生成两端类型。
    - 写入与输出 `edge_embed_out_field`，默认 `edge_embedding`。缺少时通过 setdefault 写 `edge_type_field`，默认 `edge_type`。
    - 返回与副作用 更新并返回传入字典。
    - 字段命名 先使用字段参数，再经 `key_mapping` 解析。构造 `irreps_in` 以 `radial_features_in_field` 为键声明输入表示。

    Args:
        type_names (Sequence[str]): 原子类型名列表（决定 `num_embeddings`）。
        initial_embedding_dim (int): 嵌入空间总维数（必须为偶数）。
        forward_weight_init (bool): 透传给 `basis_linear`
            （`ScalarMLPFunction` 无激活单层）。
        edge_type_field (str): 边类型键（默认 `"edge_type"`）。
        radial_features_in_field (str): 标量边嵌入输入键（默认
            `"edge_embedding"`）。
        edge_embed_out_field (str): 输出键（默认 `"edge_embedding"`，
            原位更新）。
        irreps_in (dict): 输入字段表示，以radial_features_in_field声明非空扁平偶标量
            或SO(3)标量宽度，独立C为1。
        key_mapping: 本模块实际字段名的显式映射。

    Shape:
        - 读: `edge_type` `(2, E)` int64（缺省时由 `atom_types` +
          `edge_index` 生成）、`radial_features_in_field` `(E, d_in)`
        - 写: `edge_embed_out_field` `(E, initial_embedding_dim)`

    Attributes:
        input_layout: 不变输入字段的公开IrrepsLayout，标量multiplicity扁平保存。
    """

    num_types: int

    def __init__(
        self,
        type_names: Sequence[str],
        initial_embedding_dim: int,
        forward_weight_init: bool = True,
        # bookkeeping
        edge_type_field: str = "edge_type",
        radial_features_in_field: str = "edge_embedding",
        edge_embed_out_field: str = "edge_embedding",
        irreps_in=None,
        key_mapping: Optional[dict[str, str]] = None,
    ):
        super().__init__()
        self._keys = _resolve_keys(
            key_mapping,
            {
                "edge_type": edge_type_field,
                "edge_embedding_in": radial_features_in_field,
                "edge_embedding_out": edge_embed_out_field,
                "atom_types": ATOM_TYPE_KEY,
                "edge_index": EDGE_INDEX_KEY,
            },
        )

        self.num_types = len(type_names)
        self.input_layout = _scalar_field_layout(irreps_in, radial_features_in_field)

        # == type embedding ==
        assert initial_embedding_dim % 2 == 0, (
            "`initial_embedding_dim` must be an even number"
        )

        self.center_embed = nn.Embedding(
            num_embeddings=self.num_types,
            embedding_dim=initial_embedding_dim // 2,
        )
        self.neighbor_embed = nn.Embedding(
            num_embeddings=self.num_types,
            embedding_dim=initial_embedding_dim // 2,
        )

        # == radial basis linear projection ==
        self.basis_linear = ScalarMLPFunction(
            input_dim=self.input_layout.dim,
            output_dim=initial_embedding_dim,
            forward_weight_init=forward_weight_init,
        )
        assert not self.basis_linear.is_nonlinear

    def forward(self, data: dict) -> dict:
        """嵌入类型并乘以径向投影，写回输出键（同一 dict）。"""
        edge_types = _edge_types(data, self._keys, self.num_types)
        features = data[self._keys["edge_embedding_in"]]
        _validate_scalar_rows(self.input_layout, features, edge_types.shape[1])
        type_embed = torch.cat(
            (self.center_embed(edge_types[0]), self.neighbor_embed(edge_types[1])),
            dim=-1,
        )
        # project radial basis out to type embedding dimension and multiply
        basis = self.basis_linear(features)
        output = type_embed * basis
        data.setdefault(self._keys["edge_type"], edge_types)
        data[self._keys["edge_embedding_out"]] = output
        return data
