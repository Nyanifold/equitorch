r"""Allegro 的球谐基与不变径向权重张量嵌入。

来源为 allegro/nn/tensorembed.py。共享球谐采用显式输入宇称与(2,0,1)
笛卡尔次序，输出基础系数(E,D)，不变标量产生(E,D,C)的通道加权张量。
"""

from __future__ import annotations

from typing import Optional, Union

import torch
import torch.nn as nn

from ....data.keys import (
    BATCH_KEY,
    CELL_KEY,
    EDGE_INDEX_KEY,
    EDGE_LENGTH_KEY,
    EDGE_VECTORS_KEY,
    POSITIONS_KEY,
    UNIT_SHIFTS_KEY,
)
from ....irreps.o3 import Irreps
from ...spherical_harmonics import SphericalHarmonicEmbedding, _edge_harmonic_irreps
from ...mlp import ScalarMLPFunction, _resolve_keys
from ..nequip.embedding import with_edge_vectors_
from .channels import MakeWeightedChannels
from .edgeembed import _scalar_field_layout, _validate_scalar_rows


class TwoBodySphericalHarmonicTensorEmbed(nn.Module):
    r"""用不变边权重调制明确基约定的球谐张量。

    $$
    \begin{aligned}
    Y_e&=Y(\widehat v_e),\\
    X_e&=\operatorname{MakeWeightedChannels}(Y_e,Wb_e).
    \end{aligned}
    $$

    其中 $W$ 为 `env_embed_linear`（无激活单层），$b_e$
    为标量边嵌入（`scalar_embedding_in_field`）。输入向量按
    cartesian_order=(2,0,1)与声明的实球谐基连接。

    字典接口

    - 必需读取 `scalar_embedding_in_field`，默认 `edge_embedding`。
    - 条件读取 优先消费 `edge_vectors` 缓存。缺少向量时读取 `pos`、`edge_index`，提供 `cell` 时还读取 `unit_shifts` 和可选 `batch`。本模块关闭几何长度求值。
    - 写入与输出 `tensor_basis_out_field`，默认 `edge_attrs`，以及 `tensor_embedding_out_field`，默认 `edge_features`。需要几何准备时补写 `edge_vectors`。
    - 返回与副作用 更新并返回传入字典。
    - 字段命名 字段参数和几何默认名经 `key_mapping` 解析，构造 `irreps_in` 以标量输入字段名声明表示。

    Args:
        irreps_edge_sh (int, str, or Irreps): int 视为 lmax（等价
            `Irreps.spherical_harmonics(lmax)`，parity = (-1)^l，mul=1）；
            否则按 equitorch Irreps 解析；支持稀疏 degree 和规范 base 副本。
        num_tensor_features (int): 张量特征通道数。
        forward_weight_init (bool): 透传 `env_embed_linear`。
        scalar_embedding_in_field (str): 标量嵌入输入键（默认
            `"edge_embedding"`）。
        tensor_basis_out_field (str): 张量基输出键（默认 `"edge_attrs"`）。
        tensor_embedding_out_field (str): 张量特征输出键（默认
            `"edge_features"`）。
        irreps_in (dict): 以scalar_embedding_in_field声明非空扁平偶标量或
            SO(3)标量输入宽度，独立C为1。
        edge_sh_normalization (str): `'component'` / `'norm'` /
            `'integral'`（默认 `'component'`）。
        edge_sh_normalize (bool): 是否单位化 SH 输入（默认 True）。
        weight_individual_irreps (bool): 透传 `MakeWeightedChannels`。
        key_mapping: 本模块实际字段名的显式映射。

    Shape:
        - 读: `scalar_embedding_in_field` `(E, d_scalar)`、
          `edge_vectors` `(E, 3)`（缺省时由 `pos`/`edge_index`
          生成，见 `with_edge_vectors_`）
        - 写: `tensor_basis_out_field` `(E, D_sh)`、
          `tensor_embedding_out_field` `(E, D_sh, C)`（equitorch ir_mul；
          参考为 `(E, C, D_sh)`，对拍时转置）

    Attributes:
        input_layout: C=1的扁平标量输入布局，输出独立通道由num_tensor_features声明。
    """

    num_tensor_features: int

    def __init__(
        self,
        irreps_edge_sh: Union[int, str, Irreps],
        num_tensor_features: int,
        forward_weight_init: bool = True,
        # bookkeeping args
        scalar_embedding_in_field: str = "edge_embedding",
        tensor_basis_out_field: str = "edge_attrs",
        tensor_embedding_out_field: str = "edge_features",
        irreps_in=None,
        # optional hyperparameters
        edge_sh_normalization: str = "component",
        edge_sh_normalize: bool = True,
        weight_individual_irreps: bool = True,
        key_mapping: Optional[dict[str, str]] = None,
    ):
        super().__init__()
        self._keys = _resolve_keys(
            key_mapping,
            {
                "scalar_embedding": scalar_embedding_in_field,
                "tensor_basis": tensor_basis_out_field,
                "tensor_embedding": tensor_embedding_out_field,
                "edge_vectors": EDGE_VECTORS_KEY,
                "edge_length": EDGE_LENGTH_KEY,
                "edge_index": EDGE_INDEX_KEY,
                "pos": POSITIONS_KEY,
                "cell": CELL_KEY,
                "unit_shifts": UNIT_SHIFTS_KEY,
                "batch": BATCH_KEY,
            },
        )
        self.input_layout = _scalar_field_layout(irreps_in, scalar_embedding_in_field)

        self.irreps_edge_sh, parity = _edge_harmonic_irreps(irreps_edge_sh)
        self.sh = SphericalHarmonicEmbedding(
            self.irreps_edge_sh, input_parity=parity, cartesian_order=(2, 0, 1),
            normalization=edge_sh_normalization, normalize_input=edge_sh_normalize,
        )

        # use learned weights from two-body scalar track to weight
        # initial spherical harmonics embedding
        self._edge_weighter = MakeWeightedChannels(
            irreps_in=self.irreps_edge_sh,
            multiplicity_out=num_tensor_features,
            weight_individual_irreps=weight_individual_irreps,
        )
        self.num_tensor_features = num_tensor_features

        # hardcode a linear projection
        self.env_embed_linear = ScalarMLPFunction(
            input_dim=self.input_layout.dim,
            output_dim=self._edge_weighter.weight_numel,
            forward_weight_init=forward_weight_init,
        )
        assert not self.env_embed_linear.is_nonlinear

        self._output_dtype = torch.get_default_dtype()

    def forward(self, data: dict) -> dict:
        """投影 SH 基并加权，写回 `tensor_basis` / `tensor_embedding`。"""
        data = with_edge_vectors_(data, self._keys, with_lengths=False)
        edge_vec = data[self._keys["edge_vectors"]]
        if (
            edge_vec.ndim != 2
            or edge_vec.shape[-1] != 3
            or not edge_vec.is_floating_point()
        ):
            raise ValueError("Edge vectors require floating (E,3) storage")
        # compute weights from scalar embedding
        edge_invariants = data[self._keys["scalar_embedding"]]
        _validate_scalar_rows(self.input_layout, edge_invariants, edge_vec.shape[0])
        weights = self.env_embed_linear(edge_invariants)
        # store unweighted spherical harmonics embedding as two-body tensor basis
        edge_sh = self.sh(edge_vec).to(self._output_dtype)
        data[self._keys["tensor_basis"]] = edge_sh
        # store two-body tensor features (weighted spherical harmonics embedding)
        data[self._keys["tensor_embedding"]] = self._edge_weighter(edge_sh, weights)
        return data
