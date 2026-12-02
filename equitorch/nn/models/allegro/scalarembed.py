r"""Allegro 的Bessel/余弦窗两体标量嵌入。

来源为 allegro/nn/scalarembed.py。Bessel链消费归一化距离，类型乘积
使用有向中心/邻居顺序；样条按中心类型*T+邻居类型选择独立参数。
"""

from __future__ import annotations

from math import sqrt
from typing import Optional, Sequence

import torch
import torch.nn as nn

from ....data.keys import (
    ATOM_TYPE_KEY,
    EDGE_EMBEDDING_KEY,
    EDGE_INDEX_KEY,
    EDGE_TYPE_KEY,
    NORM_LENGTH_KEY,
)
from ....irreps.o3 import Irreps
from ....core.radials import PolynomialCutoff
from ...mlp import _resolve_keys
from ..nequip.embedding import BesselEdgeLengthEncoding
from ...graph_model import SequentialGraphNetwork
from .edgeembed import ProductTypeEmbedding, _edge_types
from .spline import PerClassSpline


def TwoBodyBesselScalarEmbed(
    type_names: Sequence[str],
    # bessel encoding
    num_bessels: int = 8,
    bessel_trainable: bool = False,
    polynomial_cutoff_p: int = 6,
    # model builder params
    module_output_dim: int = 64,
    forward_weight_init: bool = True,
    # bookkeeping
    scalar_embed_field: str = EDGE_EMBEDDING_KEY,
    # equitorch 扩展（参考无此参数，见模块 docstring）
    r_max: float = 5.0,
) -> SequentialGraphNetwork:
    r"""串联sinc径向编码与中心/邻居类型乘积。

    $$
     s_e=[E_c(Z_c)\oplus E_n(Z_n)]\odot WR(x_e),\qquad
     R_n(x)=b_n\frac{\sin(\pi b_nx)}{\pi b_nx}c(x).
    $$

    字典接口

    - 读取norm_length(E,1)，优先用edge_type(2,E)，否则读取atom_types/edge_index。
    - 写edge_cutoff(E,1)、scalar_embed_field(E,module_output_dim)，并按需补edge_type。
    - 顺序模块在同一工作字典中更新字段。

    Args:
        type_names (typing.Sequence[str]): 模型全局类型顺序。
        num_bessels (int): 径向基数。
        bessel_trainable (bool): 频率是否为可训练参数。
        polynomial_cutoff_p (int): 多项式包络阶参数。
        module_output_dim (int): 类型乘积输出宽度，要求为偶数。
        forward_weight_init (bool): 标量线性前向方差初始化。
        scalar_embed_field (str): 径向中间与最终两体标量字段。
        r_max (float): 物理截断半径，包络调用cutoff(x*r_max)。

    Returns:
        SequentialGraphNetwork: bessel_encode和type_embed的已注册顺序组合。
    """
    # 参考: BesselEdgeLengthEncoding(cutoff=PolynomialCutoff(p), ...)。
    # equitorch: PolynomialCutoff 需要 r_max 归一化；equitorch Bessel 层 forward 内
    # ``cutoff(x * cutoff.r_max)`` 还原原始距离后再归一化 → 与参考一致。
    bessel_encode = BesselEdgeLengthEncoding(
        cutoff=PolynomialCutoff(r_max=r_max, p=polynomial_cutoff_p),
        num_bessels=num_bessels,
        trainable=bessel_trainable,
        key_mapping={EDGE_EMBEDDING_KEY: scalar_embed_field},
    )
    # 参考: irreps_in=bessel_encode.irreps_out（edge_embedding = num_bessels x 0e）
    type_embed = ProductTypeEmbedding(
        type_names=type_names,
        initial_embedding_dim=module_output_dim,
        forward_weight_init=forward_weight_init,
        radial_features_in_field=scalar_embed_field,
        edge_embed_out_field=scalar_embed_field,
        irreps_in={scalar_embed_field: Irreps(f"{num_bessels}x0e")},
        key_mapping=None,
    )

    return SequentialGraphNetwork(
        {
            "bessel_encode": bessel_encode,
            "type_embed": type_embed,
        }
    )


class TwoBodySplineScalarEmbed(nn.Module):
    r"""按有向类型对查余弦窗权重并生成径向标量。

    按边类型对（中心 × 邻居，行主序类索引 $c = \tau_0 \cdot
    \text{num\_types} + \tau_1$）查逐类样条表，输入为归一化距离：

    $$
    \text{edge\_embedding} = \text{PerClassSpline}(x=\text{norm\_length},
    c=\tau_0 \cdot \text{num\_types} + \tau_1)
    $$

    字典接口

    - 必需读取 `norm_length_field`，默认 `norm_length`。
    - 条件读取 优先读取 `edge_type_field`，否则消费 `atom_types`、`edge_index`。
    - 写入与输出 `scalar_embed_field`，默认 `edge_embedding`，并在缺少时写 `edge_type_field`，默认 `edge_type`。
    - 返回与副作用 更新并返回传入字典。
    - 字段命名 先使用字段参数，再经 `key_mapping` 解析。

    Args:
        type_names (Sequence[str]): 原子类型名列表。
        num_splines (int): 样条基函数数（默认 16）。
        spline_span (int): 重叠样条数（默认 12）。
        module_output_dim (int): 输出通道数（默认 64）。
        forward_weight_init (bool): True 时 `class_embed` 权重
            `U(-√(3/spline_span), √(3/spline_span))`；False 时
            `U(-√(3/num_channels), √(3/num_channels))`（参考语义）。
        scalar_embed_field (str): 输出键（默认 `"edge_embedding"`）。
        edge_type_field (str): 边类型键（默认 `"edge_type"`）。
        norm_length_field (str): 归一化距离键（默认 `"norm_length"`）。
        key_mapping: 本模块实际字段名的显式映射。

    Shape:
        - 读: `norm_length` `(E, 1)`、`edge_type` `(2, E)` int64
          （缺省时由 `atom_types` + `edge_index` 生成）
        - 写: `scalar_embed_field` `(E, module_output_dim)`

    Attributes:
        output_dtype: 构造时捕获的输出精度策略，参数dtype/device迁移后仍按该策略输出。
    """

    def __init__(
        self,
        type_names: Sequence[str],
        # spline params
        num_splines: int = 16,
        spline_span: int = 12,
        # model builder params
        module_output_dim: int = 64,
        forward_weight_init: bool = True,
        # bookkeeping
        scalar_embed_field: str = EDGE_EMBEDDING_KEY,
        edge_type_field: str = EDGE_TYPE_KEY,
        norm_length_field: str = NORM_LENGTH_KEY,
        key_mapping: Optional[dict[str, str]] = None,
    ):
        super().__init__()
        self._keys = _resolve_keys(
            key_mapping,
            {
                "edge_type": edge_type_field,
                "norm_length": norm_length_field,
                "scalar_embed": scalar_embed_field,
                "atom_types": ATOM_TYPE_KEY,
                "edge_index": EDGE_INDEX_KEY,
            },
        )

        # === bookkeeping ===
        self.num_types = len(type_names)

        # === instantiate spline module ===
        # 参考: dtype=_GLOBAL_DTYPE（恒 fp64）；equitorch 默认 dtype=None →
        # torch.get_default_dtype()（spline.py 中解析）
        self.spline = PerClassSpline(
            num_classes=self.num_types * self.num_types,
            num_channels=module_output_dim,
            num_splines=num_splines,
            spline_span=spline_span,
        )

        # === embedding weight init ===
        # 参考语义：样条有限支撑，只计重叠部分（≈ spline_span）
        if forward_weight_init:
            bound = sqrt(3 / spline_span)
        else:
            bound = sqrt(3 / self.spline.num_channels)
        nn.init.uniform_(self.spline.class_embed.weight, a=-bound, b=bound)
        del bound

        self.output_dtype = torch.get_default_dtype()

    def forward(self, data: dict) -> dict:
        """按边类型查样条表，写回 `scalar_embed_field`（同一 dict）。"""
        pairs = _edge_types(data, self._keys, self.num_types)
        # convert into row-major NxN matrix index
        edge_types = pairs[0] * self.num_types + pairs[1]

        x = data[self._keys["norm_length"]]
        output = self.spline(x, edge_types).to(
            self.output_dtype
        )
        data.setdefault(self._keys["edge_type"], pairs)
        data[self._keys["scalar_embed"]] = output
        return data
