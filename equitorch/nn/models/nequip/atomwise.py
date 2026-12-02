r"""NequIP 的标量字段读出与节点到图的归约。

ScalarMLP 使用共享标量网络，AtomwiseReduce 使用显式图数的 ScatterSum。
类型能量仿射由 equitorch.nn.readouts.scaling.AtomwiseAffine 提供。
"""

from __future__ import annotations

from typing import Optional

import torch.nn as nn

from ....data.keys import (
    BATCH_KEY,
    PTR_KEY,
    NODE_FEATURES_KEY,
)
from ....core.scatter import ScatterSum
from ...mlp import ScalarMLPFunction, _resolve_keys


class ScalarMLP(nn.Module):
    r"""对标量字段应用 ScalarMLPFunction。

    各层使用行向量坐标与权重缩放，末层激活为恒等

    $$
     h_0=x,\qquad h_{k+1}=\phi_k\!\left[h_k(s_kW_k)+b_k\right],\qquad y=h_K.
    $$

    输入/输出均为偶标量或 SO(3) 标量，宽度由构造参数显式声明。
    权重方差、参数化及激活尺度遵循 ScalarMLPFunction。

    字典接口

    - 读取 field 指定的 (N,input_dim) 字段，默认 node_features。
    - 写 out_field 指定的 (N,output_dim) 字段，缺省时覆盖输入字段。
    - 更新并返回传入字典，字段名经过本模块 key_mapping 解析。

    Args:
        input_dim: 输入标量宽度。
        output_dim: 输出标量宽度。
        hidden_layers_depth: 隐藏层数，零表示单线性层。
        hidden_layers_width: 隐藏宽度，None 使用共享网络的默认值。
        nonlinearity: 隐藏激活名或 None。
        bias: 是否使用线性偏置。
        forward_weight_init: 采用前向或反向方差预算。
        init_mode: uniform 或 normal 初始化。
        parametrization: 共享标量网络支持的权重参数化。
        field: 输入字段名。
        out_field: 输出字段名，None 使用 field。
        key_mapping: 本模块字段名的重映射。
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_layers_depth: int = 0,
        hidden_layers_width: Optional[int] = None,
        nonlinearity: Optional[str] = "silu",
        bias: bool = False,
        forward_weight_init: bool = True,
        init_mode: str = "uniform",
        parametrization: Optional[str] = None,
        field: str = NODE_FEATURES_KEY,
        out_field: Optional[str] = None,
        key_mapping: Optional[dict[str, str]] = None,
    ):
        super().__init__()
        self._keys = _resolve_keys(
            key_mapping,
            {"in_field": field, "out_field": out_field or field},
        )
        self.mlp_module = ScalarMLPFunction(
            input_dim=input_dim,
            output_dim=output_dim,
            hidden_layers_depth=hidden_layers_depth,
            hidden_layers_width=hidden_layers_width,
            nonlinearity=nonlinearity,
            bias=bias,
            forward_weight_init=forward_weight_init,
            init_mode=init_mode,
            parametrization=parametrization,
        )

    def forward(self, data: dict) -> dict:
        r"""读取标量字段并写入网络输出。

        Args:
            data: 含声明输入字段的工作字典。

        Returns:
            写入输出后的同一字典对象。
        """
        data[self._keys["out_field"]] = self.mlp_module(data[self._keys["in_field"]])
        return data


class AtomwiseReduce(nn.Module):
    r"""将节点字段按图执行求和或均值。

    数学定义为

    $$
     y_b=\sum_{i:b(i)=b}x_i\quad\text{或}\quad
     y_b=\frac{1}{N_b}\sum_{i:b(i)=b}x_i.
    $$

    normalized_sum 使用固定 $c=\overline N_{atoms}^{-1/2}$ 乘以求和结果。
    有 batch 时由 ptr 长度确定 B，无 batch 时按单图归约并保留首轴。

    字典接口

    - 读取 field 指定的 (N,...) 节点字段。
    - 有 batch 时读取 batch (N,) 和 ptr (B+1,)。
    - 写 out_field 指定的 (B,...) 图字段，无 batch 时 B=1。
    - 更新并返回传入字典，各键经过 key_mapping 解析。

    Args:
        field: 输入节点字段。
        out_field: 输出名，None 使用 reduce_field。
            normalized_sum 内部使用 sum，因此默认名为 sum_field。
        reduce: sum、mean 或 normalized_sum。
        avg_num_atoms (float | None): normalized_sum 所需的固定正平均原子数。
        key_mapping: 本模块字段名的重映射。
    """

    def __init__(
        self,
        field: str,
        out_field: Optional[str] = None,
        reduce: str = "sum",
        avg_num_atoms=None,
        key_mapping: Optional[dict[str, str]] = None,
    ):
        super().__init__()
        assert reduce in ("sum", "mean", "normalized_sum")
        self.constant = 1.0
        if reduce == "normalized_sum":
            if avg_num_atoms is None or avg_num_atoms <= 0:
                raise ValueError("normalized_sum requires positive avg_num_atoms")
            self.constant = float(avg_num_atoms) ** -0.5
            reduce = "sum"
        self.reduce = reduce
        self.scatter = (
            ScatterSum(normalize="avg_neighbors") if reduce == "mean" else ScatterSum()
        )
        self._keys = _resolve_keys(
            key_mapping,
            {
                "field": field,
                "out_field": f"{reduce}_{field}" if out_field is None else out_field,
                "batch": BATCH_KEY,
                "ptr": PTR_KEY,
            },
        )

    def forward(self, data: dict) -> dict:
        r"""按显式图数或单图规则归约节点字段。

        Args:
            data: 含节点字段及可选 batch、ptr 的工作字典。

        Returns:
            写入图字段后的同一字典对象。
        """
        field = data[self._keys["field"]]
        if self._keys["batch"] in data:
            batch = data[self._keys["batch"]]
            if self._keys["ptr"] not in data:
                raise ValueError(
                    "Batched atomwise reduction requires explicit ptr metadata"
                )
            num_frames = data[self._keys["ptr"]].shape[0] - 1
            out = self.scatter(field, batch, num_nodes=num_frames)
        else:
            if self.reduce == "sum":
                out = field.sum(dim=0, keepdim=True)
            else:
                out = field.mean(dim=0, keepdim=True)
        if self.constant != 1.0:
            out = out * self.constant
        data[self._keys["out_field"]] = out
        return data
