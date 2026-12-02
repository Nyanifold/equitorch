r"""共享图字典的字段选择入口与顺序容器。

对应 [graph_model.py](https://github.com/mir-group/nequip/blob/0cb886607c20c22c17a4ab7703d8eba7a13b4ad2/nequip/nn/graph_model.py) 和 [_graph_mixin.py](https://github.com/mir-group/nequip/blob/0cb886607c20c22c17a4ab7703d8eba7a13b4ad2/nequip/nn/_graph_mixin.py)。
模块注册名确定参数所有权，各层实际返回值决定后续工作字典。
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Optional

import torch.nn as nn


class SequentialGraphNetwork(nn.Module):
    r"""按给定顺序执行图字典模块。

    数学定义为

    $$
     \mathcal D_K=f_K\circ\cdots\circ f_1(\mathcal D_0).
    $$

    modules 的键用作子模块注册名。每层返回值作为下一层输入，字段形状、
    表示及对象副作用分别由各子模块声明。默认 NequIP 图模块原位写入工作字典。

    Args:
        modules: 按执行顺序排列的模块名字典。
    """

    def __init__(self, modules: dict[str, nn.Module]):
        super().__init__()
        self.modules_dict = OrderedDict(modules)
        for name, module in self.modules_dict.items():
            self.add_module(name, module)

    def forward(self, data: dict) -> dict:
        r"""依次传递每层实际返回的工作字典。

        Args:
            data: 首个子模块消费的输入字典。

        Returns:
            最后一个子模块的实际返回值，空序列返回输入对象。
        """
        for _i, module in enumerate(self.modules_dict.values()):
            data = module(data)
        return data


class GraphModel(nn.Module):
    r"""根据字段白名单构造工作字典并调用内部图模型。

    数学定义为

    $$
     \mathcal D_{work}=\{(k,\mathcal D[k]):k\in\mathcal K,\ k\in\mathcal D\},
     \qquad y=\operatorname{model}(\mathcal D_{work}).
    $$

    白名单字典仅使用键。None 优先取内部 model.irreps_in 的字典键，
    最终空集合使用默认图键。默认包含 conditions、pos、atom_types、edge_index、
    cell、pbc、batch、ptr、edge_vectors、unit_shifts、edge_lengths、edge_attrs、
    edge_embedding、node_attrs、node_features、norm_length。

    过滤时新建字典并保留各值的引用，缺失字段由消费模块处理。输出及新增字段
    采用内部模型实际返回值，字段张量的修改遵循子模块契约。

    Args:
        model: 注册于 self.model 的字典到字典模块。
        model_input_fields: 键序列或字典，None 使用上述推导规则。

    Note:
        本入口执行键选择。张量 dtype、表示、缓存有效性及导数连接由具体模块约定。
    """

    def __init__(
        self,
        model: nn.Module,
        model_input_fields: Optional[dict] = None,
    ):
        super().__init__()
        if model_input_fields is None:
            irreps_in = getattr(model, "irreps_in", None)
            if isinstance(irreps_in, dict):
                model_input_fields = irreps_in
            else:
                model_input_fields = {}
        # 参考默认输入键集（00 §3.2 键）
        from ..data.keys import (
            ATOM_TYPE_KEY,
            BATCH_KEY,
            CELL_KEY,
            EDGE_ATTRS_KEY,
            EDGE_EMBEDDING_KEY,
            EDGE_INDEX_KEY,
            EDGE_LENGTH_KEY,
            EDGE_VECTORS_KEY,
            NODE_ATTRS_KEY,
            NODE_FEATURES_KEY,
            NORM_LENGTH_KEY,
            PBC_KEY,
            PTR_KEY,
            POSITIONS_KEY,
            UNIT_SHIFTS_KEY,
        )

        default_fields = {
            "conditions",
            POSITIONS_KEY,
            ATOM_TYPE_KEY,
            EDGE_INDEX_KEY,
            CELL_KEY,
            PBC_KEY,
            BATCH_KEY,
            PTR_KEY,
            EDGE_VECTORS_KEY,
            UNIT_SHIFTS_KEY,
            EDGE_LENGTH_KEY,
            EDGE_ATTRS_KEY,
            EDGE_EMBEDDING_KEY,
            NODE_ATTRS_KEY,
            NODE_FEATURES_KEY,
            NORM_LENGTH_KEY,
        }
        self.model_input_fields = list(
            dict.fromkeys(
                list(model_input_fields.keys())
                if isinstance(model_input_fields, dict)
                else model_input_fields
            )
        ) or sorted(default_fields)
        self.model = model
        self.model_dtype = None

    def forward(self, data: dict) -> dict:
        r"""选择输入中存在的白名单字段并执行内部模型。

        Args:
            data: 输入图字典。

        Returns:
            内部模型对新建工作字典的返回值，各输入值保持引用共享。
        """
        new_data: dict = {}
        for k in self.model_input_fields:
            if k in data:
                new_data[k] = data[k]
        return self.model(new_data)
