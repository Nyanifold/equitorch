r"""EquFlash 的线性、偶标量门与残差前馈组合。
"""

from __future__ import annotations

from typing import Callable, Dict

import torch.nn as nn

from ....irreps.o3 import Irreps
from .linear import Linear
from .equivariant_gate import EquivariantGate


class FeedForward(nn.Module):
    r"""用门控隐藏表示更新同表示节点特征。

    数学定义为

    $$
     y=x+L_2\operatorname{Gate}(L_1x).
    $$

    Args:
        irreps_in: 输入及输出的实际表示。
        act_scalar_dict (dict[str,Callable]): e/o 标量激活映射。
        act_gate_dict (dict[str,Callable]): e/o 门激活映射，实际门使用 e 分支。

    Shape:
        规范扁平 (...,D) 输入与同形状输出。
    """

    def __init__(
        self,
        irreps_in: Irreps,
        act_scalar_dict: Dict[int, Callable],
        act_gate_dict: Dict[int, Callable],
    ):
        super().__init__()
        irreps_in = Irreps(irreps_in)
        gate = EquivariantGate(irreps_in, act_scalar_dict, act_gate_dict)
        self.irreps_gate = gate.get_gate_irreps_in()
        self.linear_1 = Linear(irreps_in, self.irreps_gate, biases=False)
        self.act = gate
        self.linear_2 = Linear(irreps_in, irreps_in, biases=False)

    def forward(self, x):
        x_res = x
        x = self.linear_1(x)
        x = self.act(x)
        x = self.linear_2(x)
        return x + x_res


__all__ = ["FeedForward"]
