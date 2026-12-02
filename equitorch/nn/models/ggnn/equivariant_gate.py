r"""EquFlash 的标量激活与偶标量门组合。

来源为 [equivariant_gate.py](https://github.com/SamsungDS/GGNN/blob/f57619d9f5d91bb703af573436ac71d66166d356/GGNN/model/EquFlash/nn/equivariant_gate.py)。
NormalizedActivation 保存二阶矩归一化尺度，Gate 缩放高阶表示副本。
"""

from __future__ import annotations

from typing import Callable, Dict

import torch
import torch.nn as nn

from ....irreps.o3 import Irrep, Irreps
from ....irreps import IrrepsLayout
from ....core.activations import Gate
from ....core.normalized_activation import NormalizedActivation


class EquivariantGate(nn.Module):
    r"""激活标量及门槽并逐副本缩放高阶特征。

    数学定义为

    $$
     y=\widetilde\phi_s(s)\oplus[\widetilde\phi_g(g)\odot v].
    $$

    归一化激活使用固定采样二阶矩尺度。O(3) 门为偶标量，SO(3) 门为标量，
    每个高阶副本一个门。高阶输出要求目标表示中存在平凡标量。

    Args:
        irreps_x: 非线性输出表示，输入表示另含消耗的门槽。
        act_scalar_dict (dict[str,Callable]): e/o 标量激活映射。
        act_gate_dict (dict[str,Callable]): e/o 门激活映射，实际门使用 e 分支。

    Shape:
        输入 (...,self.irreps_in.dim)，输出 (...,self.irreps_out.dim)。
        门槽接在规范平凡标量块的普通标量之后。
    """

    def __init__(
        self,
        irreps_x: Irreps,
        act_scalar_dict: Dict[int, Callable],
        act_gate_dict: Dict[int, Callable],
    ):
        super().__init__()
        irreps_x = Irreps(irreps_x)
        parity_mapper = {"e": 1, "o": -1}
        act_scalar_dict = {parity_mapper[k]: v for k, v in act_scalar_dict.items()}
        act_gate_dict = {parity_mapper[k]: v for k, v in act_gate_dict.items()}

        irreps_gated_elem = []
        irreps_scalars_elem = []
        for mul, ir in irreps_x:
            if ir.l > 0:
                irreps_gated_elem.append((mul, ir))
            else:
                irreps_scalars_elem.append((mul, ir))
        self.irreps_scalars = Irreps(irreps_scalars_elem)
        self.irreps_gated = Irreps(irreps_gated_elem)

        gates_parity = 1 if irreps_x.has_parity else None
        if len(self.irreps_gated) and not self.irreps_scalars.get_mul(0, gates_parity):
            raise ValueError(
                "GGNN gated features require an even O(3) or SO(3) scalar source; "
                "odd scalar gates are unsupported"
            )
        self.gate = Gate(None, self.irreps_gated)
        self._gate_block_muls = [mul for mul, _ in self.irreps_gated]
        self.irreps_gates = Irreps(
            [(mul, Irrep(0, gates_parity)) for mul, _ in self.irreps_gated]
        )
        self.irreps_in_blocks = (
            list(self.irreps_scalars)
            + [(mul, Irrep(0, gates_parity)) for mul, _ in self.irreps_gated]
            + list(self.irreps_gated)
        )
        self.irreps_in = Irreps(self.irreps_in_blocks)
        self.irreps_out = Irreps(irreps_x)

        self.act_scalars = nn.ModuleList([
            NormalizedActivation(act_scalar_dict[ir.p if ir.p is not None else 1], mode='second_moment',
                                 n_samples=1_000_000, seed=0)
            for _, ir in self.irreps_scalars
        ])
        self.act_gates = nn.ModuleList([
            NormalizedActivation(act_gate_dict[ir.p if ir.p is not None else 1], mode='second_moment',
                                 n_samples=1_000_000, seed=0)
            for _, ir in self.irreps_gates
        ])
        scalar_segments = []
        self.input_layout = IrrepsLayout(self.irreps_in)
        self._gates_start = 0
        for block in self.input_layout.blocks:
            ir, offset = block.irrep, block.start
            scalar_mul = self.irreps_scalars.get_mul(ir.l, ir.p) if ir.l == 0 else 0
            if scalar_mul:
                scalar_segments.append((offset, offset + scalar_mul))
            if ir.l == 0 and ir.p == gates_parity:
                self._gates_start = offset + scalar_mul
        self._scalar_segments = scalar_segments
        self._gated_start = self.irreps_in.dim - self.irreps_gated.dim

    def get_gate_irreps_in(self):
        r"""返回包括普通标量、门槽及高阶副本的规范输入表示。

        Returns:
            Irreps: 卷积或前置线性所需的完整输入表示。
        """
        return self.irreps_in

    def forward(self, x):
        r"""应用归一化标量激活及逐副本门控。

        Args:
            x (torch.Tensor): 满足 self.irreps_in 的规范扁平特征。

        Returns:
            torch.Tensor: 消费门槽后的 self.irreps_out 特征。
        """
        self.input_layout.validate(x)
        scalar_parts = [act(x[..., s:e]) for (s, e), act in
                        zip(self._scalar_segments, self.act_scalars)]
        if len(self.irreps_gated):
            gates = x[..., self._gates_start:self._gates_start + self.irreps_gates.dim]
            gates = self.act_gates[0](gates)
            scalar_parts.append(self.gate(x[..., self._gated_start:], gates))
        return torch.cat(scalar_parts, dim=-1) if scalar_parts else x[..., :0]


__all__ = ["EquivariantGate"]
