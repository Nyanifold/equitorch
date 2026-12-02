r"""Allegro 球谐基础副本的通道展开与不变权重缩放。
"""

from __future__ import annotations

import torch
from torch import nn

from ....irreps import ChanneledIrreps, Irreps
from ....core.activations import Gate


class MakeWeightedChannels(nn.Module):
    r"""展开独立通道并用不变标量缩放各基础副本。

    $$
     y_{edc}=\alpha Y_{ed}w_{e,copy(d),c}.
    $$

    Args:
        irreps_in (Irreps | str | typing.Sequence): 规范基础表示，副本数按实际multiplicity。
        multiplicity_out (int): 正输出独立通道数C。
        alpha (float): 固定缩放系数。
        weight_individual_irreps (bool): True逐副本/通道加权，False各副本共享通道权重。

    Shape:
        edge_attr(E,D)，weights为(E,C*num_copies)或(E,C)，返回(E,D,C)。
        独立权重按(channel,canonical_copy)展平，输入基础副本沿D轴排列。

    Note:
        独立分支使用构造精度的block_alpha张量，共享分支用Python标量alpha
        缩放基值，通道展开使用视图并交给纯Gate。
    """

    def __init__(
        self,
        irreps_in,
        multiplicity_out: int,
        alpha: float = 1.0,
        weight_individual_irreps: bool = True,
    ):
        super().__init__()
        self.irreps_in = Irreps(irreps_in)
        if (
            isinstance(multiplicity_out, bool)
            or not isinstance(multiplicity_out, int)
            or multiplicity_out < 1
        ):
            raise ValueError("multiplicity_out must be a positive integer")
        self.multiplicity_out = multiplicity_out
        self.weight_individual_irreps = weight_individual_irreps
        self.alpha = float(alpha)
        self.gate = Gate(None, ChanneledIrreps(self.irreps_in, multiplicity_out))
        self.weight_numel = multiplicity_out * (
            self.gate.num_gates if weight_individual_irreps else 1
        )
        self.register_buffer("block_alpha", torch.tensor(alpha), persistent=False)

    def forward(self, edge_attr: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        r"""在声明的基础副本上展开通道并应用不变权重。
        """
        if edge_attr.ndim != 2 or edge_attr.shape[-1] != self.irreps_in.dim:
            raise ValueError(f"Expected edge_attr shape (E,{self.irreps_in.dim})")
        if weights.shape != (edge_attr.shape[0], self.weight_numel):
            raise ValueError(f"Expected weights shape (E,{self.weight_numel})")
        if self.weight_individual_irreps:
            gates = weights.unflatten(
                -1, (self.multiplicity_out, self.gate.num_gates)
            ).transpose(-1, -2)
            gates = gates * self.block_alpha
            features = edge_attr.unsqueeze(-1).expand(-1, -1, self.multiplicity_out)
        else:
            gates = weights.unsqueeze(-2).expand(-1, self.gate.num_gates, -1)
            features = (
                (self.alpha * edge_attr)
                .unsqueeze(-1)
                .expand(-1, -1, self.multiplicity_out)
            )
        return self.gate(features, gates)
