r"""EquiformerV2 含标量LayerNorm和SiLU的共享径向网络。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ...mlp import radial_mlp


class RadialFunction(nn.Module):
    r"""由共享Linear、标量LayerNorm及SiLU构造径向映射。

    $$
     h_{k+1}=\operatorname{SiLU}(\operatorname{LayerNorm}(W_kh_k+b_k)),\quad
     y=W_Kh_K+b_K.
    $$

    Args:
        channels_list (typing.Sequence[int]): 含输入及输出的正整数宽度。

    Shape:
        (...,channels_list[0])映射为(...,channels_list[-1])，隐藏层均含归一化及激活。
    """

    def __init__(self, channels_list):
        super().__init__()
        self.net = radial_mlp(channels_list)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        r"""求值显式末轴宽度的径向标量网络。
        """
        return self.net(inputs)
