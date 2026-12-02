r"""EquiformerV3 径向MLP、degree/频率展开及共享Gaussian距离基。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ...mlp import radial_mlp

from ...radial import GaussianSmearing  # noqa: F401 - framework public export
from ....core._indexing import gather_axis


class RadialFunction(nn.Module):
    r"""求径向标量网络并按degree或频率副本展开门值。

    $$
     h_{k+1}=\operatorname{SiLU}(\operatorname{LayerNorm}(W_kh_k+b_k)),\quad
     g_{edc}=h_{e,route(d),c}.
    $$

    Args:
        channels_list (typing.Sequence[int]): 含输入、隐藏与末层宽度的正整数序列。
        lmax (int | None): 展开时的全局最高阶L。
        mmax (int | None): 展开时的保留频率M。
        use_rad_l_parametrization (bool): True按degree共享门并要求展开时L=M，False按局部频率副本。
        use_expand (bool): True返回系数轴门，False返回原始末轴权重。

    Shape:
        输入(E,I)。不展开时返回(E,channels_list[-1])，展开时末层宽度须为门槽数*C，
        返回(E,D,C)或(E,DM,C)。隐藏层均含标量LayerNorm和SiLU，末层为线性。
    """

    def __init__(
        self,
        channels_list,
        lmax=None,
        mmax=None,
        use_rad_l_parametrization=True,
        use_expand=True,
    ):
        super().__init__()
        self.net = radial_mlp(channels_list)

        self.lmax = lmax
        self.mmax = mmax
        self.use_rad_l_parametrization = use_rad_l_parametrization
        self.use_expand = use_expand

        if self.use_expand:
            if not self.use_rad_l_parametrization:
                expand_index = []
                offset = 0
                for m in range(self.mmax + 1):
                    index = torch.arange((self.lmax + 1 - m))
                    index = index + offset
                    expand_index.append(index)
                    if m > 0:
                        expand_index.append(index)
                    offset = offset + len(index)
                expand_index = torch.cat(expand_index, dim=0).long()
                self.register_buffer("expand_index", expand_index)
                self.num_m_components = offset
                assert channels_list[-1] % self.num_m_components == 0
                self.output_shape = (
                    self.num_m_components,
                    channels_list[-1] // self.num_m_components,
                )
            else:
                assert self.lmax == self.mmax
                expand_index = torch.zeros(((self.lmax + 1) ** 2)).long()
                start_idx = 0
                for degree in range(self.lmax + 1):
                    length = 2 * degree + 1
                    expand_index[start_idx : (start_idx + length)] = degree
                    start_idx = start_idx + length
                self.register_buffer("expand_index", expand_index)
                assert channels_list[-1] % (self.lmax + 1) == 0
                self.output_shape = (
                    self.lmax + 1,
                    channels_list[-1] // (self.lmax + 1),
                )

    def forward(self, inputs):
        outputs = self.net(inputs)
        if self.use_expand:
            outputs = outputs.unflatten(-1, self.output_shape)
            outputs = gather_axis(outputs, self.expand_index, dim=1)
        return outputs
