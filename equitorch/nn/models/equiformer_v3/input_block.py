r"""EquiformerV3 径向零频系数、边包络及逆旋转节点初始化。
"""

from __future__ import annotations

from ....irreps import ChanneledIrreps

import copy

import torch.nn as nn

from .radial_function import RadialFunction
from ...conditioning import atomic_edge_features
from ...initial_embedding import lift_zonal
from ....core.scatter import ScatterSum
from ....core.o2_o3 import SO2AlignedToSO3


class EdgeDegreeEmbedding(nn.Module):
    r"""由径向零频系数、边包络和逆旋转生成节点增量。

    $$
     h_i=\bar d^{-1}\sum_{e:t(e)=i}D_e^{-1}
           \operatorname{Lift}_{m=0}[c_e\operatorname{Radial}(a_e)].
    $$

    Args:
        num_channels (int): 节点独立通道C。
        lmax (int): 全局最高角动量L。
        mmax (int): 保留局部频率M。
        max_num_elements (int): 原子序数嵌入表行数。
        edge_channels_list (typing.Sequence[int] | None): 边标量输入及径向隐藏宽度。
        use_atom_edge_embedding (bool): 是否拼接两端原子序数嵌入。
        rescale_factor (float): 目标节点初始化增量的固定除数。

    Shape:
        原子序数(N,)、径向(E,I)、边表(2,E)、逆旋转(E,D,DM)和可选包络(E,1)，
        生成(N,D,C)。包络缺省系数为1。
    """

    def __init__(
        self,
        num_channels,
        lmax,
        mmax,
        max_num_elements,
        edge_channels_list,
        use_atom_edge_embedding,
        rescale_factor,
    ):
        super().__init__()
        self.num_channels = num_channels
        self.lmax = lmax
        self.mmax = mmax

        self.max_num_elements = max_num_elements
        self.edge_channels_list = copy.deepcopy(edge_channels_list)
        self.use_atom_edge_embedding = use_atom_edge_embedding
        if self.use_atom_edge_embedding:
            self.source_embedding = nn.Embedding(
                self.max_num_elements, self.edge_channels_list[-1]
            )
            self.target_embedding = nn.Embedding(
                self.max_num_elements, self.edge_channels_list[-1]
            )
            nn.init.uniform_(self.source_embedding.weight.data, -0.001, 0.001)
            nn.init.uniform_(self.target_embedding.weight.data, -0.001, 0.001)
            self.edge_channels_list[0] = (
                self.edge_channels_list[0] + 2 * self.edge_channels_list[-1]
            )
        else:
            self.source_embedding, self.target_embedding = None, None

        self.edge_channels_list.append((self.lmax + 1) * self.num_channels)
        self.rad_func = RadialFunction(
            self.edge_channels_list,
            lmax=self.lmax,
            mmax=self.mmax,
            use_rad_l_parametrization=True,
            use_expand=False,
        )
        self.rescale_factor = rescale_factor
        self.align_inv = SO2AlignedToSO3(
            ChanneledIrreps(self.lmax, self.num_channels), self.mmax
        )

    def forward(
        self,
        atomic_numbers,
        edge_distance,
        edge_index,
        wigner_inv,
        edge_envelope_weight=None,
    ):
        assert wigner_inv.ndim == 3

        if self.use_atom_edge_embedding:
            x_edge = atomic_edge_features(
                edge_distance, atomic_numbers, edge_index,
                self.source_embedding, self.target_embedding,
            )
        else:
            x_edge = edge_distance

        x_edge_m0 = self.rad_func(x_edge)  # (E, (lmax+1)*C)
        if edge_envelope_weight is not None:
            x_edge_m0 = x_edge_m0 * edge_envelope_weight
        x_edge_m0 = x_edge_m0.view(-1, self.lmax + 1, self.num_channels)

        x_edge_full = lift_zonal(x_edge_m0, wigner_inv, self.align_inv)

        out = ScatterSum()(x_edge_full, edge_index, num_nodes=atomic_numbers.shape[0])
        return out / self.rescale_factor

    def extra_repr(self):
        return f"rescale_factor={self.rescale_factor}"
