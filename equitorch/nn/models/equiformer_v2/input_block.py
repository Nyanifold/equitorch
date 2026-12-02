r"""EquiformerV2 径向零频系数的逆旋转与目标节点初始化。
"""

from __future__ import annotations

from ....irreps import ChanneledIrreps

from ....irreps import SphericalLayout

import copy

import torch
import torch.nn as nn

from .radial_function import RadialFunction
from ...conditioning import atomic_edge_features
from ...initial_embedding import lift_zonal
from ....core.scatter import ScatterSum
from ....core.o2_o3 import SO2AlignedToSO3


class EdgeDegreeEmbedding(torch.nn.Module):
    r"""由径向零频系数生成逆旋转后的目标节点增量。

    $$
     h_i=\bar d^{-1}\sum_{e:t(e)=i}D_e^{-1}
           \operatorname{Lift}_{m=0}[\operatorname{Radial}(a_e)].
    $$

    Args:
        sphere_channels (int): 输出独立通道C。
        lmax_list (typing.Sequence[int]): 全局角阶声明，完整模型使用[L]。
        mmax_list (typing.Sequence[int]): 局部频率声明，完整模型使用[M]。
        coefficient_layout (SphericalLayout): 与L/M匹配的m_block球面布局。
        max_num_elements (int): 类型边嵌入表行数。
        edge_channels_list (typing.Sequence[int]): 边标量及径向隐藏宽度。
        use_atom_edge_embedding (bool): 是否在本模块拼接两端类型嵌入。
        rescale_factor (float): 节点增量的固定除数bar_d。

    Shape:
        原子序数(N,)、边标量(E,I)、边表(2,E)及逆旋转(E,D,DM)生成(N,D,C)。
    """

    def __init__(
        self,
        sphere_channels,
        lmax_list,
        mmax_list,
        coefficient_layout: SphericalLayout,
        max_num_elements,
        edge_channels_list,
        use_atom_edge_embedding,
        rescale_factor,
    ):
        super().__init__()
        self.sphere_channels = sphere_channels
        self.lmax_list = list(lmax_list)
        self.mmax_list = list(mmax_list)
        self.num_resolutions = len(self.lmax_list)
        self.coefficient_layout = coefficient_layout.require(
            max(self.lmax_list), max(self.mmax_list), order="m_block"
        )
        self.m_0_num_coefficients = self.coefficient_layout.order_multiplicities[0]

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

        self.edge_channels_list.append(self.m_0_num_coefficients * self.sphere_channels)
        self.rad_func = RadialFunction(self.edge_channels_list)
        self.rescale_factor = rescale_factor
        self.align_inv = SO2AlignedToSO3(
            ChanneledIrreps(max(self.lmax_list), self.sphere_channels),
            max(self.mmax_list),
        )

    def forward(self, atomic_numbers, edge_distance, edge_index, wigner_inv):
        assert wigner_inv.ndim == 3

        if self.use_atom_edge_embedding:
            x_edge = atomic_edge_features(
                edge_distance, atomic_numbers, edge_index,
                self.source_embedding, self.target_embedding,
            )
        else:
            x_edge = edge_distance

        x_edge_m_0 = self.rad_func(x_edge)
        x_edge_m_0 = x_edge_m_0.reshape(
            -1, self.m_0_num_coefficients, self.sphere_channels
        )
        x_edge_full = lift_zonal(x_edge_m_0, wigner_inv, self.align_inv)

        out = ScatterSum()(x_edge_full, edge_index, num_nodes=atomic_numbers.shape[0])
        return out / self.rescale_factor
