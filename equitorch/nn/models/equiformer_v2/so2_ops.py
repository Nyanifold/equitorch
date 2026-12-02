r"""Equiformer V2 的 SO(2) 线性与卷积组合。

参考实现为 [so2_ops.py](https://github.com/atomicarchitects/equiformer_v2/blob/d5ad4be729b56f74012ebb7f097f77c5b00a1004/nets/equiformer_v2/so2_ops.py)。
SO2_Convolution 以零频实线性和正频复线性混合局部系数。
SO2_Linear 对同一频率的余弦、正弦分量使用相同实矩阵。
各层通过共享 SO2Linear 与明确的系数布局表达其参数和频率作用。
"""

from __future__ import annotations

from ....irreps import SphericalLayout

from equitorch.irreps import ChanneledIrreps

import copy

import torch
import torch.nn as nn

from ....core.o2.linear import SO2Linear as _SO2LinearPrimitive
from ....core.o2.gate import SO2RealGate
from .radial_function import RadialFunction


def _resolution_layout(layout, degrees, orders):
    expected = SphericalLayout.from_resolutions(degrees, orders)
    layout.require(expected.lmax, expected.mmax, order="m_block")
    if (layout.source_irreps, layout.components) != (expected.source_irreps, expected.components):
        raise ValueError("Coefficient layout differs from the declared resolution copies/truncation")
    return layout


class SO2_Convolution(torch.nn.Module):
    r"""按频率块应用带径向门的复线性和零频仿射。

    输入/输出为m_block次序，实际基础副本与各副本保留频率由coefficient_layout
    声明，外部SO3ToSO2Aligned/SO2AlignedToSO3连接旋转和系数次序。

    数学定义为

    $$
    \begin{gathered}
    \widetilde x^{(m),\prime}=\widetilde x^{(m)}\odot g_m(r),\quad\widetilde y^{(m)}=(A_m+iB_m)\widetilde x^{(m),\prime},\quad y^{(0)}=W_0x^{(0),\prime}+b_0
    \end{gathered}
    $$

    径向门存在时 g 由 rad_func 生成或由调用方按已准备的权重传入。内部固定权重模式可省略径向门。

    Args:
        sphere_channels (int): 独立输入通道C_in。
        m_output_channels (int): 独立输出通道C_out。
        lmax_list (typing.Sequence[int]): 各分辨率最高角阶L_r。
        mmax_list (typing.Sequence[int]): 各分辨率保留频率M_r。
        coefficient_layout (SphericalLayout): 显式m_block布局，记录分辨率基础副本及各副本保留频率。
        internal_weights (bool): True使用内部共享矩阵，False先由径向网络生成输入门。
        edge_channels_list (list[int] | None): 径向网络输入及隐藏宽度。
        extra_m0_output_channels (int | None): 零频独立额外标量宽度。
    """

    def __init__(
        self,
        sphere_channels,
        m_output_channels,
        lmax_list,
        mmax_list,
        coefficient_layout: SphericalLayout,
        internal_weights=True,
        edge_channels_list=None,
        extra_m0_output_channels=None,
    ):
        super().__init__()
        self.sphere_channels = sphere_channels
        self.m_output_channels = m_output_channels
        self.lmax_list = list(lmax_list)
        self.mmax_list = list(mmax_list)
        self.coefficient_layout = _resolution_layout(coefficient_layout, self.lmax_list, self.mmax_list)
        self.num_resolutions = len(self.lmax_list)
        self.internal_weights = internal_weights
        self.edge_channels_list = copy.deepcopy(edge_channels_list)
        self.extra_m0_output_channels = extra_m0_output_channels
        if extra_m0_output_channels is not None and (
            isinstance(extra_m0_output_channels, bool)
            or not isinstance(extra_m0_output_channels, int)
            or extra_m0_output_channels < 0
        ):
            raise ValueError("Extra m0 channels must be a nonnegative integer")

        m_size = self.coefficient_layout.order_multiplicities
        self._m_size = m_size
        self.radial_gate = SO2RealGate(
            None, ChanneledIrreps(self.coefficient_layout.so2_irreps, sphere_channels),
            component_order=self.coefficient_layout.component_order,
        )
        num_channels_m0 = m_size[0] * sphere_channels

        m0_output_channels = self.m_output_channels * (
            num_channels_m0 // self.sphere_channels
        )
        if self.extra_m0_output_channels is not None:
            m0_output_channels = m0_output_channels + self.extra_m0_output_channels
        self.fc_m0 = nn.Linear(num_channels_m0, m0_output_channels)
        num_channels_rad = self.fc_m0.in_features

        # m>0: 用 equitorch SO2Linear 原语（仅声明 m>0 块）
        positive_irreps = self.coefficient_layout.so2_irreps.filter(mmax=0, drop=True)
        self.so2_m_conv = _SO2LinearPrimitive(
            ChanneledIrreps(positive_irreps, self.sphere_channels),
            ChanneledIrreps(positive_irreps, self.m_output_channels),
            bias=False,
        )
        for m in range(1, max(self.mmax_list) + 1):
            num_channels_rad = num_channels_rad + m_size[m] * self.sphere_channels

        self.rad_func = None
        if not self.internal_weights:
            assert self.edge_channels_list is not None
            self.edge_channels_list.append(int(num_channels_rad))
            self.rad_func = RadialFunction(self.edge_channels_list)

    def forward(self, x: torch.Tensor, x_edge: torch.Tensor):
        r"""按m_block布局执行径向调制及逐频率卷积。

        Args:
            x (torch.Tensor): 局部系数(E,DM,C_in)。
            x_edge (torch.Tensor): 使用径向网络时的边标量(E,I)。

        Returns:
            torch.Tensor | tuple[torch.Tensor, torch.Tensor]: 局部输出(E,DM,C_out)，
                已声明extra_m0_output_channels时另返回(E,extra_m0_output_channels)。
        """
        if x.ndim != 3:
            raise ValueError("SO2 features require explicit edge/coefficient/channel axes")
        self.radial_gate.layout.validate(x)
        num_edges = x.shape[0]

        if self.rad_func is not None:
            if x_edge.ndim != 2 or x_edge.shape[0] != num_edges:
                raise ValueError("Radial features require one scalar-feature row per edge")
            x_edge = self.rad_func(x_edge)
            x = self.radial_gate(x, x_edge.reshape(num_edges, self.radial_gate.num_gates,
                                                  self.sphere_channels))

        m_size = self._m_size

        # ---- m = 0 ----
        x_0 = x[:, : m_size[0], :].reshape(num_edges, self.fc_m0.in_features)
        x_0 = self.fc_m0(x_0)
        x_0_extra = None
        if self.extra_m0_output_channels is not None:
            x_0_extra = x_0[:, : self.extra_m0_output_channels]
            x_0 = x_0[:, self.extra_m0_output_channels :]
        x_0 = x_0.view(num_edges, m_size[0], self.m_output_channels)

        # ---- m > 0（sin/cos 混合复线性） ----
        x_m_all = x[:, m_size[0] :, :]  # (E, D_m, C_in)
        x_m_all = self.so2_m_conv(x_m_all)  # (E, D_m, C_out)

        out = torch.cat([x_0, x_m_all], dim=1)  # (E, D_red, C_out)

        if self.extra_m0_output_channels is not None:
            return out, x_0_extra
        return out


class SO2_Linear(torch.nn.Module):
    r"""对同频率两分量应用共享实矩阵，并独立映射零频标量。

    输入/输出为m_block次序，外部对齐组合连接旋转及全局系数。

    数学定义为

    $$
    \begin{gathered}
    y_{\alpha}^{(m)}=W_m[x_{\alpha}^{(m)}\odot g_m(r)]+\mathbf1_{m=0}b_0,\qquad\alpha\in\{\cos,\sin\}
    \end{gathered}
    $$

    正频率的两个分量共享同一个实矩阵。未声明径向条件时 g=1。

    Args:
        sphere_channels (int): 独立输入通道C_in。
        m_output_channels (int): 独立输出通道C_out。
        lmax_list (typing.Sequence[int]): 各分辨率最高角阶L_r。
        mmax_list (typing.Sequence[int]): 各分辨率保留频率M_r。
        coefficient_layout (SphericalLayout): 显式m_block分辨率/副本布局，包含独立截断频率。
        internal_weights (bool): True使用内部共享矩阵，False先由径向网络生成输入门。
        edge_channels_list (list[int] | None): 径向网络输入及隐藏宽度。
    """

    def __init__(
        self,
        sphere_channels,
        m_output_channels,
        lmax_list,
        mmax_list,
        coefficient_layout: SphericalLayout,
        internal_weights=False,
        edge_channels_list=None,
    ):
        super().__init__()
        self.sphere_channels = sphere_channels
        self.m_output_channels = m_output_channels
        self.lmax_list = list(lmax_list)
        self.mmax_list = list(mmax_list)
        self.coefficient_layout = _resolution_layout(coefficient_layout, self.lmax_list, self.mmax_list)
        self.internal_weights = internal_weights
        self.edge_channels_list = copy.deepcopy(edge_channels_list)
        self.num_resolutions = len(self.lmax_list)

        m_size = self.coefficient_layout.order_multiplicities
        self._m_size = m_size
        self.radial_gate = SO2RealGate(
            None, ChanneledIrreps(self.coefficient_layout.so2_irreps, sphere_channels),
            component_order=self.coefficient_layout.component_order,
        )
        num_channels_m0 = m_size[0] * sphere_channels

        self.fc_m0 = nn.Linear(
            num_channels_m0,
            self.m_output_channels * (num_channels_m0 // self.sphere_channels),
        )
        num_channels_rad = self.fc_m0.in_features

        positive_irreps = self.coefficient_layout.so2_irreps.filter(mmax=0, drop=True)
        self.so2_m_fc = _SO2LinearPrimitive(
            ChanneledIrreps(positive_irreps, self.sphere_channels),
            ChanneledIrreps(positive_irreps, self.m_output_channels),
            bias=False,
            mixing="real",
        )
        num_channels_rad += sum(
            m_size[m] * self.sphere_channels for m in range(1, max(self.mmax_list) + 1)
        )

        self.rad_func = None
        if not self.internal_weights:
            assert self.edge_channels_list is not None
            self.edge_channels_list.append(int(num_channels_rad))
            self.rad_func = RadialFunction(self.edge_channels_list)

    def forward(self, x: torch.Tensor, x_edge: torch.Tensor):
        """`x`: (E, D_red, C_in) m-primary；返回 (E, D_red, C_out)。"""
        if x.ndim != 3:
            raise ValueError("SO2 features require explicit edge/coefficient/channel axes")
        self.radial_gate.layout.validate(x)
        batch_size = x.shape[0]

        if self.rad_func is not None:
            if x_edge.ndim != 2 or x_edge.shape[0] != batch_size:
                raise ValueError("Radial features require one scalar-feature row per edge")
            x_edge = self.rad_func(x_edge)
            x = self.radial_gate(x, x_edge.reshape(batch_size, self.radial_gate.num_gates,
                                                  self.sphere_channels))

        m_size = self._m_size
        out = []

        # m = 0
        x_0 = x[:, : m_size[0], :].reshape(batch_size, self.fc_m0.in_features)
        x_0 = self.fc_m0(x_0)
        x_0 = x_0.view(batch_size, m_size[0], self.m_output_channels)
        out.append(x_0)

        x_m = x[:, m_size[0] :, :]
        out.append(self.so2_m_fc(x_m))

        out = torch.cat(out, dim=1)
        return out
