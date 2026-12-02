r"""UMA m_block局部复线性、实权重线性与径向门组合。

来源为 fairchem/core/models/uma/nn/so2_layers.py。正频率调用共享
SO2Linear，零频额外标量由独立线性分支输出，实时与分离快照按构造声明。
"""

from __future__ import annotations

from ....irreps import SphericalLayout

from equitorch.irreps import ChanneledIrreps, SO2RealIrreps

import copy

import torch
import torch.nn as nn
from torch.nn import Linear

from ....core.o2.linear import SO2Linear as _PrimitiveSO2Linear
from ....core.o2.gate import SO2RealGate
from .common import _coefficient_layout
from .radial import RadialMLP


class SO2_m_Conv(torch.nn.Module):
    r"""对单个正频率对应用当前复线性权重。

    数学定义为

    $$
    \begin{gathered}
    \begin{pmatrix}y_{\cos}^{(m)}\\y_{\sin}^{(m)}\end{pmatrix}=\begin{pmatrix}A_m&-B_m\\B_m&A_m\end{pmatrix}\begin{pmatrix}x_{\cos}^{(m)}\\x_{\sin}^{(m)}\end{pmatrix},\qquad m>0
    \end{gathered}
    $$

    副本和通道组成矩阵输入输出轴。

    Args:
        m: 正频率，满足1 <= m <= M <= L。
        sphere_channels: 正输入独立通道数。
        m_output_channels: 正输出独立通道数。
        lmax: 最高阶L，副本数为L-m+1。
        mmax: 最高保留频率M。

    Shape:
        输入(E,2,(L-m+1)*C_in)，返回实/虚部二元组，各为
        (E,L-m+1,C_out)，使用共享SO2Linear。
    """

    def __init__(
        self,
        m: int,
        sphere_channels: int,
        m_output_channels: int,
        lmax: int,
        mmax: int,
    ) -> None:
        super().__init__()

        self.m = m
        self.sphere_channels = sphere_channels
        self.m_output_channels = m_output_channels
        self.lmax = lmax
        self.mmax = mmax

        if any(
            isinstance(v, bool) or not isinstance(v, int)
            for v in (m, sphere_channels, m_output_channels, lmax, mmax)
        ) or not (
            1 <= m <= mmax <= lmax and sphere_channels > 0 and m_output_channels > 0
        ):
            raise ValueError("Require positive channels and integer 1 <= m <= M <= L")
        num_coefficents = self.lmax - m + 1
        num_channels = num_coefficents * self.sphere_channels

        self.out_channels_half = self.m_output_channels * num_coefficents
        self.num_l = num_coefficents
        self.in_size = num_channels

        # 原语 SO2Linear：只构造一个 |m| 块（mul = num_l），m=0 块跳过。
        frequency = SO2RealIrreps([(num_coefficents, self.m)])
        self.fc = _PrimitiveSO2Linear(
            ChanneledIrreps(frequency, self.sphere_channels),
            ChanneledIrreps(frequency, self.m_output_channels),
            bias=False,
        )

    def forward(self, x_m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        r"""对显式(E,2,in_size)浮点输入执行复线性。

        Args:
            x_m (torch.Tensor): 实部/虚部输入对。

        Returns:
            tuple[torch.Tensor, torch.Tensor]: 各为(E,L-m+1,C_out)的实部及虚部。
        """
        if (
            x_m.ndim != 3
            or x_m.shape[1:] != (2, self.in_size)
            or not x_m.is_floating_point()
        ):
            raise ValueError("SO2 input must have floating (E,2,in_size) storage")
        x_so2 = x_m.reshape(x_m.shape[0], 2 * self.num_l, self.sphere_channels)
        y = self.fc(x_so2)  # [E, 2*num_l, C_out]
        return y[:, : self.num_l, :], y[:, self.num_l :, :]

    def extra_repr(self) -> str:
        return (
            f"m={self.m}, sphere_channels={self.sphere_channels}, "
            f"m_output_channels={self.m_output_channels}, "
            f"lmax={self.lmax}, mmax={self.mmax}"
        )


class SO2_m_Conv_Block(torch.nn.Module):
    r"""对单个正频率对应用分离梯度的来源权重快照。

    原始fc参数仍按实际可训练性注册，前向由共享SO2Linear的joint内核读取
    非持久cached_weights。参数更新或ready模块加载参数后继续使用已有快照，
    refresh_cache显式替换。尚未ready的即时调用按来源策略准备快照。

    数学定义为

    $$
    \begin{gathered}
    \widetilde y^{(m)}=\operatorname{stopgrad}(W_{\rm snapshot}^{(m)})\widetilde x^{(m)}
    \end{gathered}
    $$

    snapshot 在准备或显式 refresh_cache 时复制，前向消费已分离的实际复数权重。权重梯度遵循来源快照契约。

    Args:
        m: 正局部频率m。
        sphere_channels: 输入通道C_in。
        m_output_channels: 输出通道C_out。
        lmax: 最高来源阶L。
        mmax: 保留频率M，m <= M <= L。

    Shape:
        输入(E,2,(L-m+1)*C_in)，实/虚部输出各为
        (E,L-m+1,C_out)。compile/export前显式准备缓存。
    """

    def __init__(
        self,
        m: int,
        sphere_channels: int,
        m_output_channels: int,
        lmax: int,
        mmax: int,
    ) -> None:
        super().__init__()

        self.m = m
        self.sphere_channels = sphere_channels
        self.m_output_channels = m_output_channels
        self.lmax = lmax
        self.mmax = mmax

        if any(
            isinstance(v, bool) or not isinstance(v, int)
            for v in (m, sphere_channels, m_output_channels, lmax, mmax)
        ) or not (
            1 <= m <= mmax <= lmax and sphere_channels > 0 and m_output_channels > 0
        ):
            raise ValueError("Require positive channels and integer 1 <= m <= M <= L")
        num_coefficents = self.lmax - m + 1
        num_channels = num_coefficents * self.sphere_channels

        self.out_channels_half = self.m_output_channels * num_coefficents
        self.in_size = num_channels
        self.num_l = num_coefficents

        frequency = SO2RealIrreps([(num_coefficents, self.m)])
        self.fc = _PrimitiveSO2Linear(
            ChanneledIrreps(frequency, self.sphere_channels),
            ChanneledIrreps(frequency, self.m_output_channels),
            bias=False,
            complex_execution="joint",
        )
        self.register_buffer(
            "cached_weights", torch.zeros_like(self.fc.weights), persistent=False
        )
        self.cache_ready = False

    @torch.no_grad()
    def refresh_cache(self):
        r"""复制当前原始权重为分离梯度的快照，并置为ready。
        """
        self.cached_weights = self.fc.weights.detach().clone()
        self.cache_ready = True
        return self

    def forward(self, x_m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        r"""用已准备的分离快照映射显式实部/虚部输入坐标。
        """
        if not self.cache_ready:
            if torch.compiler.is_compiling():
                raise ValueError(
                    "Prepare SO2 snapshot with refresh_cache before compile/export"
                )
            self.refresh_cache()
        if (
            x_m.ndim != 3
            or x_m.shape[1:] != (2, self.in_size)
            or not x_m.is_floating_point()
        ):
            raise ValueError(
                "Cached SO2 input must have floating (E,2,in_size) storage"
            )
        value = x_m.reshape(x_m.shape[0], 2 * self.num_l, self.sphere_channels)
        result = self.fc(value, weight=self.cached_weights)
        return result[:, : self.num_l], result[:, self.num_l :]

    def extra_repr(self) -> str:
        return (
            f"m={self.m}, sphere_channels={self.sphere_channels}, "
            f"m_output_channels={self.m_output_channels}, "
            f"lmax={self.lmax}, mmax={self.mmax}"
        )


class SO2_Convolution(torch.nn.Module):
    r"""在显式m_block布局中执行径向调制及逐频率卷积。

    系数域由显式 SphericalLayout 定义；m>0 卷积经 `SO2_m_Conv` → equitorch `SO2Linear` 原语。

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
        lmax (int): 最高全局阶L。
        mmax (int): 保留局部频率M。
        coefficient_layout (SphericalLayout): 每阶单副本的m_block布局。
        internal_weights (bool): True省略径向网络，False注册径向网络。
        edge_channels_list (list[int] | None): 外部径向网络的输入及隐藏宽度。
        extra_m0_output_channels (int | None): 零频独立额外标量输出宽度。
        radial_input (str): raw调用注册网络，precomputed读取预计算径向门。
        weight_state (str): live或正频率使用分离快照。

    Shape:
        输入(E,D_M,C_in)，输出(E,D_M,C_out)。额外零频宽度声明时返回
        (coefficients,extra_scalars)，后者为(E,extra_m0_output_channels)。
    """

    def __init__(
        self,
        sphere_channels: int,
        m_output_channels: int,
        lmax: int,
        mmax: int,
        coefficient_layout: SphericalLayout,
        internal_weights: bool = True,
        edge_channels_list: list[int] | None = None,
        extra_m0_output_channels: int | None = None,
        *,
        radial_input: str = "raw",
        weight_state: str = "live",
    ) -> None:
        super().__init__()
        self.sphere_channels = sphere_channels
        self.m_output_channels = m_output_channels
        self.lmax = lmax
        self.mmax = mmax
        self.coefficient_layout = _coefficient_layout(coefficient_layout, lmax, mmax)
        if weight_state not in ("live", "snapshot"):
            raise ValueError("weight_state must be live or snapshot")
        self.weight_state = weight_state
        self.internal_weights = internal_weights
        if radial_input not in ("raw", "precomputed") or (
            internal_weights and radial_input != "raw"
        ):
            raise ValueError("Declare raw or precomputed external radial input")
        self.radial_input = radial_input
        self.extra_m0_output_channels = extra_m0_output_channels
        self.edge_channels_list = (
            copy.deepcopy(edge_channels_list)
            if edge_channels_list is not None
            else None
        )

        num_channels_m0 = (self.lmax + 1) * self.sphere_channels

        m0_output_channels = self.m_output_channels * (
            num_channels_m0 // self.sphere_channels
        )
        if self.extra_m0_output_channels is not None:
            m0_output_channels = m0_output_channels + self.extra_m0_output_channels
        self.fc_m0 = Linear(num_channels_m0, m0_output_channels)
        num_channels_rad = self.fc_m0.in_features

        self.so2_m_conv = nn.ModuleList()
        for m in range(1, self.mmax + 1):
            self.so2_m_conv.append(
                (SO2_m_Conv if weight_state == "live" else SO2_m_Conv_Block)(
                    m,
                    self.sphere_channels,
                    self.m_output_channels,
                    self.lmax,
                    self.mmax,
                )
            )
            num_channels_rad = num_channels_rad + self.so2_m_conv[-1].in_size

        self.rad_func = None
        if not self.internal_weights:
            assert edge_channels_list is not None
            edge_channels_list = copy.deepcopy(edge_channels_list)
            edge_channels_list.append(int(num_channels_rad))
            self.rad_func = RadialMLP(edge_channels_list)

        self.m_split_sizes = list(self.coefficient_layout.order_sizes)
        self.radial_gate = SO2RealGate(
            None,
            ChanneledIrreps(self.coefficient_layout.so2_irreps, sphere_channels),
            component_order=self.coefficient_layout.component_order,
        )

    def forward(
        self,
        x: torch.Tensor,
        x_edge: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # Compute radial embedding from raw x_edge if we have external weights
        if self.rad_func is not None and self.radial_input == "raw":
            x_edge = self.rad_func(x_edge)
        if x_edge is not None and (
            self.weight_state == "live" or not self.internal_weights
        ):
            x = self.radial_gate(
                x,
                x_edge.reshape(
                    x.shape[0], self.radial_gate.num_gates, self.sphere_channels
                ),
            )

        x_by_m = x.split(self.m_split_sizes, dim=1)

        num_edges = x.shape[0]
        x_0 = x_by_m[0].reshape(num_edges, self.fc_m0.in_features)
        x_0 = self.fc_m0(x_0)

        if self.extra_m0_output_channels is not None:
            x_0_extra, x_0 = x_0.split(
                (
                    self.extra_m0_output_channels,
                    self.fc_m0.out_features - self.extra_m0_output_channels,
                ),
                -1,
            )

        out = [
            x_0.reshape(
                num_edges,
                self.coefficient_layout.order_multiplicities[0],
                self.m_output_channels,
            )
        ]

        for m in range(1, self.mmax + 1):
            x_m = x_by_m[m].reshape(
                num_edges,
                2,
                self.coefficient_layout.order_multiplicities[m] * self.sphere_channels,
            )
            x_m = self.so2_m_conv[m - 1](x_m)
            out.extend(x_m)

        out = torch.cat(out, dim=1)

        if self.extra_m0_output_channels is not None:
            return out, x_0_extra
        else:
            return out


class SO2_Linear(torch.nn.Module):
    r"""对m_block局部系数应用逐频率共享实矩阵。

    输入/输出均为
    **m-primary** 布局；m=0 为普通 Linear，m>0 对 (m, C) 特征做普通
    Linear（cos/sin 两行共享权重、互不混合）。l↔m 置换由外部原语完成，
    系数分段在构造期由 SphericalLayout 的 order_multiplicities 确定。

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
        lmax (int): 最高全局阶L。
        mmax (int): 保留局部频率M。
        coefficient_layout (SphericalLayout): 每阶单副本的m_block布局。
        internal_weights (bool): True省略径向网络，False注册径向网络。
        edge_channels_list (list[int] | None): 外部径向网络的输入及隐藏宽度。

    Shape:
        输入(E,D_M,C_in)及所需边标量，输出(E,D_M,C_out)，非零频率对共享实矩阵。
    """

    def __init__(
        self,
        sphere_channels: int,
        m_output_channels: int,
        lmax: int,
        mmax: int,
        coefficient_layout: SphericalLayout,
        internal_weights: bool = False,
        edge_channels_list: list[int] | None = None,
    ) -> None:
        super().__init__()
        self.sphere_channels = sphere_channels
        self.m_output_channels = m_output_channels
        self.lmax = lmax
        self.mmax = mmax
        self.coefficient_layout = _coefficient_layout(coefficient_layout, lmax, mmax)
        self.internal_weights = internal_weights
        self.edge_channels_list = copy.deepcopy(edge_channels_list)

        m_size = self.coefficient_layout.order_multiplicities
        self._m_size = m_size
        self.radial_gate = SO2RealGate(
            None,
            ChanneledIrreps(self.coefficient_layout.so2_irreps, sphere_channels),
            component_order=self.coefficient_layout.component_order,
        )
        num_channels_m0 = m_size[0] * self.sphere_channels

        self.fc_m0 = Linear(
            num_channels_m0,
            self.m_output_channels * (num_channels_m0 // self.sphere_channels),
        )
        num_channels_rad = self.fc_m0.in_features

        positive_irreps = self.coefficient_layout.so2_irreps.filter(mmax=0, drop=True)
        self.so2_m_fc = _PrimitiveSO2Linear(
            ChanneledIrreps(positive_irreps, self.sphere_channels),
            ChanneledIrreps(positive_irreps, self.m_output_channels),
            bias=False,
            mixing="real",
        )
        num_channels_rad += sum(
            m_size[m] * self.sphere_channels for m in range(1, self.mmax + 1)
        )

        self.rad_func = None
        if not self.internal_weights:
            assert self.edge_channels_list is not None
            self.edge_channels_list.append(int(num_channels_rad))
            self.rad_func = RadialMLP(self.edge_channels_list)

    def forward(self, x: torch.Tensor, x_edge: torch.Tensor) -> torch.Tensor:
        """`x`: (E, D_red, C_in) m-primary；返回 (E, D_red, C_out)。"""
        batch_size = x.shape[0]

        if self.rad_func is not None:
            x_edge = self.rad_func(x_edge)
            x = self.radial_gate(
                x,
                x_edge.reshape(
                    batch_size, self.radial_gate.num_gates, self.sphere_channels
                ),
            )

        m_size = self._m_size
        out = []

        x_0 = x[:, : m_size[0], :].reshape(batch_size, m_size[0] * self.sphere_channels)
        x_0 = self.fc_m0(x_0)
        x_0 = x_0.view(batch_size, m_size[0], self.m_output_channels)
        out.append(x_0)

        x_m = x[:, m_size[0] :, :]
        out.append(self.so2_m_fc(x_m))

        out = torch.cat(out, dim=1)
        return out


__all__ = [
    "SO2_m_Conv",
    "SO2_m_Conv_Block",
    "SO2_Convolution",
    "SO2_Linear",
]
