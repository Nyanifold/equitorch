r"""EquiformerV3 使用共享SO2Linear的局部复线性与独立零频输出。
"""

from __future__ import annotations

from equitorch.irreps import ChanneledIrreps, SO2RealIrreps, SphericalLayout


import torch

from ....core.o2.linear import SO2Linear as _SO2LinearPrimitive


class SO2MLinear(torch.nn.Module):
    r"""对单个正频率对应用共享SO(2)复矩阵。

    数学定义为

    $$
    \begin{gathered}
    \begin{pmatrix}y_{\cos}^{(m)}\\y_{\sin}^{(m)}\end{pmatrix}=\begin{pmatrix}A_m&-B_m\\B_m&A_m\end{pmatrix}\begin{pmatrix}x_{\cos}^{(m)}\\x_{\sin}^{(m)}\end{pmatrix},\qquad m>0
    \end{gathered}
    $$

    副本和通道组成矩阵输入输出轴。

    Args:
        m (int): 正频率m，1<=m<=L。
        num_in_channels (int): 独立输入通道C_in。
        num_out_channels (int): 独立输出通道C_out。
        lmax (int): 最高角阶L，定义L-m+1个阶副本。

    Shape:
        输入(E,2,(L-m+1)*C_in)，拼接输出(E,2,(L-m+1)*C_out)，
        分开输出时返回两个(E,1,(L-m+1)*C_out)张量。
    """

    def __init__(self, m, num_in_channels, num_out_channels, lmax):
        super().__init__()
        if (
            isinstance(lmax, bool)
            or not isinstance(lmax, int)
            or isinstance(m, bool)
            or not isinstance(m, int)
            or not 1 <= m <= lmax
        ):
            raise ValueError("Single SO(2) frequency requires integer 1 <= m <= lmax")
        self.m = m
        self.num_in_channels = num_in_channels
        self.num_out_channels = num_out_channels
        self.lmax = lmax
        num_m_components = self.lmax - self.m + 1
        self.in_features = num_m_components * self.num_in_channels
        self.out_features = num_m_components * self.num_out_channels
        frequency = SO2RealIrreps([(num_m_components, self.m)])
        self.linear = _SO2LinearPrimitive(
            ChanneledIrreps(frequency, self.num_in_channels),
            ChanneledIrreps(frequency, self.num_out_channels),
            bias=False,
        )

    def forward(self, x_m, concat_outputs=True):
        r"""映射声明的单频率实/虚系数对。

        Args:
            x_m (torch.Tensor): 输入(E,2,in_features)。
            concat_outputs (bool): 是否拼接为单张量。

        Returns:
            torch.Tensor | tuple[torch.Tensor, torch.Tensor]: 拼接(E,2,out_features)，
                或两个(E,1,out_features)张量。
        """
        if x_m.ndim != 3 or x_m.shape[1:] != (2, self.in_features):
            raise ValueError("Single SO(2) input must have shape (E,2,in_features)")
        n = x_m.shape[0]
        x = x_m.reshape(n, self.linear.input_layout.dim, self.num_in_channels)
        y = self.linear(x).reshape(n, 2, self.out_features)
        if concat_outputs:
            return y
        return y[:, :1], y[:, 1:]


class SO2Linear(torch.nn.Module):
    r"""按显式球面m_block布局应用逐频率复线性。

    数学定义为

    $$
    \begin{gathered}
    \widetilde y^{(m)}=(A_m+iB_m)\widetilde x^{(m)},\quad\widetilde x^{(m)}=x_{\cos}^{(m)}+ix_{\sin}^{(m)},\qquad y^{(0)}=W_0x^{(0)}+b_0
    \end{gathered}
    $$

    每个频率的角动量副本及通道组成矩阵轴。可选的额外零频率输出从 m=0 仿射结果切分。

    Args:
        num_in_channels (int): 独立输入通道C_in。
        num_out_channels (int): 独立输出通道C_out。
        lmax (int): 最高来源角阶L。
        mmax (int): 保留频率M，0<=M<=L。
        extra_m0_out_channels (int | None): 额外不变标量宽度，None返回特征张量，零宽度仍返回含空额外输出的二元组。

    Shape:
        局部(E,DM,C_in)映射为(E,DM,C_out)，DM由m_block布局确定，
        额外标量为(E,extra_m0_out_channels)。
    """

    def __init__(
        self, num_in_channels, num_out_channels, lmax, mmax, extra_m0_out_channels=None
    ):
        super().__init__()
        self.num_in_channels = num_in_channels
        self.num_out_channels = num_out_channels
        self.lmax = lmax
        self.mmax = mmax
        self.extra_m0_out_channels = extra_m0_out_channels
        self.coefficient_layout = SphericalLayout(lmax, mmax, order="m_block")
        if extra_m0_out_channels is not None and (
            isinstance(extra_m0_out_channels, bool)
            or not isinstance(extra_m0_out_channels, int)
            or extra_m0_out_channels < 0
        ):
            raise ValueError("Extra m=0 channels must be a nonnegative integer")
        muls = self.coefficient_layout.order_multiplicities[1:]
        nonzero_irreps = SO2RealIrreps([(mu, m) for m, mu in enumerate(muls, 1)])
        input_declaration = ChanneledIrreps(nonzero_irreps, num_in_channels)
        output_declaration = ChanneledIrreps(nonzero_irreps, num_out_channels)

        num_in_channels_m0 = (self.lmax + 1) * self.num_in_channels
        num_out_channels_m0 = (self.lmax + 1) * self.num_out_channels
        if self.extra_m0_out_channels is not None:
            self.num_channels_m0_list = [
                self.extra_m0_out_channels,
                num_out_channels_m0,
            ]
            num_out_channels_m0 = num_out_channels_m0 + self.extra_m0_out_channels
        self.fc_m0 = torch.nn.Linear(num_in_channels_m0, num_out_channels_m0)

        self.so2_m_linear = _SO2LinearPrimitive(
            input_declaration,
            output_declaration,
            bias=False,
        )

    def forward(self, x):
        r"""按声明的m_block布局映射系数和独立标量输出。

        Args:
            x (torch.Tensor): 局部特征(E,DM,C_in)。

        Returns:
            torch.Tensor | tuple[torch.Tensor, torch.Tensor]: 局部(E,DM,C_out)，
                声明extra_m0_out_channels时另返回额外零频标量。
        """
        if x.ndim != 3 or x.shape[1:] != (
            self.coefficient_layout.dim,
            self.num_in_channels,
        ):
            raise ValueError("SO(2) coefficient/channel shape differs from its layout")
        num_edges = x.shape[0]
        outputs = []

        x_m0 = x.narrow(1, 0, (self.lmax + 1))
        x_m0 = x_m0.reshape(num_edges, self.fc_m0.in_features)
        x_m0 = self.fc_m0(x_m0)

        x_m0_extra = None
        if self.extra_m0_out_channels is not None:
            x_m0_extra, x_m0 = torch.split(x_m0, self.num_channels_m0_list, dim=1)

        x_m0 = x_m0.view(num_edges, self.lmax + 1, self.num_out_channels)
        outputs.append(x_m0)

        x_m_rest = x[:, self.lmax + 1 :, :]  # (N, D_m_rest, C_in)
        y_m_rest = self.so2_m_linear(x_m_rest)  # (N, D_m_rest, C_out)
        outputs.append(y_m_rest)

        outputs = torch.cat(outputs, dim=1)

        if self.extra_m0_out_channels is not None:
            return outputs, x_m0_extra
        return outputs
