"""eSEN 局部消息中的径向条件化 SO(2) 线性组合。"""

from ....irreps import SphericalLayout
from ..fairchem.so2_layers import SO2_Convolution


class ESENSO2Convolution(SO2_Convolution):
    r"""复用共享门控和复 SO(2) 线性，使用显式 m_block 系数。

    数学定义为

    $$
    \begin{gathered}
    \widetilde x^{(m),\prime}=\widetilde x^{(m)}\odot g_m(r),\quad\widetilde y^{(m)}=(A_m+iB_m)\widetilde x^{(m),\prime},\quad y^{(0)}=W_0x^{(0),\prime}+b_0
    \end{gathered}
    $$

    径向门存在时 g 由 rad_func 生成或由调用方按已准备的权重传入。内部固定权重模式可省略径向门。

    Args:
        sphere_channels (int): 输入独立通道数。
        m_output_channels (int): 输出独立通道数。
        lmax (int): 最高角动量 L。
        mmax (int): 最高保留频率 M。
        internal_weights (bool): True 时忽略边标量输入。
        edge_channels_list (list[int] | None): 径向 MLP 的输入和隐藏宽度。
        extra_m0_output_channels (int | None): 首部额外标量输出数，None 时仅返回系数。

    Shape:
        输入 (E,D_M,C_in)，输出 (E,D_M,C_out)。各频率有 L-m+1 个副本。
        输入及输出均为 SphericalLayout 的 m_block 顺序。
    """

    def __init__(
        self,
        sphere_channels,
        m_output_channels,
        lmax,
        mmax,
        internal_weights=True,
        edge_channels_list=None,
        extra_m0_output_channels=None,
    ):
        super().__init__(
            sphere_channels,
            m_output_channels,
            lmax,
            mmax,
            SphericalLayout(lmax, mmax, order="m_block"),
            internal_weights=internal_weights,
            edge_channels_list=edge_channels_list,
            extra_m0_output_channels=extra_m0_output_channels,
            weight_state="live",
            radial_input="raw",
        )

    def forward(self, x, x_edge=None):
        """按来源约定，仅在外部径向条件模式消费边标量。

        Args:
            x (torch.Tensor): m_block系数，形状为(E,D_M,C_in)。
            x_edge (torch.Tensor | None): 外部径向标量，形状为(E,C_edge)。

        Returns:
            torch.Tensor | tuple[torch.Tensor, torch.Tensor]: 输出系数
                (E,D_M,C_out)，配置额外m=0输出时同时返回对应标量。
        """
        return super().forward(x, None if self.internal_weights else x_edge)
