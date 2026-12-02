r"""EquiformerV2 显式旋转输入的局部注意力、球面前馈和预归一化残差。

来源为 equiformer_v2/transformer_block.py。wigner/wigner_inv属于本次
前向的显式连续输入，布局计划在构造时确定局部频率和基础副本。
"""

from __future__ import annotations

from ...conditioning import atomic_edge_features

from ....irreps import Irreps, ChanneledIrreps

import copy
import math

import torch
import torch.nn as nn

from ...gating import SphericalGate, spherical_tensor_gate
from ...scalars import SmoothLeakyReLU
from ...scalar_network import ScalarLayerNorm
from ....core._indexing import gather_axis
from .activation import make_grid_activation
from .layer_norm import get_normalization_layer
from .so2_ops import SO2_Convolution
from .so3 import SO3_LinearV2
from .radial_function import RadialFunction
from ...regularization import GraphDropPath, spherical_dropout
from ....irreps import SphericalLayout
from ....core.spherical_grid import ToSphericalGrid
from ....core.scatter import ScatterSum, ScatterSoftmax
from ....core.o2_o3 import SO3ToSO2Aligned, SO2AlignedToSO3


class SO2EquivariantGraphAttention(torch.nn.Module):
    r"""以不变逐头打分加权局部SO(2)值消息并归约到目标节点。

    $$
     \begin{aligned}
     q_{eh}&=a_h^{\mathsf T}\phi(\operatorname{Norm}(s_{eh})),\\
     \alpha_{eh}&=\operatorname{softmax}_{e:t(e)=i}(q_{eh}),\\
     y_i&=L_{proj}\sum_{e:t(e)=i}D_e^{-1}[\alpha_e\odot v_e].
     \end{aligned}
    $$

    softmax按组最大值稳定化后在分母加1e-16，alpha_drop作用于其输出。
    局部张量及门/网格激活通过显式m_block与截断l_major计划连接。

    Args:
        sphere_channels (int): 全局输入独立通道C。
        hidden_channels (int): 第一层局部卷积通道。
        num_heads (int): 注意力头数H。
        attn_alpha_channels (int): 每头标量打分宽度A。
        attn_value_channels (int): 每头值通道V。
        output_channels (int): 节点输出通道O。
        lmax_list (typing.Sequence[int]): 全局角阶列表，完整网络按[L]连接。
        mmax_list (typing.Sequence[int]): 保留频率列表，完整网络按[M]连接。
        coefficient_layout (SphericalLayout): 源基础副本和实际截断的m_block布局。
        max_num_elements (int): 可选类型边嵌入表行数。
        edge_channels_list (typing.Sequence[int]): 边标量及径向隐藏宽度。
        use_atom_edge_embedding (bool): 是否在本模块拼接两端类型嵌入。
        use_m_share_rad (bool): 是否在对齐前按degree共享径向门。
        use_s2_act_attn (bool): 构造要求False，打分由额外零频标量生成。
        use_attn_renorm (bool): 是否对每头打分通道做LayerNorm。
        use_gate_act (bool): 选择局部谱域门。
        use_sep_s2_act (bool): 网格激活是否替换独立零阶标量。
        alpha_drop (float): softmax后权重随机失活概率。
        s2_grid_scale (int): 球面采样比例。
        s2_grid_resolution (int | None): 显式网格分辨率。

    Shape:
        单分辨率网络输入x(N,D,C)、类型(N,)、边标量(E,I)、边表(2,E)，
        以及wigner(E,DM,D)/wigner_inv(E,D,DM)，返回(N,D,O)。
        局部值为(E,DM,H,V)，注意力标量为(E,H,A)。
    """

    def __init__(
        self,
        sphere_channels,
        hidden_channels,
        num_heads,
        attn_alpha_channels,
        attn_value_channels,
        output_channels,
        lmax_list,
        mmax_list,
        coefficient_layout: SphericalLayout,
        max_num_elements,
        edge_channels_list,
        use_atom_edge_embedding=True,
        use_m_share_rad=False,
        use_s2_act_attn=False,
        use_attn_renorm=True,
        use_gate_act=False,
        use_sep_s2_act=True,
        alpha_drop=0.0,
        s2_grid_scale: int = 1,
        s2_grid_resolution: int | None = None,
    ):
        super().__init__()
        self.s2_grid_scale = s2_grid_scale
        self.s2_grid_resolution = s2_grid_resolution
        self.sphere_channels = sphere_channels
        self.hidden_channels = hidden_channels
        self.num_heads = num_heads
        self.attn_alpha_channels = attn_alpha_channels
        self.attn_value_channels = attn_value_channels
        self.output_channels = output_channels
        self.lmax_list = list(lmax_list)
        self.mmax_list = list(mmax_list)
        self.num_resolutions = len(self.lmax_list)
        self.coefficient_layout = coefficient_layout.require(
            max(self.lmax_list), max(self.mmax_list), order="m_block"
        )
        self.max_num_elements = max_num_elements
        self.edge_channels_list = copy.deepcopy(edge_channels_list)
        self.use_atom_edge_embedding = use_atom_edge_embedding
        self.use_m_share_rad = use_m_share_rad
        self.use_s2_act_attn = use_s2_act_attn
        self.use_attn_renorm = use_attn_renorm
        self.use_gate_act = use_gate_act
        self.use_sep_s2_act = use_sep_s2_act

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

        assert not self.use_s2_act_attn

        # 截断 Wigner-D 的一步对齐原语（特征第一、D 第二）。
        # Forward consumes only the explicitly declared dense rectangular pair.
        _so3_irreps = self.coefficient_layout.source_irreps
        _mmax = max(self.mmax_list)
        self.align = SO3ToSO2Aligned(
            ChanneledIrreps(_so3_irreps, 2 * self.sphere_channels), _mmax,
            coefficient_layout=self.coefficient_layout,
        )
        self.align_inv = SO2AlignedToSO3(
            ChanneledIrreps(_so3_irreps, self.num_heads * self.attn_value_channels),
            _mmax,
            coefficient_layout=self.coefficient_layout,
        )

        extra_m0_output_channels = None
        if not self.use_s2_act_attn:
            extra_m0_output_channels = self.num_heads * self.attn_alpha_channels
            if self.use_gate_act:
                extra_m0_output_channels = (
                    extra_m0_output_channels
                    + max(self.lmax_list) * self.hidden_channels
                )
            else:
                if self.use_sep_s2_act:
                    extra_m0_output_channels = (
                        extra_m0_output_channels + self.hidden_channels
                    )

        if self.use_m_share_rad:
            self.edge_channels_list = self.edge_channels_list + [
                2 * self.sphere_channels * (max(self.lmax_list) + 1)
            ]
            self.rad_func = RadialFunction(self.edge_channels_list)
            self.radial_gate = spherical_tensor_gate(
                max(self.lmax_list), max(self.lmax_list), 2 * self.sphere_channels
            )

        self.so2_conv_1 = SO2_Convolution(
            2 * self.sphere_channels,
            self.hidden_channels,
            self.lmax_list,
            self.mmax_list,
            self.coefficient_layout,
            internal_weights=(False if not self.use_m_share_rad else True),
            edge_channels_list=(
                self.edge_channels_list if not self.use_m_share_rad else None
            ),
            extra_m0_output_channels=extra_m0_output_channels,
        )

        if self.use_s2_act_attn:
            self.alpha_norm = None
            self.alpha_act = None
            self.alpha_dot = None
        else:
            if self.use_attn_renorm:
                self.alpha_norm = ScalarLayerNorm(self.attn_alpha_channels)
            else:
                self.alpha_norm = torch.nn.Identity()
            self.alpha_act = SmoothLeakyReLU()
            self.alpha_dot = torch.nn.Parameter(
                torch.randn(self.num_heads, self.attn_alpha_channels)
            )
            std = 1.0 / math.sqrt(self.attn_alpha_channels)
            torch.nn.init.uniform_(self.alpha_dot, -std, std)

        self.alpha_dropout = None
        if alpha_drop != 0.0:
            self.alpha_dropout = torch.nn.Dropout(alpha_drop)
        self.attn_softmax = ScatterSoftmax(
            epsilon=1e-16, epsilon_mode="add", detach_max=True
        )
        self.scatter = ScatterSum()

        if self.use_gate_act:
            self.gate_act = SphericalGate(
                lmax=max(self.lmax_list),
                mmax=max(self.mmax_list),
                num_channels=self.hidden_channels,
            )
        else:
            if self.use_sep_s2_act:
                self.s2_act = make_grid_activation(
                    separable=True,
                    lmax=max(self.lmax_list),
                    mmax=max(self.mmax_list),
                    grid_scale=self.s2_grid_scale,
                    grid_resolution=self.s2_grid_resolution,
                )
            else:
                self.s2_act = make_grid_activation(
                    lmax=max(self.lmax_list),
                    mmax=max(self.mmax_list),
                    grid_scale=self.s2_grid_scale,
                    grid_resolution=self.s2_grid_resolution,
                )

        self.so2_conv_2 = SO2_Convolution(
            self.hidden_channels,
            self.num_heads * self.attn_value_channels,
            self.lmax_list,
            self.mmax_list,
            self.coefficient_layout,
            internal_weights=True,
            edge_channels_list=None,
            extra_m0_output_channels=(self.num_heads if self.use_s2_act_attn else None),
        )

        self.proj = SO3_LinearV2(
            self.num_heads * self.attn_value_channels,
            self.output_channels,
            lmax=self.lmax_list[0],
        )

    # -- 前向 ---------------------------------------------------------------
    def forward(
        self,
        x: torch.Tensor,
        atomic_numbers: torch.Tensor,
        edge_distance: torch.Tensor,
        edge_index: torch.Tensor,
        wigner: torch.Tensor,
        wigner_inv: torch.Tensor,
    ):
        assert wigner.ndim == 3 and wigner_inv.ndim == 3

        if self.use_atom_edge_embedding:
            x_edge = atomic_edge_features(
                edge_distance, atomic_numbers, edge_index,
                self.source_embedding, self.target_embedding,
            )
        else:
            x_edge = edge_distance

        x_source = gather_axis(x, edge_index[0], dim=0)
        x_target = gather_axis(x, edge_index[1], dim=0)
        x_message = torch.cat((x_source, x_target), dim=2)

        if self.use_m_share_rad:
            x_edge_weight = self.rad_func(x_edge)
            x_edge_weight = x_edge_weight.reshape(
                x_message.shape[0], max(self.lmax_list) + 1, 2 * self.sphere_channels
            )
            x_message = self.radial_gate(x_message, x_edge_weight)

        # 全 l-primary -> 截断 m-primary；SO2 卷积是纯 m-primary 操作。
        x_message = self.align(x_message, wigner)

        if self.use_s2_act_attn:
            x_message = self.so2_conv_1(x_message, x_edge)
        else:
            x_message, x_0_extra = self.so2_conv_1(x_message, x_edge)

        # 激活层按参考语义消费 reduced l-primary。
        x_message_l = gather_axis(x_message, self.align_inv.inv_perm, dim=1)

        x_alpha_num_channels = self.num_heads * self.attn_alpha_channels
        if self.use_gate_act:
            x_0_gating = x_0_extra.narrow(
                1, x_alpha_num_channels, x_0_extra.shape[1] - x_alpha_num_channels
            )
            x_0_alpha = x_0_extra.narrow(1, 0, x_alpha_num_channels)
            x_message_l = self.gate_act(
                x_message_l,
                x_0_gating.unflatten(-1, (max(self.lmax_list), self.hidden_channels)),
            )
        else:
            if self.use_sep_s2_act:
                x_0_gating = x_0_extra.narrow(
                    1, x_alpha_num_channels, x_0_extra.shape[1] - x_alpha_num_channels
                )
                x_0_alpha = x_0_extra.narrow(1, 0, x_alpha_num_channels)
                x_message_l = self.s2_act(x_message_l, scalars=x_0_gating.unsqueeze(-2))
            else:
                x_0_alpha = x_0_extra
                x_message_l = self.s2_act(x_message_l)

        x_message = gather_axis(x_message_l, self.align.perm, dim=1)

        if self.use_s2_act_attn:
            x_message, x_0_extra = self.so2_conv_2(x_message, x_edge)
        else:
            x_message = self.so2_conv_2(x_message, x_edge)

        if self.use_s2_act_attn:
            alpha = x_0_extra
        else:
            x_0_alpha = x_0_alpha.reshape(-1, self.num_heads, self.attn_alpha_channels)
            x_0_alpha = self.alpha_norm(x_0_alpha)
            x_0_alpha = self.alpha_act(x_0_alpha)
            alpha = torch.einsum("bik,ik->bi", x_0_alpha, self.alpha_dot)

        alpha = self.attn_softmax(alpha, edge_index[1], num_nodes=x.shape[0])
        alpha = alpha.reshape(alpha.shape[0], 1, self.num_heads, 1)
        if self.alpha_dropout is not None:
            alpha = self.alpha_dropout(alpha)

        attn = x_message.reshape(
            x_message.shape[0],
            x_message.shape[1],
            self.num_heads,
            self.attn_value_channels,
        )
        attn = attn * alpha
        attn = attn.reshape(
            attn.shape[0], attn.shape[1], self.num_heads * self.attn_value_channels
        )

        # m-primary -> 逆旋转到全 l-primary（SO2 卷积输出已是 m-primary）
        x_message_full = self.align_inv(attn, wigner_inv)

        out = self.scatter(x_message_full, edge_index, num_nodes=x.shape[0])
        out = self.proj(out)
        return out


class FeedForwardNetwork(torch.nn.Module):
    r"""在逐阶通道线性之间执行谱域门或球面非线性。

    $$
     y=L_2\mathcal A(L_1x;x^{(0)}),\qquad
     \mathcal A_{\rm grid}(u)=B\operatorname{MLP}(Au).
    $$

    $x^{(0)}$ 是独立标量或门分支需要的原输入零阶分量。第二式适用于纯网格分支，$A,B$ 分别表示合成与分析。

    use_grid_mlp=True时由use_sep_s2_act决定独立标量替换。use_grid_mlp=False
    且use_gate_act=True时使用门；两者均False时由use_sep_s2_act选择普通或
    独立零阶替换的球面SiLU。独立标量从原输入零阶生成。

    Args:
        sphere_channels (int): 每分辨率输入通道C。
        hidden_channels (int): 隐藏通道H。
        output_channels (int): 输出通道O。
        lmax_list (typing.Sequence[int]): 角阶声明，线性使用max(lmax_list)。
        mmax_list (typing.Sequence[int]): 局部配置元数据，节点非线性使用完整角阶。
        use_gate_act (bool): 有效非网格MLP分支使用纯球面门。
        use_grid_mlp (bool): 投影后执行三层无偏置通道MLP和两次SiLU。
        use_sep_s2_act (bool): 是否用独立标量分支替换零阶输出。
        s2_grid_scale (int): 网格采样比例。
        s2_grid_resolution (int | None): 显式网格分辨率。

    Shape:
        以R=len(lmax_list)、D=(max(lmax_list)+1)^2计，输入(N,D,R*C)，
        输出(N,D,O)。完整模型使用R=1，分辨率通道的组织由调用方声明。
    """

    def __init__(
        self,
        sphere_channels,
        hidden_channels,
        output_channels,
        lmax_list,
        mmax_list,
        use_gate_act=False,
        use_grid_mlp=False,
        use_sep_s2_act=True,
        s2_grid_scale: int = 1,
        s2_grid_resolution: int | None = None,
    ):
        super().__init__()
        self.s2_grid_scale = s2_grid_scale
        self.s2_grid_resolution = s2_grid_resolution
        self.sphere_channels = sphere_channels
        self.hidden_channels = hidden_channels
        self.output_channels = output_channels
        self.lmax_list = list(lmax_list)
        self.mmax_list = list(mmax_list)
        self.num_resolutions = len(self.lmax_list)
        self.sphere_channels_all = self.num_resolutions * self.sphere_channels
        self.use_gate_act = use_gate_act
        self.use_grid_mlp = use_grid_mlp
        self.use_sep_s2_act = use_sep_s2_act
        self.max_lmax = max(self.lmax_list)

        self.so3_linear_1 = SO3_LinearV2(
            self.sphere_channels_all, self.hidden_channels, lmax=self.max_lmax
        )
        if self.use_grid_mlp:
            if self.use_sep_s2_act:
                self.scalar_mlp = nn.Sequential(
                    nn.Linear(
                        self.sphere_channels_all, self.hidden_channels, bias=True
                    ),
                    nn.SiLU(),
                )
            else:
                self.scalar_mlp = None
            self.grid_projection = ToSphericalGrid(
                Irreps(self.max_lmax),
                grid="equiangular",
                projection_scale="e3nn",
                grid_scale=self.s2_grid_scale,
                grid_precision=self.s2_grid_resolution,
            )
            self.grid_mlp = nn.Sequential(
                nn.Linear(self.hidden_channels, self.hidden_channels, bias=False),
                nn.SiLU(),
                nn.Linear(self.hidden_channels, self.hidden_channels, bias=False),
                nn.SiLU(),
                nn.Linear(self.hidden_channels, self.hidden_channels, bias=False),
            )
        else:
            if self.use_gate_act:
                self.gating_linear = torch.nn.Linear(
                    self.sphere_channels_all, self.max_lmax * self.hidden_channels
                )
                self.gate_act = SphericalGate(
                    self.max_lmax, self.max_lmax, self.hidden_channels
                )
            else:
                if self.use_sep_s2_act:
                    self.gating_linear = torch.nn.Linear(
                        self.sphere_channels_all, self.hidden_channels
                    )
                    self.s2_act = make_grid_activation(
                        self.max_lmax,
                        self.max_lmax,
                        separable=True,
                        grid_scale=self.s2_grid_scale,
                        grid_resolution=self.s2_grid_resolution,
                    )
                else:
                    self.gating_linear = None
                    self.s2_act = make_grid_activation(
                        self.max_lmax,
                        self.max_lmax,
                        grid_scale=self.s2_grid_scale,
                        grid_resolution=self.s2_grid_resolution,
                    )
        self.so3_linear_2 = SO3_LinearV2(
            self.hidden_channels, self.output_channels, lmax=self.max_lmax
        )

    def forward(self, input_embedding):
        gating_scalars = None
        if self.use_grid_mlp:
            if self.use_sep_s2_act:
                gating_scalars = self.scalar_mlp(input_embedding.narrow(1, 0, 1))
        else:
            if self.gating_linear is not None:
                gating_scalars = self.gating_linear(input_embedding.narrow(1, 0, 1))

        input_embedding = self.so3_linear_1(input_embedding)

        if self.use_grid_mlp:
            input_embedding_grid = self.grid_projection.to_grid(input_embedding)
            input_embedding_grid = self.grid_mlp(input_embedding_grid)
            input_embedding = self.grid_projection.from_grid(input_embedding_grid)
            if self.use_sep_s2_act:
                input_embedding = torch.cat(
                    (
                        gating_scalars,
                        input_embedding.narrow(1, 1, input_embedding.shape[1] - 1),
                    ),
                    dim=1,
                )
        else:
            if self.use_gate_act:
                input_embedding = self.gate_act(
                    input_embedding,
                    gating_scalars.squeeze(1).unflatten(
                        -1, (self.max_lmax, self.hidden_channels)
                    ),
                )
            else:
                if self.use_sep_s2_act:
                    input_embedding = self.s2_act(
                        input_embedding, scalars=gating_scalars
                    )
                else:
                    input_embedding = self.s2_act(input_embedding)

        return self.so3_linear_2(input_embedding)


class TransBlockV2(torch.nn.Module):
    r"""组合预归一化注意力、前馈、独立随机分支与通道捷径。

    $$
     \begin{aligned}
     u&=x+\operatorname{Drop}_{attn}(\operatorname{GA}(\operatorname{Norm}_1x)),\\
     y&=L_{shortcut}u+\operatorname{Drop}_{ffn}(\operatorname{FFN}(\operatorname{Norm}_2u)).
     \end{aligned}
    $$

    Args:
        sphere_channels (int): 输入节点通道C。
        attn_hidden_channels (int): 第一层注意力卷积隐藏通道。
        num_heads (int): 注意力头数H。
        attn_alpha_channels (int): 每头打分宽度A。
        attn_value_channels (int): 每头值宽度V。
        ffn_hidden_channels (int): 节点前馈隐藏通道。
        output_channels (int): 块输出通道O。
        lmax_list (typing.Sequence[int]): 全局角阶列表，完整网络使用[L]。
        mmax_list (typing.Sequence[int]): 保留频率列表，完整网络使用[M]。
        coefficient_layout (SphericalLayout): 注意力的源副本与局部m_block布局。
        max_num_elements (int): 两端类型表行数。
        edge_channels_list (typing.Sequence[int]): 边标量及径向隐藏宽度。
        use_atom_edge_embedding (bool): 注意力是否拥有两端类型表。
        use_m_share_rad (bool): 是否在旋转前按degree调制。
        use_s2_act_attn (bool): 注意力构造要求False。
        use_attn_renorm (bool): 是否归一化打分通道。
        use_gate_act (bool): 局部门及有效节点分支的门选择。
        use_grid_mlp (bool): 节点前馈网格MLP选择。
        use_sep_s2_act (bool): 是否替换独立零阶标量。
        norm_type (str): degree/higher/all来源统计预设名。
        alpha_drop (float): softmax后注意力失活概率。
        drop_path_rate (float): 两残差分支的逐图随机深度概率。
        proj_drop (float): 两分支的表示共享投影失活概率。
        s2_grid_scale (int): 网格采样比例。
        s2_grid_resolution (int | None): 显式网格分辨率。

    Shape:
        单分辨率x(N,D,C)与类型、边标量/拓扑、batch及显式正/逆旋转生成
        (N,D,O)。num_graphs声明图随机深度的完整图数，C!=O时使用SO3线性shortcut。
    """

    def __init__(
        self,
        sphere_channels,
        attn_hidden_channels,
        num_heads,
        attn_alpha_channels,
        attn_value_channels,
        ffn_hidden_channels,
        output_channels,
        lmax_list,
        mmax_list,
        coefficient_layout: SphericalLayout,
        max_num_elements,
        edge_channels_list,
        use_atom_edge_embedding=True,
        use_m_share_rad=False,
        use_s2_act_attn=False,
        use_attn_renorm=True,
        use_gate_act=False,
        use_grid_mlp=False,
        use_sep_s2_act=True,
        norm_type="rms_norm_sh",
        alpha_drop=0.0,
        drop_path_rate=0.0,
        proj_drop=0.0,
        s2_grid_scale: int = 1,
        s2_grid_resolution: int | None = None,
    ):
        super().__init__()
        self.s2_grid_scale = s2_grid_scale
        self.s2_grid_resolution = s2_grid_resolution
        max_lmax = max(lmax_list)
        self.norm_1 = get_normalization_layer(
            norm_type, lmax=max_lmax, num_channels=sphere_channels
        )
        self.ga = SO2EquivariantGraphAttention(
            sphere_channels=sphere_channels,
            hidden_channels=attn_hidden_channels,
            num_heads=num_heads,
            attn_alpha_channels=attn_alpha_channels,
            attn_value_channels=attn_value_channels,
            output_channels=sphere_channels,
            lmax_list=lmax_list,
            mmax_list=mmax_list,
            coefficient_layout=coefficient_layout,
            max_num_elements=max_num_elements,
            edge_channels_list=edge_channels_list,
            use_atom_edge_embedding=use_atom_edge_embedding,
            use_m_share_rad=use_m_share_rad,
            use_s2_act_attn=use_s2_act_attn,
            use_attn_renorm=use_attn_renorm,
            use_gate_act=use_gate_act,
            use_sep_s2_act=use_sep_s2_act,
            alpha_drop=alpha_drop,
            s2_grid_scale=s2_grid_scale,
            s2_grid_resolution=s2_grid_resolution,
        )
        self.drop_path = GraphDropPath(drop_path_rate) if drop_path_rate > 0.0 else None
        dropout_layout = SphericalLayout(max_lmax, max_lmax) if proj_drop > 0.0 else None
        self.proj_drop = (
            spherical_dropout(
                dropout_layout,
                sphere_channels,
                proj_drop,
                sharing="all",
            )
            if dropout_layout is not None
            else None
        )
        self.norm_2 = get_normalization_layer(
            norm_type, lmax=max_lmax, num_channels=sphere_channels
        )
        self.ffn_proj_drop = (
            spherical_dropout(
                dropout_layout,
                output_channels,
                proj_drop,
                sharing="all",
            )
            if dropout_layout is not None
            else None
        )
        self.ffn = FeedForwardNetwork(
            sphere_channels=sphere_channels,
            hidden_channels=ffn_hidden_channels,
            output_channels=output_channels,
            lmax_list=lmax_list,
            mmax_list=mmax_list,
            use_gate_act=use_gate_act,
            use_grid_mlp=use_grid_mlp,
            use_sep_s2_act=use_sep_s2_act,
            s2_grid_scale=s2_grid_scale,
            s2_grid_resolution=s2_grid_resolution,
        )
        if sphere_channels != output_channels:
            self.ffn_shortcut = SO3_LinearV2(
                sphere_channels, output_channels, lmax=max_lmax
            )
        else:
            self.ffn_shortcut = None

    def forward(
        self,
        x,
        atomic_numbers,
        edge_distance,
        edge_index,
        batch,
        wigner,
        wigner_inv,
        *,
        num_graphs=None,
    ):
        x_res = x
        x = self.norm_1(x)
        x = self.ga(
            x,
            atomic_numbers,
            edge_distance,
            edge_index,
            wigner=wigner,
            wigner_inv=wigner_inv,
        )
        if self.drop_path is not None:
            x = self.drop_path(x, batch, num_graphs)
        if self.proj_drop is not None:
            x = self.proj_drop(x)
        x = x + x_res

        x_res = x
        x = self.norm_2(x)
        x = self.ffn(x)
        if self.drop_path is not None:
            x = self.drop_path(x, batch, num_graphs)
        if self.ffn_proj_drop is not None:
            x = self.ffn_proj_drop(x)
        if self.ffn_shortcut is not None:
            x_res = self.ffn_shortcut(x_res)
        return x + x_res
