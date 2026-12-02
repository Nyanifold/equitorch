r"""EquiformerV3 的径向端点合并、局部注意力、球面前馈与双残差。

本次前向的正/逆旋转显式传入，局部系数使用m_block，全局节点使用l_major，
共享计划连接系数布局、径向门和逐头归约。
"""

from __future__ import annotations

from ....irreps import Irreps, ChanneledIrreps
from ....data.species import validate_atomic_numbers

import copy
import math

import torch
import torch.nn as nn

from .activation import (
    add_dropout,
    check_activation_name,
    get_activation,
    has_scalars,
    prepare_activation_forward_param,
)
from .layer_norm import get_normalization_layer
from ...feature_normalization import ScalarNorm
from ...scalar_network import ScalarLayerNorm
from ....core._indexing import gather_axis
from ...execution import checkpoint_call
from ...gating import spherical_tensor_gate
from .radial_function import RadialFunction
from .so2_ops import SO2Linear
from .so3 import SO3_Linear
from ....core.scatter import ScatterSoftmax
from ...regularization import GraphDropPath, spherical_dropout
from ....irreps import SphericalLayout
from ....core.scatter import ScatterSum
from ....core.o2_o3 import SO3ToSO2Aligned, SO2AlignedToSO3
from ....core.spherical_grid import ToSphericalGrid
from ...scalars import SmoothLeakyReLU, LinearSwiGLU, LinearPairProduct
from ...scalar_network import ScalarGatedProduct


class EquivariantGraphAttention(nn.Module):
    r"""以径向端点合并和局部球面激活生成带包络的逐头注意力。

    $$
     \begin{aligned}
     q_{eh}&=d_{exp}[c_e\exp(z_{eh}-m_{ih})],\\
     \alpha_{eh}&=q_{eh}/(\sum_{e':t(e')=i}q_{e'h}+\epsilon),\\
     y_i&=L_{proj}\sum_{e:t(e)=i}D_e^{-1}[d_{weight}(c_e\alpha_e)\odot v_e].
     \end{aligned}
    $$

    z包含打分及softcap，稳定化最大值分离梯度。径向参数化决定门在全局degree
    或局部频率空间应用，use_add_merge分别调制两端再相加，局部值/标量生产者
    按激活的通道二分要求构造。

    Args:
        num_in_channels (int): 输入独立通道C_in。
        num_hidden_channels (int): 隐藏独立通道H_hidden。
        num_heads (int): 注意力头数H。
        attn_alpha_channels (int): 每头不变打分宽度A。
        attn_value_channels (int): 每头值通道V。
        num_out_channels (int): 输出独立通道C_out。
        lmax (int): 全局最高角动量L。
        mmax (int): 保留局部频率M。
        grid_resolution_list (tuple[int, int] | int | None): 激活网格分辨率；全局网格MLP分支使用二元组或None。
        max_num_elements (int): 原子序数嵌入表行数。
        edge_channels_list (typing.Sequence[int] | None): 边标量输入及径向隐藏宽度。
        use_atom_edge_embedding (bool): 是否拼接两端原子序数嵌入。
        activation (str): 有效门/球面激活名，_mem配置共享重计算。
        use_attn_renorm (bool): 独立注意力是否归一化打分通道，父块可按RMS预设配置实际归一化。
        use_add_merge (bool): 是否将两端各自径向调制后相加，要求degree参数化。
        use_rad_l_parametrization (bool): True按全局degree门控后对齐，False按局部频率门控。
        softcap (float | None): 对logits施加可选tanh软上限。
        eps (float): 最大值平移后softmax分母加性epsilon。
        alpha_drop (float): 点积之前的标量dropout；非零配置使用SiLU，零配置使用SmoothLeakyReLU。
        attn_mask_rate (float): 分母归约之前的加权指数dropout概率。
        attn_weights_drop (float): 归一化后注意力权重dropout概率。
        value_drop (float): 局部标量/门/网格值分支的dropout概率。

    Shape:
        x(N,D,C_in)、两端原子序数各(E,)、径向标量(E,I)、边表(2,E)、正/逆旋转
        (E,DM,D)/(E,D,DM)及可选包络(E,1)，生成(N,D,C_out)。值为(E,DM,H,V)。
    """

    def __init__(
        self,
        num_in_channels,
        num_hidden_channels,
        num_heads,
        attn_alpha_channels,
        attn_value_channels,
        num_out_channels,
        lmax,
        mmax,
        grid_resolution_list=None,
        max_num_elements=128,
        edge_channels_list=None,
        use_atom_edge_embedding=True,
        activation="sep_s2",
        use_attn_renorm=True,
        use_add_merge=False,
        use_rad_l_parametrization=True,
        softcap=None,
        eps=1e-16,
        alpha_drop=0.0,
        attn_mask_rate=0.0,
        attn_weights_drop=0.0,
        value_drop=0.0,
    ):
        super().__init__()
        assert not (use_add_merge and not use_rad_l_parametrization), (
            "use_add_merge=True 必须搭配 use_rad_l_parametrization=True"
        )
        check_activation_name(activation)

        self.num_in_channels = num_in_channels
        self.num_hidden_channels = num_hidden_channels
        self.num_heads = num_heads
        self.attn_alpha_channels = attn_alpha_channels
        self.attn_value_channels = attn_value_channels
        self.num_out_channels = num_out_channels
        self.lmax = lmax
        self.mmax = mmax
        self.grid_resolution_list = grid_resolution_list
        self.activation = activation
        self.use_attn_renorm = use_attn_renorm
        self.use_add_merge = use_add_merge
        self.use_rad_l_parametrization = use_rad_l_parametrization
        self.softcap = softcap
        self.eps = eps

        # SwiGLU / Square 激活通道数减半：so2_linear_1 输出通道翻倍，
        # 激活后再减半，与参考实现一致。
        self.use_swiglu = ("swiglu" in self.activation) or ("square" in self.activation)
        if self.use_swiglu:
            self.num_hidden_channels = self.num_hidden_channels * 2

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

        # 截断 Wigner-D 的对齐原语（与 EqV2 相同）
        ir = Irreps(self.lmax)
        self.align = SO3ToSO2Aligned(
            ChanneledIrreps(
                ir,
                self.num_in_channels
                if self.use_add_merge
                else 2 * self.num_in_channels,
            ),
            self.mmax,
        )
        self.align_inv = SO2AlignedToSO3(
            ChanneledIrreps(ir, self.num_heads * self.attn_value_channels), self.mmax
        )

        # 径向函数：按 use_rad_l_parametrization 选择展开方式。
        if not self.use_add_merge:
            if self.use_rad_l_parametrization:
                self.edge_channels_list.append(
                    self.num_in_channels * (self.lmax + 1) * 2
                )
                self.rad_func = RadialFunction(
                    self.edge_channels_list,
                    lmax=self.lmax,
                    mmax=self.lmax,
                    use_rad_l_parametrization=True,
                    use_expand=False,
                )
            else:
                num_rad_out_channels = 0
                for m in range(self.mmax + 1):
                    num_rad_out_channels += self.lmax + 1 - m
                num_rad_out_channels = num_rad_out_channels * self.num_in_channels * 2
                self.edge_channels_list.append(num_rad_out_channels)
                self.rad_func = RadialFunction(
                    self.edge_channels_list,
                    lmax=self.lmax,
                    mmax=self.mmax,
                    use_rad_l_parametrization=False,
                    use_expand=False,
                )
        else:
            self.edge_channels_list.append(self.num_in_channels * (self.lmax + 1) * 2)
            self.rad_func = RadialFunction(
                self.edge_channels_list,
                lmax=self.lmax,
                mmax=self.lmax,
                use_rad_l_parametrization=True,
                use_expand=False,
            )
            self.rad_func.net[-1].weight.data.mul_(1.0 / math.sqrt(2.0))

        self.radial_gate = spherical_tensor_gate(
            self.lmax,
            self.lmax if self.use_rad_l_parametrization else self.mmax,
            self.num_in_channels if self.use_add_merge else 2 * self.num_in_channels,
            order="l_major" if self.use_rad_l_parametrization else "m_block",
        )

        # m0 extra 通道切分（顺序必须与参考 split 一致）
        extra_m0_out_channels = self.num_heads * self.attn_alpha_channels
        self.split_m0_channels_list = [extra_m0_out_channels]
        if has_scalars(self.activation):
            if "sep-merge_gates2_swiglu" in self.activation:
                temp = self.num_hidden_channels + (self.num_hidden_channels // 2)
            elif "sep" in self.activation:
                temp = self.num_hidden_channels
            elif "gate" in self.activation:
                temp = self.lmax * self.num_hidden_channels
            else:
                raise ValueError(self.activation)
            extra_m0_out_channels = extra_m0_out_channels + temp
            self.split_m0_channels_list.append(temp)

        self.so2_linear_1 = SO2Linear(
            (self.num_in_channels if self.use_add_merge else 2 * self.num_in_channels),
            self.num_hidden_channels,
            self.lmax,
            self.mmax,
            extra_m0_out_channels=extra_m0_out_channels,
        )

        self.alpha_norm = (
            ScalarLayerNorm(self.attn_alpha_channels)
            if self.use_attn_renorm
            else nn.Identity()
        )
        self.alpha_act = nn.SiLU() if alpha_drop != 0.0 else SmoothLeakyReLU()
        self.alpha_dropout = (
            nn.Dropout(alpha_drop) if alpha_drop != 0.0 else nn.Identity()
        )
        self.alpha_dot = nn.Parameter(
            torch.randn(self.num_heads, self.attn_alpha_channels)
        )
        std = 1.0 / math.sqrt(self.attn_alpha_channels)
        nn.init.uniform_(self.alpha_dot, -std, std)

        self.attn_softmax = ScatterSoftmax(
            epsilon_mode="add",
            detach_max=True,
            epsilon=self.eps,
            exp_dropout=attn_mask_rate,
            softcap=self.softcap,
        )
        self.attn_weights_dropout = (
            nn.Dropout(attn_weights_drop) if attn_weights_drop != 0.0 else nn.Identity()
        )

        self.act = get_activation(
            act_name=self.activation,
            lmax=self.lmax,
            num_channels=self.num_hidden_channels // (2 if self.use_swiglu else 1),
            mmax=self.mmax,
            grid_resolution_list=self.grid_resolution_list,
            use_m_primary=True,
        )
        if value_drop != 0.0:
            self.act = add_dropout(self.act, value_drop)

        self.so2_linear_2 = SO2Linear(
            (
                self.num_hidden_channels
                if not self.use_swiglu
                else self.num_hidden_channels // 2
            ),
            self.num_heads * self.attn_value_channels,
            self.lmax,
            self.mmax,
            extra_m0_out_channels=None,
        )
        if "-merge" in self.activation:
            # merge 激活把两个 type-0 向量相加；对 so2_linear_2 的 l=0
            # 输入权重（fc_m0 的前 num_in_channels 列）做 1/sqrt(2) 缩放。
            temp = self.so2_linear_2.num_in_channels
            self.so2_linear_2.fc_m0.weight.data[:, 0:temp].mul_(1.0 / math.sqrt(2.0))

        self.proj = SO3_Linear(
            self.num_heads * self.attn_value_channels,
            self.num_out_channels,
            lmax=self.lmax,
        )

    def forward(
        self,
        x,
        source_atomic_numbers,
        target_atomic_numbers,
        edge_distance,
        edge_index,
        wigner,
        wigner_inv,
        edge_envelope_weight=None,
    ):
        r"""按本次图的显式连续几何及端点类型计算注意力。

        Args:
            x (torch.Tensor): 全局节点(N,D,C_in)。
            source_atomic_numbers (torch.Tensor): 源端原子序数(E,)。
            target_atomic_numbers (torch.Tensor): 目标端原子序数(E,)，两端均与边行对应。
            edge_distance (torch.Tensor): 不变径向特征(E,I)。
            edge_index (torch.Tensor): 源/目标节点索引(2,E)。
            wigner (torch.Tensor): 正向矩形表示矩阵(E,DM,D)。
            wigner_inv (torch.Tensor): 逆向表示矩阵(E,D,DM)。
            edge_envelope_weight (torch.Tensor | None): 标量包络(E,1)。

        Returns:
            torch.Tensor: 全局节点输出(N,D,C_out)。
        """
        num_nodes = x.shape[0]

        if self.use_atom_edge_embedding:
            source_atomic_numbers = validate_atomic_numbers(
                source_atomic_numbers,
                num_embeddings=self.source_embedding.num_embeddings,
            )
            target_atomic_numbers = validate_atomic_numbers(
                target_atomic_numbers,
                num_embeddings=self.target_embedding.num_embeddings,
            )
            if (
                edge_distance.ndim != 2
                or not edge_distance.is_floating_point()
                or source_atomic_numbers.shape != (edge_distance.shape[0],)
                or target_atomic_numbers.shape != (edge_distance.shape[0],)
                or edge_index.shape != (2, edge_distance.shape[0])
                or source_atomic_numbers.device != edge_distance.device
                or target_atomic_numbers.device != edge_distance.device
            ):
                raise ValueError("Attention endpoint labels and radial features require E rows on one device")
            source_embedding = self.source_embedding(source_atomic_numbers)
            target_embedding = self.target_embedding(target_atomic_numbers)
            x_edge = torch.cat(
                (edge_distance, source_embedding, target_embedding), dim=1
            )
        else:
            x_edge = edge_distance

        x_edge_weight = self.rad_func(x_edge)
        x_edge_weight = x_edge_weight.reshape(
            x_edge.shape[0], self.radial_gate.num_gates, 2 * self.num_in_channels
        )

        x_source = gather_axis(x, edge_index[0], dim=0)
        x_target = gather_axis(x, edge_index[1], dim=0)

        if not self.use_add_merge:
            x_message = torch.cat((x_source, x_target), dim=2)
            if self.use_rad_l_parametrization:
                # l 参数化：先乘权重（全 l-primary），再旋转+截断到 m-primary。
                x_message = self.radial_gate(x_message, x_edge_weight)
                x_message = self.align(x_message, wigner)
            else:
                # m 参数化：先旋转+截断到 m-primary，再乘 m-primary 权重。
                x_message = self.align(x_message, wigner)
                x_message = self.radial_gate(x_message, x_edge_weight)
        else:
            # add merge：source/target 分别乘权重后相加，再旋转。
            x_edge_weight_source = x_edge_weight.narrow(2, 0, self.num_in_channels)
            x_edge_weight_target = x_edge_weight.narrow(
                2, self.num_in_channels, self.num_in_channels
            )
            x_source = self.radial_gate(x_source, x_edge_weight_source)
            x_target = self.radial_gate(x_target, x_edge_weight_target)
            x_message = x_source + x_target
            x_message = self.align(x_message, wigner)

        x_message, x_m0_extra = self.so2_linear_1(x_message)

        if has_scalars(self.activation):
            x_alpha = x_m0_extra.narrow(1, 0, self.split_m0_channels_list[0])
            x_scalar = x_m0_extra.narrow(
                1, self.split_m0_channels_list[0], self.split_m0_channels_list[1]
            )
        else:
            x_alpha = x_m0_extra
            x_scalar = None
        if self.activation == "gate":
            x_scalar = x_scalar.unflatten(-1, (self.lmax, self.num_hidden_channels))
        if self.activation != "gate" and has_scalars(self.activation):
            x_scalar = x_scalar.unsqueeze(-2)
        act_input = prepare_activation_forward_param(
            act_name=self.activation, inputs=x_message, scalars=x_scalar
        )
        x_message = self.act(**act_input)

        x_message = self.so2_linear_2(x_message)

        x_alpha = x_alpha.reshape(-1, self.num_heads, self.attn_alpha_channels)
        x_alpha = self.alpha_norm(x_alpha)
        x_alpha = self.alpha_act(x_alpha)
        x_alpha = self.alpha_dropout(x_alpha)
        alpha = torch.einsum("bik,ik->bi", x_alpha, self.alpha_dot)

        alpha = self.attn_softmax(
            alpha, edge_index[1], num_nodes=num_nodes, weights=edge_envelope_weight
        )
        if edge_envelope_weight is not None:
            alpha = alpha * edge_envelope_weight
        alpha = alpha.reshape(alpha.shape[0], 1, self.num_heads, 1)
        alpha = self.attn_weights_dropout(alpha)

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

        # m-primary -> 逆旋转回全 l-primary，再做邻居 sum 聚合。
        x_message_full = self.align_inv(attn, wigner_inv)
        out = ScatterSum()(x_message_full, edge_index[1], num_nodes=num_nodes)
        out = self.proj(out)
        return out


class FeedForwardNetwork(nn.Module):
    r"""在逐阶线性之间组合全局球面激活与可选标量网格网络。

    $$
     y=L_2\mathcal A(L_1x;x^{(0)}),\qquad\mathcal A_{\rm grid}(u)=B\operatorname{MLP}(Au).
    $$

    $x^{(0)}$ 是独立标量或门分支需要的原输入零阶分量。第二式适用于纯网格分支，$A,B$ 分别表示合成与分析。

    网格MLP分支按激活选择SiLU/SwiGLU/PairProduct/ScalarGatedProduct，sep
    生成独立标量，-merge将其与网格零阶相加，其余sep执行替换。非网格MLP分支
    支持gate、s2、sep_s2、sep-merge_gates2_swiglu。_mem选择实际重计算位置。

    Args:
        num_in_channels (int): 输入独立通道C_in。
        num_hidden_channels (int): 隐藏独立通道H_hidden。
        num_out_channels (int): 输出独立通道C_out。
        lmax (int): 全局最高角动量L。
        mmax (int): 保留局部频率M。
        grid_resolution_list (tuple[int, int] | int | None): 激活网格分辨率；全局网格MLP分支使用二元组或None。
        activation (str): 有效门/球面激活名，_mem配置共享重计算。
        use_grid_mlp (bool): 是否在完整球面网格上执行隐藏标量网络。
        dropout (float): 隐藏标量/网格分支dropout概率。

    Shape:
        输入(N,(L+1)^2,C_in)，输出(N,(L+1)^2,C_out)。网格MLP采样使用二元组或None。
    """

    def __init__(
        self,
        num_in_channels,
        num_hidden_channels,
        num_out_channels,
        lmax,
        mmax,
        grid_resolution_list=None,
        activation="sep_s2",
        use_grid_mlp=True,
        dropout=0.0,
    ):
        super().__init__()
        check_activation_name(activation)
        self.num_in_channels = num_in_channels
        self.num_hidden_channels = num_hidden_channels
        self.num_out_channels = num_out_channels
        self.lmax = lmax
        self.mmax = mmax
        self.grid_resolution_list = grid_resolution_list
        self.activation = activation
        self.use_grid_mlp = use_grid_mlp
        self.grid_checkpoint = use_grid_mlp and activation.endswith("_mem")

        if self.use_grid_mlp:
            assert "s2" in self.activation

        self.so3_linear_1 = SO3_Linear(
            self.num_in_channels, self.num_hidden_channels, lmax=self.lmax
        )

        if self.use_grid_mlp:
            # 标量路径
            self.scalar_mlp = None
            if "sep" in self.activation:
                if "swiglu" in self.activation:
                    self.scalar_mlp = nn.Sequential(
                        LinearSwiGLU(self.num_in_channels, self.num_hidden_channels),
                        (nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()),
                    )
                elif "square" in self.activation:
                    self.scalar_mlp = nn.Sequential(
                        LinearPairProduct(
                            self.num_in_channels, self.num_hidden_channels
                        ),
                        (nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()),
                    )
                else:
                    self.scalar_mlp = nn.Sequential(
                        nn.Linear(self.num_in_channels, self.num_hidden_channels),
                        nn.SiLU(),
                        (nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()),
                    )

            precision = (
                None
                if grid_resolution_list is None
                else (int(grid_resolution_list[0]), int(grid_resolution_list[1]))
            )
            ir = Irreps(self.lmax)
            # FFN 网格路径使用 full lmax（参考 SO3Grid(lmax, mmax=lmax)）
            self.grid_projection = ToSphericalGrid(
                ir,
                grid="equiangular",
                mmax=self.lmax,
                grid_precision=precision,
                projection_scale="e3nn",
            )

            if "swiglu" in self.activation:
                if "gates2" not in self.activation:
                    self.grid_mlp = nn.Sequential(
                        LinearSwiGLU(
                            self.num_hidden_channels,
                            self.num_hidden_channels,
                            bias=False,
                        ),
                        (nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()),
                        nn.Linear(
                            self.num_hidden_channels,
                            self.num_hidden_channels,
                            bias=False,
                        ),
                    )
                else:
                    self.grid_mlp = ScalarGatedProduct(
                        self.num_in_channels, self.num_hidden_channels, dropout=dropout
                    )
            elif "square" in self.activation:
                self.grid_mlp = nn.Sequential(
                    LinearPairProduct(
                        self.num_hidden_channels, self.num_hidden_channels, bias=False
                    ),
                    (nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()),
                    nn.Linear(
                        self.num_hidden_channels, self.num_hidden_channels, bias=False
                    ),
                )
            else:
                self.grid_mlp = nn.Sequential(
                    nn.Linear(
                        self.num_hidden_channels, self.num_hidden_channels, bias=False
                    ),
                    nn.SiLU(),
                    (nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()),
                    nn.Linear(
                        self.num_hidden_channels, self.num_hidden_channels, bias=False
                    ),
                    nn.SiLU(),
                    (nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()),
                    nn.Linear(
                        self.num_hidden_channels, self.num_hidden_channels, bias=False
                    ),
                )
        else:
            assert self.activation in [
                "gate",
                "s2",
                "sep_s2",
                "sep-merge_gates2_swiglu",
            ]
            if self.activation == "gate":
                self.gating_linear = nn.Linear(
                    self.num_in_channels, self.lmax * self.num_hidden_channels
                )
            elif self.activation == "sep_s2":
                self.gating_linear = nn.Linear(
                    self.num_in_channels, self.num_hidden_channels
                )
            elif self.activation == "sep-merge_gates2_swiglu":
                self.so3_linear_1 = SO3_Linear(
                    self.num_in_channels, 2 * self.num_hidden_channels, lmax=self.lmax
                )
                self.gating_linear = nn.Linear(
                    self.num_in_channels,
                    2 * self.num_hidden_channels + self.num_hidden_channels,
                )
            else:
                self.gating_linear = None

            # FFN 激活消费全 l-primary，因此 mmax 必须取 lmax。
            self.act = get_activation(
                act_name=self.activation,
                lmax=self.lmax,
                num_channels=self.num_hidden_channels,
                mmax=self.lmax,
                grid_resolution_list=self.grid_resolution_list,
                use_m_primary=False,
            )
            if dropout != 0.0:
                self.act = add_dropout(self.act, dropout)

        self.so3_linear_2 = SO3_Linear(
            self.num_hidden_channels, self.num_out_channels, lmax=self.lmax
        )
        if "-merge" in self.activation:
            # merge 激活两个 type-0 向量相加；对 so3_linear_2 的 l=0 块
            # 权重（PerIrrepLinear 扁平权重第一段）做 1/sqrt(2) 缩放。
            numel_l0 = self.num_out_channels * self.num_hidden_channels
            self.so3_linear_2.linear.weights.data[0:numel_l0].mul_(1.0 / math.sqrt(2.0))

    def forward(self, inputs):
        gating_scalars = None
        if self.use_grid_mlp:
            if self.scalar_mlp is not None:
                gating_scalars = self.scalar_mlp(inputs.narrow(1, 0, 1))
        else:
            if self.gating_linear is not None:
                gating_scalars = self.gating_linear(inputs.narrow(1, 0, 1))

        outputs = self.so3_linear_1(inputs)

        if self.use_grid_mlp:
            output_grid = self.grid_projection.to_grid(outputs)
            args = (
                (output_grid, inputs.narrow(1, 0, 1))
                if "gates2" in self.activation
                else (output_grid,)
            )
            output_grid = (
                checkpoint_call(self.grid_mlp, *args)
                if self.grid_checkpoint
                else self.grid_mlp(*args)
            )
            outputs = self.grid_projection.from_grid(output_grid)

            if self.scalar_mlp is not None:
                if "-merge" not in self.activation:
                    outputs = torch.cat(
                        (gating_scalars, outputs.narrow(1, 1, outputs.shape[1] - 1)),
                        dim=1,
                    )
                else:
                    outputs[:, 0:1, :] = outputs.narrow(1, 0, 1) + gating_scalars
        else:
            if self.activation == "gate":
                gating_scalars = gating_scalars.squeeze(1).unflatten(
                    -1, (self.lmax, self.num_hidden_channels)
                )
            act_input = prepare_activation_forward_param(
                act_name=self.activation, inputs=outputs, scalars=gating_scalars
            )
            outputs = self.act(**act_input)

        return self.so3_linear_2(outputs)


class TransBlockV3(nn.Module):
    r"""组合预归一化注意力/前馈与逐图、逐degree残差正则。

    $$
     \begin{aligned}
     u&=x+\operatorname{Drop}_{attn}(\operatorname{GA}(\operatorname{Norm}_1x)),\\
     y&=L_{shortcut}u+\operatorname{Drop}_{ffn}(\operatorname{FFN}(\operatorname{Norm}_2u)).
     \end{aligned}
    $$

    RMS来源预设配置FP32打分ScalarNorm，输入/输出通道不同时采用逐阶线性捷径。

    Args:
        num_in_channels (int): 输入独立通道C_in。
        attn_hidden_channels (int): 局部注意力的隐藏通道。
        num_heads (int): 注意力头数H。
        attn_alpha_channels (int): 每头不变打分宽度A。
        attn_value_channels (int): 每头值通道V。
        ffn_hidden_channels (int): 全局前馈隐藏通道。
        num_out_channels (int): 输出独立通道C_out。
        lmax (int): 全局最高角动量L。
        mmax (int): 保留局部频率M。
        attn_grid_resolution_list (tuple[int, int] | int | None): 局部注意力激活采样配置。
        ffn_grid_resolution_list (tuple[int, int] | None): 全局网格MLP纬向/经向采样配置。
        max_num_elements (int): 原子序数嵌入表行数。
        edge_channels_list (typing.Sequence[int] | None): 边标量输入及径向隐藏宽度。
        use_atom_edge_embedding (bool): 是否拼接两端原子序数嵌入。
        attn_activation (str): 局部激活配置名，生产者按通道二分与额外零频要求配置。
        use_attn_renorm (bool): 独立注意力是否归一化打分通道，父块可按RMS预设配置实际归一化。
        use_add_merge (bool): 是否将两端各自径向调制后相加，要求degree参数化。
        use_rad_l_parametrization (bool): True按全局degree门控后对齐，False按局部频率门控。
        softcap (float | None): 对logits施加可选tanh软上限。
        attn_eps (float): 最大值平移后softmax分母加性epsilon。
        ffn_activation (str): 节点前馈激活配置名。
        use_grid_mlp (bool): 是否在完整球面网格上执行隐藏标量网络。
        norm_type (str): 来源球面统计预设名，RMS配置同时选择打分统计。
        alpha_drop (float): 点积之前的标量dropout；非零配置使用SiLU，零配置使用SmoothLeakyReLU。
        attn_mask_rate (float): 分母归约之前的加权指数dropout概率。
        attn_weights_drop (float): 归一化后注意力权重dropout概率。
        value_drop (float): 局部标量/门/网格值分支的dropout概率。
        drop_path_rate (float): 逐图残差随机深度概率。
        proj_drop (float): 按degree共享表示分量的投影dropout概率。
        ffn_drop (float): 节点前馈隐藏标量/网格dropout概率。

    Shape:
        节点(N,D,C_in)、端点类型各(E,)、径向(E,I)、边表(2,E)、正/逆旋转和
        包络/图归属生成(N,D,C_out)，num_graphs声明完整图域。
    """

    def __init__(
        self,
        num_in_channels,
        attn_hidden_channels,
        num_heads,
        attn_alpha_channels,
        attn_value_channels,
        ffn_hidden_channels,
        num_out_channels,
        lmax,
        mmax,
        attn_grid_resolution_list=None,
        ffn_grid_resolution_list=None,
        max_num_elements=128,
        edge_channels_list=None,
        use_atom_edge_embedding=True,
        attn_activation="sep_s2",
        use_attn_renorm=True,
        use_add_merge=False,
        use_rad_l_parametrization=True,
        softcap=None,
        attn_eps=1e-16,
        ffn_activation="sep_s2",
        use_grid_mlp=False,
        norm_type="sep_layer_norm",
        alpha_drop=0.0,
        attn_mask_rate=0.0,
        attn_weights_drop=0.0,
        value_drop=0.0,
        drop_path_rate=0.0,
        proj_drop=0.0,
        ffn_drop=0.0,
    ):
        super().__init__()
        self.norm_1 = get_normalization_layer(
            norm_type, lmax=lmax, num_channels=num_in_channels
        )

        self.ga = EquivariantGraphAttention(
            num_in_channels=num_in_channels,
            num_hidden_channels=attn_hidden_channels,
            num_heads=num_heads,
            attn_alpha_channels=attn_alpha_channels,
            attn_value_channels=attn_value_channels,
            num_out_channels=num_in_channels,
            lmax=lmax,
            mmax=mmax,
            grid_resolution_list=attn_grid_resolution_list,
            max_num_elements=max_num_elements,
            edge_channels_list=edge_channels_list,
            use_atom_edge_embedding=use_atom_edge_embedding,
            activation=attn_activation,
            use_attn_renorm=use_attn_renorm,
            use_add_merge=use_add_merge,
            use_rad_l_parametrization=use_rad_l_parametrization,
            softcap=softcap,
            eps=attn_eps,
            alpha_drop=alpha_drop,
            attn_mask_rate=attn_mask_rate,
            attn_weights_drop=attn_weights_drop,
            value_drop=value_drop,
        )
        if "rms_norm" in norm_type:
            self.ga.alpha_norm = ScalarNorm(
                attn_alpha_channels,
                compute_dtype=torch.float32,
                cast_before_affine=True,
            )

        self.drop_path = GraphDropPath(drop_path_rate) if drop_path_rate > 0.0 else None
        dropout_layout = SphericalLayout(lmax, lmax) if proj_drop > 0.0 else None
        self.proj_drop = (
            spherical_dropout(
                dropout_layout,
                num_in_channels,
                proj_drop,
                sharing="degree",
            )
            if dropout_layout is not None
            else None
        )

        self.norm_2 = get_normalization_layer(
            norm_type, lmax=lmax, num_channels=num_in_channels
        )
        self.ffn_proj_drop = (
            spherical_dropout(
                dropout_layout,
                num_out_channels,
                proj_drop,
                sharing="degree",
            )
            if dropout_layout is not None
            else None
        )

        self.ffn = FeedForwardNetwork(
            num_in_channels=num_in_channels,
            num_hidden_channels=ffn_hidden_channels,
            num_out_channels=num_out_channels,
            lmax=lmax,
            mmax=mmax,
            grid_resolution_list=ffn_grid_resolution_list,
            activation=ffn_activation,
            use_grid_mlp=use_grid_mlp,
            dropout=ffn_drop,
        )

        if num_in_channels != num_out_channels:
            self.ffn_shortcut = SO3_Linear(num_in_channels, num_out_channels, lmax=lmax)
        else:
            self.ffn_shortcut = None

    def forward(
        self,
        x,
        source_atomic_numbers,
        target_atomic_numbers,
        edge_distance,
        edge_index,
        wigner,
        wigner_inv,
        edge_envelope_weight=None,
        batch=None,
        num_graphs=None,
    ):
        x_res = x
        outputs = self.norm_1(x)
        outputs = self.ga(
            outputs,
            source_atomic_numbers,
            target_atomic_numbers,
            edge_distance,
            edge_index,
            wigner=wigner,
            wigner_inv=wigner_inv,
            edge_envelope_weight=edge_envelope_weight,
        )
        if self.drop_path is not None:
            outputs = self.drop_path(outputs, batch, num_graphs)
        if self.proj_drop is not None:
            outputs = self.proj_drop(outputs)
        outputs = outputs + x_res

        x_res = outputs
        outputs = self.norm_2(outputs)
        outputs = self.ffn(outputs)
        if self.drop_path is not None:
            outputs = self.drop_path(outputs, batch, num_graphs)
        if self.ffn_proj_drop is not None:
            outputs = self.ffn_proj_drop(outputs)
        if self.ffn_shortcut is not None:
            x_res = self.ffn_shortcut(x_res)
        return outputs + x_res
