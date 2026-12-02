r"""EquiformerV3 注意力/前馈的单通道四极矩与图均值应力重建。
"""

from __future__ import annotations

from .transformer_block import EquivariantGraphAttention, FeedForwardNetwork
from ....core.scatter import ScatterSum
from ...readouts.tensor_readout import SymmetricTensorReadout


def _mean_per_graph(src, batch, batch_size):
    """按 batch 做 per-graph mean（不依赖 torch_scatter）。"""
    return ScatterSum(normalize="avg_neighbors")(src, batch, num_nodes=batch_size)


class EquivariantGraphAttentionStressHead(EquivariantGraphAttention):
    r"""将GA输出的标量/四极矩按图均值重建对称应力。

    $$
     \sigma_b=\operatorname{Reconstruct}\!\left[
           \frac1{N_b}\sum_{i\in b}P_{l\le2}\operatorname{GA}(x)_i\right].
    $$

    重建读取l=0和l=2，构造要求L>=2和单输出通道，coefficient_basis与输入全局基匹配。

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
        coefficient_basis (str): 对应全局系数的native/cyclic固定张量重建基。

    Shape:
        输入节点(N,(L+1)^2,C_in)及相应父组合输入，按batch/batch_size归约后输出(B,9)。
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
        activation="sep-merge_s2_swiglu",
        use_attn_renorm=True,
        use_add_merge=False,
        use_rad_l_parametrization=True,
        softcap=None,
        eps=0.0,
        alpha_drop=0.0,
        attn_mask_rate=0.0,
        attn_weights_drop=0.0,
        value_drop=0.0,
        coefficient_basis="cyclic",
    ):
        if num_out_channels != 1 or lmax < 2:
            raise ValueError("Stress readout requires one channel and lmax >= 2")
        super().__init__(
            num_in_channels=num_in_channels,
            num_hidden_channels=num_hidden_channels,
            num_heads=num_heads,
            attn_alpha_channels=attn_alpha_channels,
            attn_value_channels=attn_value_channels,
            num_out_channels=num_out_channels,
            lmax=lmax,
            mmax=mmax,
            grid_resolution_list=grid_resolution_list,
            max_num_elements=max_num_elements,
            edge_channels_list=edge_channels_list,
            use_atom_edge_embedding=use_atom_edge_embedding,
            activation=activation,
            use_attn_renorm=use_attn_renorm,
            use_add_merge=use_add_merge,
            use_rad_l_parametrization=use_rad_l_parametrization,
            softcap=softcap,
            eps=eps,
            alpha_drop=alpha_drop,
            attn_mask_rate=attn_mask_rate,
            attn_weights_drop=attn_weights_drop,
            value_drop=value_drop,
        )
        self.tensor_readout = SymmetricTensorReadout(
            coefficient_basis=coefficient_basis, execution="matrix"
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
        batch_size=None,
        batch=None,
    ):
        outputs = super().forward(
            x,
            source_atomic_numbers,
            target_atomic_numbers,
            edge_distance,
            edge_index,
            wigner=wigner,
            wigner_inv=wigner_inv,
            edge_envelope_weight=edge_envelope_weight,
        )
        outputs = outputs.view(outputs.shape[0], (self.lmax + 1) ** 2)
        stress = _mean_per_graph(outputs.narrow(1, 0, 9), batch, batch_size)
        return self.tensor_readout(stress)


class FeedForwardNetworkStressHead(FeedForwardNetwork):
    r"""将FFN输出的标量/四极矩按图均值重建对称应力。

    $$
     \sigma_b=\operatorname{Reconstruct}\!\left[
           \frac1{N_b}\sum_{i\in b}P_{l\le2}\operatorname{FFN}(x)_i\right].
    $$

    重建读取l=0和l=2，构造要求L>=2和单输出通道，coefficient_basis与输入全局基匹配。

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
        coefficient_basis (str): 对应全局系数的native/cyclic固定张量重建基。

    Shape:
        输入节点(N,(L+1)^2,C_in)及相应父组合输入，按batch/batch_size归约后输出(B,9)。
    """

    def __init__(
        self,
        num_in_channels,
        num_hidden_channels,
        num_out_channels,
        lmax,
        mmax,
        grid_resolution_list=None,
        activation="sep-merge_s2_swiglu",
        use_grid_mlp=True,
        dropout=0.0,
        coefficient_basis="cyclic",
    ):
        if num_out_channels != 1 or lmax < 2:
            raise ValueError("Stress readout requires one channel and lmax >= 2")
        super().__init__(
            num_in_channels=num_in_channels,
            num_hidden_channels=num_hidden_channels,
            num_out_channels=num_out_channels,
            lmax=lmax,
            mmax=mmax,
            grid_resolution_list=grid_resolution_list,
            activation=activation,
            use_grid_mlp=use_grid_mlp,
            dropout=dropout,
        )
        self.tensor_readout = SymmetricTensorReadout(
            coefficient_basis=coefficient_basis, execution="matrix"
        )

    def forward(self, x, batch_size, batch):
        outputs = super().forward(x)
        outputs = outputs.view(outputs.shape[0], (self.lmax + 1) ** 2)
        stress = _mean_per_graph(outputs.narrow(1, 0, 9), batch, batch_size)
        return self.tensor_readout(stress)
