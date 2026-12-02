r"""EquiformerV2 单分辨率球面主干与独立能量/直接力头。

来源为 EquiformerV2_OC20，图拓扑及连续几何由调用方显式准备，
节点/边标量、坐标架、注意力残差与物理读出按声明连接。
"""

from __future__ import annotations

from ...conditioning import atomic_edge_features

from typing import Optional

import torch
import torch.nn as nn

from ....data.species import validate_atomic_numbers
from ....data.keys import (
    BATCH_KEY,
    CELL_KEY,
    EDGE_INDEX_KEY,
    EDGE_LENGTH_KEY,
    EDGE_VECTORS_KEY,
    FORCES_KEY,
    PBC_KEY,
    POSITIONS_KEY,
    TOTAL_ENERGY_KEY,
)
from ....core.wigner_d import WignerD
from ....core.o2_o3 import ToEuc
from ...geometry import EdgeFrame
from ....core.scatter import ScatterSum
from ...radial import GaussianSmearing
from collections.abc import Callable
from ...mlp import _resolve_keys
from .input_block import EdgeDegreeEmbedding
from .layer_norm import get_normalization_layer
from ....irreps import Irreps, SphericalLayout
from .transformer_block import (
    FeedForwardNetwork,
    SO2EquivariantGraphAttention,
    TransBlockV2,
)


class EquiformerV2EnergyModel(nn.Module):
    r"""在显式几何上组合球面Transformer、图能量与直接向量头。

    $$
     E_b=\bar N^{-1}\sum_{i\in b}\operatorname{FFN}_E(x_i)_0,\qquad
     F_i=C_{vector}\operatorname{GA}_F(x)_i^{(1)}.
    $$

    字典接口

    - 读取pos(N,3)、atomic_numbers(N,)、edge_index(2,E)、edge_vectors(E,3)、edge_lengths(E,1)、batch(N,)和ptr(B+1,)。
    - 连续几何按输入字段求值，pos提供节点域与存储精度。
    - 原位写total_energy(B,)和forces(N,3)，返回同一工作字典。
    - 所列默认键通过key_mapping解析。

    Args:
        lmax (int): 全局最高阶L，直接力头消费l=1。
        mmax (int): 保留局部频率M。
        sphere_channels (int): 节点独立通道C。
        attn_hidden_channels (int): 第一层局部卷积隐藏通道。
        num_heads (int): 注意力头数H。
        attn_alpha_channels (int): 每头标量打分宽度A。
        attn_value_channels (int): 每头值通道V。
        ffn_hidden_channels (int): 全局前馈隐藏通道。
        num_layers (int): Transformer块数。
        max_num_elements (int): 原子序数嵌入表行数。
        edge_channels (int): 两端类型边嵌入及径向隐藏宽度。
        num_distance_basis (int): 距离展开宽度。
        cutoff (float): 与位置同单位的距离基半径。
        use_atom_edge_embedding (bool): 是否使用两端类型边嵌入。
        share_atom_edge_embedding (bool): 是否由模型共享一次类型边嵌入。
        use_m_share_rad (bool): 是否在旋转前按degree共享径向门。
        use_gate_act (bool): 注意力及有效FFN分支的谱域门选择。
        use_sep_s2_act (bool): 网格分支是否替换独立零阶标量。
        use_grid_mlp (bool): FFN是否使用网格MLP，优先于其门选项。
        drop_path_rate (float): 逐图随机深度概率。
        proj_drop (float): 表示共享的投影随机失活概率。
        norm_type (str): layer_norm、layer_norm_sh或rms_norm_sh。
        avg_num_nodes (float): 报告图能量的固定除数。
        avg_degree (float): 初始边节点增量的固定除数。
        s2_grid_scale (int): 球面采样分辨率比例。
        s2_grid_resolution (int | None): 显式球面采样分辨率。
        frame_policy (str): smooth使用规范全局基和+Z可微架；random_detached以来源+Y中间架经循环变换生成+Z局部表示，采用cyclic全局基并分离旋转梯度。
        key_mapping (dict | None): 输入/输出字段映射。
        distance_expansion_factory (typing.Callable | None): 节点表之后调用的距离模块工厂，返回(E,num_distance_basis)。

    Shape:
        全局节点(N,(L+1)^2,C)，局部消息(E,DM,C_local)，图能量(B,)与物理力(N,3)。
        正/逆表示矩阵分别为(E,DM,D)/(E,D,DM)。

    Note:
        显式edge_vectors/edge_lengths决定几何与输入AD连接，位置或晶胞改变后按当前拓扑重新准备。
    """

    def __init__(
        self,
        lmax: int = 2,
        mmax: int = 1,
        sphere_channels: int = 32,
        attn_hidden_channels: int = 32,
        num_heads: int = 4,
        attn_alpha_channels: int = 8,
        attn_value_channels: int = 8,
        ffn_hidden_channels: int = 64,
        num_layers: int = 2,
        max_num_elements: int = 90,
        edge_channels: int = 32,
        num_distance_basis: int = 32,
        cutoff: float = 5.0,
        use_atom_edge_embedding: bool = True,
        share_atom_edge_embedding: bool = False,
        use_m_share_rad: bool = False,
        use_gate_act: bool = False,
        use_sep_s2_act: bool = True,
        use_grid_mlp: bool = False,
        drop_path_rate: float = 0.0,
        proj_drop: float = 0.0,
        norm_type: str = "rms_norm_sh",
        avg_num_nodes: float = 1.0,
        avg_degree: float = 1.0,
        s2_grid_scale: int = 2,
        s2_grid_resolution: Optional[int] = None,
        frame_policy: str = "smooth",
        key_mapping: Optional[dict[str, str]] = None,
        distance_expansion_factory: Callable[[], nn.Module] | None = None,
    ):
        super().__init__()
        self.lmax = lmax
        self.mmax = mmax
        self.sphere_channels = sphere_channels
        self.cutoff = cutoff
        self.avg_num_nodes = avg_num_nodes
        self.s2_grid_scale = s2_grid_scale
        self.s2_grid_resolution = s2_grid_resolution
        self.frame_policy = frame_policy
        if self.frame_policy not in ("random_detached", "smooth"):
            raise ValueError(
                f"frame_policy must be 'random_detached' or 'smooth', got {frame_policy!r}"
            )
        self._keys = _resolve_keys(
            key_mapping,
            {
                "pos": POSITIONS_KEY,
                "atomic_numbers": "atomic_numbers",
                "edge_index": EDGE_INDEX_KEY,
                "edge_vectors": EDGE_VECTORS_KEY,
                "edge_lengths": EDGE_LENGTH_KEY,
                "batch": BATCH_KEY,
                "ptr": "ptr",
                "cell": CELL_KEY,
                "pbc": PBC_KEY,
                "total_energy": TOTAL_ENERGY_KEY,
                "forces": FORCES_KEY,
            },
        )

        self.max_num_elements = max_num_elements
        self.sphere_embedding = nn.Embedding(max_num_elements, sphere_channels)

        self.distance_expansion = (
            GaussianSmearing(0.0, cutoff, num_distance_basis, 2.0)
            if distance_expansion_factory is None else distance_expansion_factory()
        )

        edge_channels_list = [num_distance_basis, edge_channels, edge_channels]
        if share_atom_edge_embedding and use_atom_edge_embedding:
            self.source_embedding = nn.Embedding(max_num_elements, edge_channels)
            self.target_embedding = nn.Embedding(max_num_elements, edge_channels)
            edge_channels_list[0] = edge_channels_list[0] + 2 * edge_channels
        else:
            self.source_embedding = None
            self.target_embedding = None

        self.irreps = Irreps(lmax)
        # WignerD 表格在构造期只算一次；forward 仅调用 self.wigner_calc(q)
        self.wigner_calc = WignerD(lmax=lmax, irreps=self.irreps)
        if self.frame_policy == "random_detached":
            frame_options = dict(reference="sampled_cartesian", gradient_mode="detached", global_basis="cyclic")
        else:
            frame_options = dict(reference="smooth")
        self.edge_frame = EdgeFrame(self.irreps, mmax, **frame_options)
        self.vector_readout = (
            nn.Identity() if self.frame_policy == "random_detached" else ToEuc("1x1")
        )
        self.coefficient_layout = SphericalLayout(lmax, mmax, order="m_block")

        self.edge_degree_embedding = EdgeDegreeEmbedding(
            sphere_channels=sphere_channels,
            lmax_list=[lmax],
            mmax_list=[mmax],
            coefficient_layout=self.coefficient_layout,
            max_num_elements=max_num_elements,
            edge_channels_list=edge_channels_list,
            use_atom_edge_embedding=(
                use_atom_edge_embedding and not share_atom_edge_embedding
            ),
            rescale_factor=avg_degree,
        )
        self.block_use_atom_edge_embedding = (
            use_atom_edge_embedding and not share_atom_edge_embedding
        )
        self.use_atom_edge_embedding = use_atom_edge_embedding
        self.share_atom_edge_embedding = share_atom_edge_embedding

        self.blocks = nn.ModuleList()
        for _ in range(num_layers):
            self.blocks.append(
                TransBlockV2(
                    sphere_channels=sphere_channels,
                    attn_hidden_channels=attn_hidden_channels,
                    num_heads=num_heads,
                    attn_alpha_channels=attn_alpha_channels,
                    attn_value_channels=attn_value_channels,
                    ffn_hidden_channels=ffn_hidden_channels,
                    output_channels=sphere_channels,
                    lmax_list=[lmax],
                    mmax_list=[mmax],
                    coefficient_layout=self.coefficient_layout,
                    max_num_elements=max_num_elements,
                    edge_channels_list=edge_channels_list,
                    use_atom_edge_embedding=self.block_use_atom_edge_embedding,
                    use_m_share_rad=use_m_share_rad,
                    use_gate_act=use_gate_act,
                    use_grid_mlp=use_grid_mlp,
                    use_sep_s2_act=use_sep_s2_act,
                    norm_type=norm_type,
                    alpha_drop=0.0,
                    drop_path_rate=drop_path_rate,
                    proj_drop=proj_drop,
                    s2_grid_scale=s2_grid_scale,
                    s2_grid_resolution=s2_grid_resolution,
                )
            )

        self.norm = get_normalization_layer(
            norm_type, lmax=lmax, num_channels=sphere_channels
        )
        self.graph_sum = ScatterSum()
        self.energy_block = FeedForwardNetwork(
            sphere_channels=sphere_channels,
            hidden_channels=ffn_hidden_channels,
            output_channels=1,
            lmax_list=[lmax],
            mmax_list=[mmax],
            use_gate_act=use_gate_act,
            use_grid_mlp=use_grid_mlp,
            use_sep_s2_act=use_sep_s2_act,
            s2_grid_scale=s2_grid_scale,
            s2_grid_resolution=s2_grid_resolution,
        )
        self.force_block = SO2EquivariantGraphAttention(
            sphere_channels=sphere_channels,
            hidden_channels=attn_hidden_channels,
            num_heads=num_heads,
            attn_alpha_channels=attn_alpha_channels,
            attn_value_channels=attn_value_channels,
            output_channels=1,
            lmax_list=[lmax],
            mmax_list=[mmax],
            coefficient_layout=self.coefficient_layout,
            max_num_elements=max_num_elements,
            edge_channels_list=edge_channels_list,
            use_atom_edge_embedding=self.block_use_atom_edge_embedding,
            use_m_share_rad=use_m_share_rad,
            use_gate_act=use_gate_act,
            use_sep_s2_act=use_sep_s2_act,
            alpha_drop=0.0,
            s2_grid_scale=s2_grid_scale,
            s2_grid_resolution=s2_grid_resolution,
        )

    def forward(self, data: dict) -> dict:
        pos = data[self._keys["pos"]]
        atomic_numbers = validate_atomic_numbers(
            data[self._keys["atomic_numbers"]], num_embeddings=self.max_num_elements
        )
        edge_index = data[self._keys["edge_index"]].long()
        edge_vectors = data[self._keys["edge_vectors"]]
        edge_lengths = data[self._keys["edge_lengths"]]
        batch = data[self._keys["batch"]]
        num_graphs = data[self._keys["ptr"]].shape[0] - 1

        N = pos.shape[0]
        dtype = pos.dtype
        device = pos.device

        frame_vectors = -edge_vectors if self.frame_policy == "random_detached" else edge_vectors
        wigner, wigner_inv = self.edge_frame(frame_vectors, self.wigner_calc)

        # 节点特征初始化：l=0, m=0 由 sphere_embedding 提供，其余为 0
        x = torch.zeros(
            N, (self.lmax + 1) ** 2, self.sphere_channels, device=device, dtype=dtype
        )
        x[:, 0, :] = self.sphere_embedding(atomic_numbers)

        edge_distance = self.distance_expansion(edge_lengths.squeeze(-1))
        x_edge = self._edge_features_after_expansion(
            edge_distance, edge_index, atomic_numbers
        )

        edge_degree = self.edge_degree_embedding(
            atomic_numbers, x_edge, edge_index, wigner_inv
        )
        x = x + edge_degree

        for block in self.blocks:
            x = block(
                x,
                atomic_numbers,
                x_edge,
                edge_index,
                batch,
                wigner=wigner,
                wigner_inv=wigner_inv,
                num_graphs=num_graphs,
            )

        x = self.norm(x)

        # 能量头：l=0 标量输出，按图聚合，再除以 avg_num_nodes
        node_energy = self.energy_block(x)
        node_energy = node_energy[:, 0:1, :]
        energy = self.graph_sum(node_energy[:, 0, 0], batch, num_graphs)
        energy = energy / self.avg_num_nodes
        data[self._keys["total_energy"]] = energy

        # 力头：l=1 块输出（SH 序 y,z,x -> 欧氏 x,y,z）
        force_embedding = self.force_block(
            x, atomic_numbers, x_edge, edge_index, wigner=wigner, wigner_inv=wigner_inv
        )
        data[self._keys["forces"]] = self.vector_readout(force_embedding[:, 1:4, 0])

        return data

    def _edge_features_after_expansion(self, edge_distance, edge_index, atomic_numbers):
        if self.use_atom_edge_embedding and self.share_atom_edge_embedding:
            return atomic_edge_features(
                edge_distance, atomic_numbers, edge_index,
                self.source_embedding, self.target_embedding,
            )
        return edge_distance
