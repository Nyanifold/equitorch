r"""EquiformerV3 显式几何/现算图主干、直接预测与能量导数封装。
"""

from __future__ import annotations

from ....irreps import Irreps

from typing import Optional

import torch
import torch.nn as nn

from ....data.species import validate_atomic_numbers
from ....data.keys import (
    BATCH_KEY,
    CELL_KEY,
    EDGE_INDEX_KEY,
    EDGE_CELL_SHIFT_KEY,
    EDGE_LENGTH_KEY,
    EDGE_VECTORS_KEY,
    FORCES_KEY,
    PBC_KEY,
    POSITIONS_KEY,
    STRESS_KEY,
    TOTAL_ENERGY_KEY,
    UNIT_SHIFTS_KEY,
)
from ....core.wigner_d import WignerD
from ....core.o2_o3 import ToEuc
from ....core._indexing import gather_axis
from ...geometry import EdgeFrame
from ...execution import checkpoint_call
from ....core.scatter import ScatterSum
from ...readouts.gradient import ForceStressOutput
from ...mlp import _resolve_keys
from ...scalar_network import ScalarFeedForward
from ....processing import (
    edge_geometry, edge_displacements, edge_periodic_shifts, radius_graph, symmetric_strain,
)
from .envelope import PolynomialEnvelope
from .input_block import EdgeDegreeEmbedding
from .layer_norm import get_normalization_layer
from .radial_function import GaussianSmearing
from .transformer_block import (
    EquivariantGraphAttention,
    TransBlockV3,
)
from .stress_block import (
    FeedForwardNetworkStressHead,
)


class EquiformerV3EnergyModel(nn.Module):
    r"""由径向端点合并、球面残差和独立读出构造EquiformerV3。

    $$
     \begin{aligned}
     E_b&=\bar N^{-1}\sum_{i\in b}\operatorname{ScalarFFN}(x_i^{(0)}),\\
     F_i&=C_{vector}\operatorname{GA}_F(x)_i^{(1)},\qquad
     \sigma_b=\operatorname{StressHead}(x)_b.
     \end{aligned}
    $$

    字典接口

    - 读取pos(N,3)、atomic_numbers(N,)、batch(N,)、ptr(B+1,)，预构图还读edge_index(2,E)。
    - 预构图优先读edge_vectors/edge_lengths配对缓存，否则用unit_shifts/cell或edge_cell_shift重算。
    - 现算图读取可选cell/pbc并写edge_index、unit_shifts、edge_cell_shift、edge_vectors和edge_lengths。
    - 原位写total_energy，直接输出配置按需写forces/stress，字段名经key_mapping。
    - 固定_displacement参与已有笛卡尔边偏移的应变修正。

    Args:
        lmax (int): 全局最高角动量L。
        mmax (int): 保留局部频率M。
        num_channels (int): 节点独立通道C。
        attn_hidden_channels (int): 局部注意力的隐藏通道。
        num_heads (int): 注意力头数H。
        attn_alpha_channels (int): 每头不变打分宽度A。
        attn_value_channels (int): 每头值通道V。
        ffn_hidden_channels (int): 全局前馈隐藏通道。
        num_layers (int): 主干残差块数。
        max_num_elements (int): 原子序数嵌入表行数。
        num_radial_basis (int): 固定Gaussian距离展开宽度。
        cutoff (float): 与位置同单位的半径截断。
        edge_channels (int): 类型边嵌入和径向隐藏宽度。
        use_atom_edge_embedding (bool): 是否拼接两端原子序数嵌入。
        use_envelope (bool): 是否计算物理距离多项式包络。
        attn_activation (str): 局部激活配置名，生产者按通道二分与额外零频要求配置。
        ffn_activation (str): 节点前馈激活配置名。
        use_grid_mlp (bool): 是否在完整球面网格上执行隐藏标量网络。
        use_attn_renorm (bool): 独立注意力是否归一化打分通道，父块可按RMS预设配置实际归一化。
        softcap (float | None): 对logits施加可选tanh软上限。
        attn_eps (float): 最大值平移后softmax分母加性epsilon。
        alpha_drop (float): 点积之前的标量dropout；非零配置使用SiLU，零配置使用SmoothLeakyReLU。
        attn_mask_rate (float): 分母归约之前的加权指数dropout概率。
        attn_weights_drop (float): 归一化后注意力权重dropout概率。
        value_drop (float): 局部标量/门/网格值分支的dropout概率。
        ffn_drop (float): 节点前馈隐藏标量/网格dropout概率。
        gradient_checkpointing_block_list (typing.Sequence[int] | None): 每块整数0/1重计算声明，None全部关闭。
        drop_path_rate (float): 逐图残差随机深度概率。
        proj_drop (float): 按degree共享表示分量的投影dropout概率。
        use_add_merge (bool): 是否将两端各自径向调制后相加，要求degree参数化。
        use_rad_l_parametrization (bool): True按全局degree门控后对齐，False按局部频率门控。
        use_gate_force_head (bool): 直接力头采用gate或sep_s2激活。
        direct_prediction (bool): 是否注册配置的独立直接力/应力头。
        regress_forces (bool): 直接预测时是否注册向量头。
        regress_stress (bool): 直接预测时注册应力头，梯度封装中控制应变读出。
        otf_graph (bool): 是否由共享radius_graph准备当前半径图。
        max_neighbors (int | None): 保存的构造元数据，现算半径图采用完整邻居集合。
        norm_type (str): 来源球面统计预设名，RMS配置同时选择打分统计。
        attn_grid_resolution (tuple[int, int] | int | None): 局部激活网格采样配置。
        ffn_grid_resolution (tuple[int, int] | None): 全局网格MLP的纬向/经向采样二元组或None。
        avg_num_nodes (float): 图能量及其几何导数的固定归一化除数。
        avg_degree (float): 初始边节点增量的固定除数。
        frame_policy (str): smooth使用规范可微架；random_detached/random_masked由来源+Y中间架变为+Z局部表示，采用cyclic全局基及所选旋转导数。
        key_mapping (dict | None): 输入/输出字段映射。
        lattice_dtype (torch.dtype | None): 逐边晶格乘积精度，来源为FP32，None保持输入精度。

    Shape:
        全局(N,(L+1)^2,C)、局部(E,DM,C_local)，能量(B,)、直接力(N,3)、直接应力(B,9)。
        直接力头消费l=1，直接应力头要求L>=2。
    """

    def __init__(
        self,
        lmax: int = 4,
        mmax: int = 2,
        num_channels: int = 32,
        attn_hidden_channels: int = 32,
        num_heads: int = 4,
        attn_alpha_channels: int = 8,
        attn_value_channels: int = 8,
        ffn_hidden_channels: int = 64,
        num_layers: int = 2,
        max_num_elements: int = 90,
        num_radial_basis: int = 32,
        cutoff: float = 5.0,
        edge_channels: int = 32,
        use_atom_edge_embedding: bool = True,
        use_envelope: bool = True,
        attn_activation: str = "sep-merge_gates2_swiglu",
        ffn_activation: str = "sep-merge_gates2_swiglu",
        use_grid_mlp: bool = True,
        use_attn_renorm: bool = True,
        softcap: Optional[float] = None,
        attn_eps: float = 1e-16,
        alpha_drop: float = 0.0,
        attn_mask_rate: float = 0.0,
        attn_weights_drop: float = 0.0,
        value_drop: float = 0.0,
        ffn_drop: float = 0.0,
        gradient_checkpointing_block_list: Optional[list[int] | tuple[int, ...]] = None,
        drop_path_rate: float = 0.0,
        proj_drop: float = 0.0,
        use_add_merge: bool = False,
        use_rad_l_parametrization: bool = True,
        use_gate_force_head: bool = True,
        direct_prediction: bool = True,
        regress_forces: bool = True,
        regress_stress: bool = False,
        otf_graph: bool = True,
        max_neighbors: Optional[int] = None,
        norm_type: str = "merge_layer_norm",
        attn_grid_resolution: Optional[tuple[int, int] | int] = (20, 8),
        ffn_grid_resolution: Optional[tuple[int, int] | int] = (20, 20),
        avg_num_nodes: float = 1.0,
        avg_degree: float = 1.0,
        frame_policy: str = "smooth",
        key_mapping: Optional[dict[str, str]] = None,
        lattice_dtype: torch.dtype | None = torch.float32,
    ):
        super().__init__()
        self.lmax = lmax
        self.mmax = mmax
        self.num_channels = num_channels
        self.cutoff = cutoff
        self.avg_num_nodes = avg_num_nodes
        self.avg_degree = avg_degree
        self.otf_graph = otf_graph
        self.max_neighbors = max_neighbors
        flags = (
            (0,) * num_layers
            if gradient_checkpointing_block_list is None
            else tuple(gradient_checkpointing_block_list)
        )
        if len(flags) != num_layers or any(
            type(flag) is not int or flag not in (0, 1) for flag in flags
        ):
            raise ValueError(
                "Checkpoint flags must contain one integer 0/1 per backbone block"
            )
        self.gradient_checkpointing_block_list = flags
        self.frame_policy = frame_policy
        self.lattice_dtype = lattice_dtype
        if self.frame_policy not in ("random_detached", "random_masked", "smooth"):
            raise ValueError(
                f"Unknown frame_policy {frame_policy!r}"
            )
        self.direct_prediction = direct_prediction
        self.regress_forces = regress_forces
        self.regress_stress = regress_stress
        if (not self.direct_prediction) and self.regress_forces:
            # 梯度力由 ForceStressOutput 包装计算；能量模型本身不建力头。
            pass

        self._keys = _resolve_keys(
            key_mapping,
            {
                "pos": POSITIONS_KEY,
                "atomic_numbers": "atomic_numbers",
                "edge_index": EDGE_INDEX_KEY,
                "edge_vectors": EDGE_VECTORS_KEY,
                "edge_lengths": EDGE_LENGTH_KEY,
                "edge_cell_shift": EDGE_CELL_SHIFT_KEY,
                "unit_shifts": UNIT_SHIFTS_KEY,
                "batch": BATCH_KEY,
                "ptr": "ptr",
                "cell": CELL_KEY,
                "pbc": PBC_KEY,
                "total_energy": TOTAL_ENERGY_KEY,
                "forces": FORCES_KEY,
                "stress": STRESS_KEY,
            },
        )

        self.max_num_elements = max_num_elements
        self.sphere_embedding = nn.Embedding(max_num_elements, num_channels)

        self.distance_expansion = GaussianSmearing(0.0, cutoff, num_radial_basis, 2.0)
        self.edge_channels_list = [num_radial_basis, edge_channels, edge_channels]
        self.envelope_func = (
            PolynomialEnvelope(cutoff=cutoff, exponent=5) if use_envelope else None
        )

        # WignerD 表格在构造期只算一次；forward 仅调用 self.wigner_calc(q)
        self.irreps = Irreps(lmax)
        self.wigner_calc = WignerD(lmax=lmax, irreps=self.irreps)
        if self.frame_policy == "random_detached":
            frame_options = dict(reference="sampled_cartesian", gradient_mode="detached", global_basis="cyclic")
        elif self.frame_policy == "random_masked":
            frame_options = dict(reference="sampled_cartesian", gradient_mode="masked", global_basis="cyclic")
        else:
            frame_options = dict(reference="smooth")
        self.edge_frame = EdgeFrame(self.irreps, mmax, **frame_options)
        self.vector_readout = (
            nn.Identity() if self.frame_policy != "smooth" else ToEuc("1x1")
        )

        self.edge_degree_embedding = EdgeDegreeEmbedding(
            num_channels=num_channels,
            lmax=lmax,
            mmax=mmax,
            max_num_elements=max_num_elements,
            edge_channels_list=self.edge_channels_list,
            use_atom_edge_embedding=use_atom_edge_embedding,
            rescale_factor=avg_degree,
        )

        self.blocks = nn.ModuleList()
        for enabled in self.gradient_checkpointing_block_list:
            self.blocks.append(
                TransBlockV3(
                    num_in_channels=num_channels,
                    attn_hidden_channels=attn_hidden_channels,
                    num_heads=num_heads,
                    attn_alpha_channels=attn_alpha_channels,
                    attn_value_channels=attn_value_channels,
                    ffn_hidden_channels=ffn_hidden_channels,
                    num_out_channels=num_channels,
                    lmax=lmax,
                    mmax=mmax,
                    attn_grid_resolution_list=attn_grid_resolution,
                    ffn_grid_resolution_list=ffn_grid_resolution,
                    max_num_elements=max_num_elements,
                    edge_channels_list=self.edge_channels_list,
                    use_atom_edge_embedding=use_atom_edge_embedding,
                    attn_activation=attn_activation.replace("_mem", "")
                    if enabled
                    else attn_activation,
                    use_attn_renorm=use_attn_renorm,
                    softcap=softcap,
                    attn_eps=attn_eps,
                    alpha_drop=alpha_drop,
                    attn_mask_rate=attn_mask_rate,
                    attn_weights_drop=attn_weights_drop,
                    value_drop=value_drop,
                    ffn_drop=ffn_drop,
                    use_add_merge=use_add_merge,
                    use_rad_l_parametrization=use_rad_l_parametrization,
                    ffn_activation=ffn_activation.replace("_mem", "")
                    if enabled
                    else ffn_activation,
                    use_grid_mlp=use_grid_mlp,
                    norm_type=norm_type,
                    drop_path_rate=drop_path_rate,
                    proj_drop=proj_drop,
                )
            )

        self.norm = get_normalization_layer(
            norm_type, lmax=lmax, num_channels=num_channels
        )
        self.graph_sum = ScatterSum()
        self.energy_block = ScalarFeedForward(
            in_features=num_channels,
            hidden_features=ffn_hidden_channels,
            out_features=1,
            dropout=0.0,
        )
        self.force_block = None
        if self.direct_prediction and self.regress_forces:
            self.force_block = EquivariantGraphAttention(
                num_in_channels=num_channels,
                num_hidden_channels=attn_hidden_channels,
                num_heads=num_heads,
                attn_alpha_channels=attn_alpha_channels,
                attn_value_channels=attn_value_channels,
                num_out_channels=1,
                lmax=lmax,
                mmax=mmax,
                grid_resolution_list=attn_grid_resolution,
                max_num_elements=max_num_elements,
                edge_channels_list=self.edge_channels_list,
                use_atom_edge_embedding=use_atom_edge_embedding,
                activation=("sep_s2" if not use_gate_force_head else "gate"),
                use_attn_renorm=use_attn_renorm,
                use_add_merge=use_add_merge,
                use_rad_l_parametrization=use_rad_l_parametrization,
                softcap=softcap,
                eps=attn_eps,
                alpha_drop=0.0,
                attn_mask_rate=0.0,
                attn_weights_drop=0.0,
                value_drop=0.0,
            )
            if "rms_norm" in norm_type:
                from ...feature_normalization import ScalarNorm

                self.force_block.alpha_norm = ScalarNorm(
                    attn_alpha_channels,
                    compute_dtype=torch.float32,
                    cast_before_affine=True,
                )

        self.stress_block = None
        if self.direct_prediction and self.regress_stress:
            self.stress_block = FeedForwardNetworkStressHead(
                coefficient_basis="cyclic"
                if self.frame_policy != "smooth"
                else "native",
                num_in_channels=num_channels,
                num_hidden_channels=ffn_hidden_channels,
                num_out_channels=1,
                lmax=lmax,
                mmax=mmax,
                grid_resolution_list=ffn_grid_resolution,
                activation="gate",
                use_grid_mlp=False,
                dropout=0.0,
            )

    # -- Wigner-D 路径 ------------------------------------------------------
    def _wigner_pair(self, edge_vectors):
        # The actual reference GraphModelMixin returns r_src-r_dst, while
        # canonical AtomicData stores r_dst-r_src. Source-coordinate frames
        # consume that declared sign; native smooth frames use canonical data.
        vectors = (
            -edge_vectors if self.frame_policy != "smooth" else edge_vectors
        )
        return self.edge_frame(vectors, self.wigner_calc)

    def forward(self, data: dict) -> dict:
        pos = data[self._keys["pos"]]
        atomic_numbers = validate_atomic_numbers(
            data[self._keys["atomic_numbers"]], num_embeddings=self.max_num_elements
        )
        batch = data[self._keys["batch"]]
        num_graphs = data[self._keys["ptr"]].shape[0] - 1

        # Discrete neighbor search respects explicit node ownership and cells.
        if self.otf_graph:
            graph = radius_graph(
                pos,
                batch,
                num_graphs,
                self.cutoff,
                cell=data.get(self._keys["cell"]),
                pbc=data.get(self._keys["pbc"]),
            )
            edge_index, unit_shifts = graph["edge_index"], graph["unit_shifts"]
            edge_cell_shift = edge_periodic_shifts(
                edge_index, unit_shifts, graph["cell"], batch=batch,
                matrix_execution="matmul", lattice_dtype=self.lattice_dtype,
            )
            edge_vectors = edge_displacements(
                pos, edge_index, cartesian_shifts=edge_cell_shift
            )
            edge_lengths = edge_vectors.norm(dim=-1, keepdim=True)
            data[self._keys["edge_index"]] = edge_index
            data[self._keys["edge_vectors"]] = edge_vectors
            data[self._keys["edge_lengths"]] = edge_lengths
            data[self._keys["unit_shifts"]] = unit_shifts
            data[self._keys["edge_cell_shift"]] = edge_cell_shift
        else:
            edge_index = data[self._keys["edge_index"]].long()

            # 梯度路径（ForceStressOutput）会 pop edge_vectors 并位移 pos；
            # 能量模型需按位移后的 pos 现场重算边向量/边长度。
            if self._keys["edge_vectors"] in data:
                edge_vectors = data[self._keys["edge_vectors"]]
                edge_lengths = data[self._keys["edge_lengths"]]
            elif self._keys["unit_shifts"] in data and self._keys["cell"] in data:
                edge_vectors, edge_lengths = edge_geometry(
                    pos,
                    edge_index,
                    data[self._keys["unit_shifts"]],
                    data[self._keys["cell"]],
                    batch,
                    matrix_execution="matmul", lattice_dtype=self.lattice_dtype,
                )
                edge_lengths = edge_lengths.unsqueeze(-1)
            else:
                edge_cell_shift = data.get(
                    self._keys["edge_cell_shift"], torch.zeros_like(pos[edge_index[0]])
                )
                if "_displacement" in data:
                    displacement = data["_displacement"]
                    strain = symmetric_strain(displacement)
                    edge_cell_shift = edge_cell_shift + torch.einsum(
                        "ei,eij->ej",
                        edge_cell_shift,
                        gather_axis(strain, batch[edge_index[0]], dim=0),
                    )
                edge_vectors = edge_displacements(
                    pos, edge_index, cartesian_shifts=edge_cell_shift
                )
                edge_lengths = edge_vectors.norm(dim=-1, keepdim=True)

        edge_index = data[self._keys["edge_index"]].long()
        wigner, wigner_inv = self._wigner_pair(edge_vectors)

        # 参考 _forward_edge：先包络（原始距离），再做径向展开
        envelope_weight = None
        if self.envelope_func is not None:
            envelope_weight = self.envelope_func(edge_lengths.squeeze(-1))
        edge_distance = self.distance_expansion(edge_lengths.squeeze(-1))

        source_atomic_numbers = atomic_numbers[edge_index[0]]
        target_atomic_numbers = atomic_numbers[edge_index[1]]

        x = pos.new_zeros(pos.shape[0], (self.lmax + 1) ** 2, self.num_channels)
        x[:, 0, :] = self.sphere_embedding(atomic_numbers)

        edge_degree = self.edge_degree_embedding(
            atomic_numbers,
            edge_distance,
            edge_index,
            wigner_inv,
            edge_envelope_weight=envelope_weight,
        )
        x = x + edge_degree

        for i, block in enumerate(self.blocks):
            args = (
                x,
                source_atomic_numbers,
                target_atomic_numbers,
                edge_distance,
                edge_index,
            )
            kwargs = dict(
                wigner=wigner,
                wigner_inv=wigner_inv,
                edge_envelope_weight=envelope_weight,
                batch=batch,
                num_graphs=num_graphs,
            )
            x = (
                checkpoint_call(block, *args, **kwargs)
                if self.gradient_checkpointing_block_list[i]
                else block(*args, **kwargs)
            )

        x = self.norm(x)

        x_scalar = x.narrow(1, 0, 1)
        x_scalar = x_scalar.view(x_scalar.shape[0], self.num_channels)
        node_energy = self.energy_block(x_scalar)
        energy = self.graph_sum(node_energy[:, 0], batch, num_graphs)
        energy = energy / self.avg_num_nodes
        data[self._keys["total_energy"]] = energy

        if self.force_block is not None:
            force_embedding = self.force_block(
                x,
                source_atomic_numbers,
                target_atomic_numbers,
                edge_distance,
                edge_index,
                wigner=wigner,
                wigner_inv=wigner_inv,
                edge_envelope_weight=envelope_weight,
            )
            data[self._keys["forces"]] = self.vector_readout(force_embedding[:, 1:4, 0])

        if self.stress_block is not None:
            data[self._keys["stress"]] = self.stress_block(
                x,
                batch_size=num_graphs,
                batch=batch,
            )

        return data


class EquiformerV3GradientModel(nn.Module):
    r"""包装注册于force_out.func的能量链，生成位置力及配置的应变导数。

    $$
     F=-\partial\sum_bE_b/\partial r,\quad
     \mathcal V_b=-\partial E_b/\partial\epsilon_b,\quad
     \sigma_b=-\mathcal V_b/|\det A_b|.
    $$

    字典接口

    - 读取能量模型输入，位置导数读pos，应变路线使用batch/ptr及可选cell。
    - 入口浅复制，沿pos引用启用梯度并移除edge_vectors，能量网络重算当前几何。
    - 写能量链字段及forces；regress_stress启用时写virial和stress，内部_displacement返回前移除。
    - key_mapping按能量模型与ForceStressOutput的同一声明解析。

    Args:
        *args (object): EquiformerV3EnergyModel位置参数。
        **kwargs (object): 能量模型配置，包装注册能量分支并由自身求位置力。

    Shape:
        total_energy(B,)、forces(N,3)，应变分支virial(B,3,3)，有cell时stress(B,3,3)，
        无cell时stress为空张量。导数包含实际total_energy的avg_num_nodes缩放。
    """

    def __init__(self, *args, **kwargs):
        super().__init__()
        kwargs = dict(kwargs)
        kwargs["direct_prediction"] = False
        kwargs["regress_forces"] = False
        energy_model = EquiformerV3EnergyModel(*args, **kwargs)
        self.force_out = ForceStressOutput(
            energy_model, key_mapping=kwargs.get("key_mapping"),
            compute_stress=energy_model.regress_stress,
        )

    def forward(self, data: dict) -> dict:
        data = dict(data)
        data[self.force_out._keys["pos"]] = data[
            self.force_out._keys["pos"]
        ].requires_grad_(True)
        data.pop(self.force_out._keys["edge_vectors"], None)
        return self.force_out(data)
