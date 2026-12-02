r"""原子图与物理输出的公共字段名。

位置、晶胞和边向量使用欧氏坐标。规范有向边按发送、接收节点排列，
逐节点与逐边张量跟随相应行域。模型键映射及其专用字段由各模块接口声明。
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# 核心张量（00 §3.2）
# ---------------------------------------------------------------------------

#: 原子坐标 ``(N, 3)``
POSITIONS_KEY: str = "pos"

#: 原子类型索引 ``(N,)`` int64（非 one-hot、非 Z）
ATOM_TYPE_KEY: str = "atom_types"

#: 边索引 ``(2, E)`` int64 —— ``edge_index[0] = src (sender)``、
#: ``edge_index[1] = dst (receiver)``
EDGE_INDEX_KEY: str = "edge_index"

#: 晶胞矩阵 ``(B, 3, 3)``
CELL_KEY: str = "cell"

#: 周期边界条件标志 ``(B, 3)`` bool
PBC_KEY: str = "pbc"

#: 批次索引 ``(N,)`` int64
BATCH_KEY: str = "batch"

#: 每图节点数 ``(B,)`` int64
NUM_NODES_KEY: str = "num_nodes"

# ---------------------------------------------------------------------------
# 边几何（00 §3.2）
# ---------------------------------------------------------------------------

#: 边相对向量 ``(E, 3)`` = ``pos[dst] - pos[src]``（含周期偏移）
EDGE_VECTORS_KEY: str = "edge_vectors"

#: 边长度 ``(E, 1)``（00 §3.2 规范键，复数）
EDGE_LENGTH_KEY: str = "edge_lengths"

#: 周期偏移（实数）``(E, 3)`` = ``unit_shifts · cell``
EDGE_CELL_SHIFT_KEY: str = "edge_cell_shift"

#: 晶格镜像系数 ``(E, 3)``，取整数值，可使用整数或浮点存储
UNIT_SHIFTS_KEY: str = "unit_shifts"

# ---------------------------------------------------------------------------
# 特征（00 §3.2）
# ---------------------------------------------------------------------------

#: 等变节点属性 ``(N, dim_irreps)``（nequip 语义，非 one-hot）
NODE_ATTRS_KEY: str = "node_attrs"

#: 节点特征 ``(N, dim_irreps)``（网络内部更新）
NODE_FEATURES_KEY: str = "node_features"

#: 等变边属性 ``(E, dim_irreps)``（球谐投影）
EDGE_ATTRS_KEY: str = "edge_attrs"

#: 标量边嵌入 ``(E, num_basis)``（径向基输出）
EDGE_EMBEDDING_KEY: str = "edge_embedding"

#: 标量边特征 ``(E, C)``
EDGE_FEATURES_KEY: str = "edge_features"

# ---------------------------------------------------------------------------
# 输出（00 §3.2）
# ---------------------------------------------------------------------------

#: 总能量 ``(B,)``
TOTAL_ENERGY_KEY: str = "total_energy"

#: 每原子能量 ``(N,)``（或 ``(N, 1)``；00 §3.2 规范键 = 参考 NequIP）
ATOMIC_ENERGY_KEY: str = "atomic_energy"

#: 每原子能量（别名，00 §3.2 输出键）
PER_ATOM_ENERGY_KEY: str = ATOMIC_ENERGY_KEY

#: 力 ``(N, 3)``；保守势为 ``-∂E/∂pos``，直接力头遵循显式模型定义。
FORCES_KEY: str = "forces"

#: 应力 ``(B, 3, 3)``
STRESS_KEY: str = "stress"

#: 位力 ``(B, 3, 3)``
VIRIAL_KEY: str = "virial"

# ---------------------------------------------------------------------------
# NequIP 管线的中间量（00 §3.2 基座之上的语义化扩展）
# ---------------------------------------------------------------------------

#: 归一化边长度 ``(E, 1)`` = ``r · (1/r_cut)``（NequIP EdgeLengthNormalizer 输出）
NORM_LENGTH_KEY: str = "norm_length"

#: 截断包络值 ``(E, 1)``（NequIP BesselEdgeLengthEncoding 输出）
EDGE_CUTOFF_KEY: str = "edge_cutoff"

#: 边类型 ``(2, E)`` int64（NequIP 管线中间量）——按
#: ``stack((atom_types[edge_index[0]], atom_types[edge_index[1]]))``
#: 逐边拼接：``[0]`` = 中心类型（``edge_index[0]``，消息接收方）、
#: ``[1]`` = 邻居类型（``edge_index[1]``，消息发送方）
EDGE_TYPE_KEY: str = "edge_type"

#: 边能量 ``(E, 1)``（Allegro 边读出头输出，供 EdgewiseReduce / L4 整网消费）
EDGE_ENERGY_KEY: str = "edge_energy"

#: 特征归一化因子 ``(N, 1)``（NequIP AvgNumNeighborsNorm 输出）
FEATURE_NORM_FACTOR_KEY: str = "feature_norm_factor"

#: 规范边槽保留标记 ``(E,)`` bool；False 的槽不得贡献消息或几何统计。
EDGE_MASK_KEY: str = "edge_mask"

#: 初始等变节点种子 ``(N,D,1,C)``，随声明的完整 SO(3) 表示变换。
NODE_SEED_FEATURES_KEY: str = "node_seed_features"

#: 每节点不变描述符 ``(N,C)``，供独立 fitting/readout 使用。
DESCRIPTOR_KEY: str = "descriptor"

#: 图节点分段边界 ``(B+1,)`` int64，包含显式空图。
PTR_KEY: str = "ptr"

#: 图/节点辅助不变参数 ``(B,K_f)`` / ``(N,K_a)``。
FRAME_PARAMETERS_KEY: str = "frame_parameters"
ATOMIC_PARAMETERS_KEY: str = "atomic_parameters"
#: fitting 隐藏特征 ``(N,H)`` 及按有效节点求和的图特征 ``(B,H)``。
ATOMIC_FEATURES_KEY: str = "atomic_features"
STRUCTURAL_FEATURES_KEY: str = "structural_features"
#: 原子贡献掩码 ``(N,)``；不影响描述符的消息节点集合。
ATOM_MASK_KEY: str = "atom_mask"
#: 独立力/位力输出域，可覆盖周期镜像或 owned+ghost 坐标。
EDGE_SCATTER_INDEX_KEY: str = "edge_scatter_index"
SCATTER_POSITIONS_KEY: str = "scatter_positions"
SCATTER_BATCH_KEY: str = "scatter_batch"
COORDINATE_CORRECTION_KEY: str = "coordinate_correction"
#: 每输出域节点的 Cartesian 位力 ``(N_scatter,3,3)``。
ATOMIC_VIRIAL_KEY: str = "atomic_virial"

#: DeNS 输入力 (N,3) 与 corruption 标记 (N,)；输入力由调用方选择其物理尺度。
FORCE_INPUT_KEY: str = "force_input"
NOISE_MASK_KEY: str = "noise_mask"
#: DeNS 归一化图/节点能量与训练力，公开 forces 始终为物理 clean force。
NORMALIZED_TOTAL_ENERGY_KEY: str = "normalized_total_energy"
NORMALIZED_ATOMIC_ENERGY_KEY: str = "normalized_atomic_energy"
NORMALIZED_FORCES_KEY: str = "normalized_forces"
NORMALIZED_CLEAN_FORCES_KEY: str = "normalized_clean_forces"
NORMALIZED_DENOISING_FORCES_KEY: str = "normalized_denoising_forces"
