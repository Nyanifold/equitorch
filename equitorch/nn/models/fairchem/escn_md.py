r"""UMA 条件球面主干与逐系统标量通道约束。

来源为 fairchem/core/models/uma/escn_md.py。全局节点使用每阶单副本的
规范实系数，EdgeFrame生成保留M的正/逆旋转，局部块按m_block更新消息。
"""

from __future__ import annotations

from ...conditioning import atomic_edge_features

from dataclasses import dataclass
from typing import Literal, Optional

import torch
import torch.nn as nn

from ....data.species import validate_atomic_numbers
from ....data.keys import (
    BATCH_KEY,
    CELL_KEY,
    EDGE_INDEX_KEY,
    PBC_KEY,
    POSITIONS_KEY,
    UNIT_SHIFTS_KEY,
)
from ....core.wigner_d import WignerD
from ...geometry import EdgeFrame
from ...mlp import _resolve_keys
from ....irreps import Irreps, SphericalLayout
from .embedding import ChgSpinEmbedding, EdgeDegreeEmbedding
from ...conditioning import AliasedScalarEmbedding
from .escn_md_block import eSCNMD_Block
from ...scalar_network import batched_scalar_mlps
from ...scalar_snapshot import ScalarMLPSnapshot
from ..._aligned_execution import validate_aligned_execution
from .layer_norm import get_normalization_layer
from .radial import GaussianSmearing, PolynomialEnvelope
from ....core.segment import segment_sum
from ....core._indexing import gather_axis


@dataclass
class GradRegressConfig:
    r"""梯度/直接预测开关（签名与参考一致）。

    数学定义为

    $$
    \begin{gathered}
    \mathbf F=\begin{cases}f_{\rm direct}(h),&\mathrm{direct\_forces},\\-\nabla_{\mathbf r}E,&\mathrm{forces},\end{cases}\qquad\sigma=V^{-1}\partial E/\partial\epsilon,\quad H=\nabla_{\mathbf r}^2E
    \end{gathered}
    $$

    配置决定请求哪些物理输出及是否使用直接预测分支。具体模型按该开关执行。
    """

    direct_forces: bool = True
    forces: bool = True
    stress: bool = False
    direct_stress: bool = False
    hessian: bool = False
    hessian_vmap: bool = True


def validate_contiguous_channels(channels, name: str) -> tuple[int, int]:
    r"""将连续通道列表解析为半开区间。

    Args:
        channels (typing.Sequence[int]): 待排序的连续通道编号，空列表允许。
        name (str): 错误消息中的配置名。

    Returns:
        tuple[int, int]: 最小编号与最大编号加一，空列表为(0,0)。

    Raises:
        ValueError: 排序后与完整连续区间不同。
    """
    if not channels:
        return 0, 0
    sorted_channels = sorted(channels)
    expected = list(range(sorted_channels[0], sorted_channels[-1] + 1))
    if sorted_channels != expected:
        raise ValueError(f"{name} must be contiguous (e.g., [0, 1, 2]). Got {channels}")
    return sorted_channels[0], sorted_channels[-1] + 1


def balance_channels_batched(
    emb, target, natoms, batch, start_idx, end_idx, target_offset=0.0
):
    r"""校正零阶通道的图总和，返回嵌入副本。

    $$
     x'_{ic}=x_{ic}-\frac{\sum_{j\in b(i)}x_{jc}-(t_{b(i)}-t_0)}{n_{b(i)}}.
    $$

    Args:
        emb (torch.Tensor): 节点系数(N,D,C)。
        target (torch.Tensor): 图目标(B,)。
        natoms (torch.Tensor): 图节点计数(B,)。
        batch (torch.Tensor): 节点图索引(N,)。
        start_idx (int): l=0通道段起点。
        end_idx (int): 通道段终点，不包含该编号。
        target_offset (float): 图目标的固定偏移。

    Returns:
        torch.Tensor: 同形clone，选定零阶通道按图校正。
    """
    out_emb = emb.clone()
    n_channels = end_idx - start_idx
    channels_to_balance = emb[:, 0, start_idx:end_idx]

    system_sums = segment_sum(channels_to_balance, batch, len(natoms))

    target_sums = (target - target_offset).unsqueeze(1).expand(-1, n_channels)
    corrections = (system_sums - target_sums) / natoms.unsqueeze(1)
    out_emb[:, 0, start_idx:end_idx] = channels_to_balance - gather_axis(
        corrections, batch, dim=0
    )
    return out_emb


class eSCNMDBackbone(nn.Module):
    r"""组合 UMA 图条件、局部球面消息与全局节点前馈。

    数学定义为

    $$
    \begin{aligned}
    h_0&=\operatorname{degree\_embedding}(\operatorname{embedding}(Z,c)),\\
    h_{k+1}&=\operatorname{balance\_channels}(\operatorname{block}_k(h_k)),\\
    x&=\operatorname{norm}(h_K).
    \end{aligned}
    $$

    字典接口

    - 必需读取 `pos`、`atomic_numbers`、`batch`、`natoms`、`charge`、`spin`。
    - 条件读取 `otf_graph=False` 还需 `edge_index`、`unit_shifts`、`cell`，True 时消费可选 `cell`、`pbc`。类别编码时须有固定键 `conditions`，内部包含准备后的 `charge`、`spin`，物理 `charge`、`spin` 仍用于通道平衡。数据集嵌入启用时须有 `dataset_embedding_route`。预计算图的专家路由分支还消费固定键 `graph_partition`，现算图分支在内部准备分区。
    - 写入与输出 固定键 `node_embedding`、`batch`。
    - 返回与副作用 更新并返回传入字典。
    - 字段命名 所列为默认实际键名，经过本模块 `key_mapping` 解析后使用。 `conditions`、`dataset_embedding_route`、`graph_partition` 与写入的 `node_embedding`、`batch` 使用固定名。现算的局部几何保留在内部图对象。

    Args:
        max_num_elements: 全局原子序数嵌入表大小。
        sphere_channels: 独立球面特征通道数 C，电荷/自旋编码要求其为偶数。
        lmax: 最高球面角动量 L。
        mmax: 保留的最大局部阶数 M。
        grid_resolution: 可选球面采样分辨率。
        otf_graph: 是否根据规范位置、晶胞和周期标志生成半径图，否则消费显式
            edge_index、unit_shifts、cell 和 natoms。
        cutoff: 半径截断与径向基上端点。
        edge_channels: 隐藏边特征与径向宽度。
        distance_function: 高斯径向基配置。
        num_distance_basis: 距离基函数数量。
        direct_forces: 直接力输出头策略。
        regress_forces: 是否在回归配置中启用力输出。
        direct_stress: 直接应力输出头策略。
        regress_stress: 是否在回归配置中启用应力输出。
        regress_hessian: 是否在回归配置中启用 Hessian 输出。
        hessian_vmap: 是否向量化 Hessian 读出。
        num_layers: 球面消息块数。
        hidden_channels: 隐藏标量与网格宽度。
        norm_type: 球面归一化配置。
        act_type: 局部注意力激活配置。
        ff_type: 网格或频域前馈配置。
        activation_checkpointing: 是否在反向传播时重计算消息与前馈分支。
        chg_spin_emb_type: 电荷与自旋标量编码配置。
        cs_emb_grad: 电荷与自旋嵌入参数是否可训练。
        dataset_emb_grad: 独立数据集表是否可训练。
        dataset_mapping: 显式数据集键路由，包含别名。
        use_dataset_embedding: 是否添加准备后的数据集标量条件。
        charge_balanced_channels: 总和约束为电荷的连续标量通道。
        spin_balanced_channels: 总和约束为自旋的连续标量通道。
        radial_execution: serial 在各块内求值径向网络，batched 组合当前首层矩阵，
            snapshot 使用构造时创建的独立持久径向推理缓冲区。
        so2_weight_state: live 参数或显式分离计算图的 SO(2) 快照。
        aligned_execution: torch 使用共享对齐原语，triton_l2 使用实际 CUDA
            L=M=2 内核融合端点读取、旋转、逆变换与重排。要求匹配 fp32/fp64、
            通道数为二的幂。记录导数图时采用基于当前输入的可微 VJP，并在已验证
            支持域内提供即时前向自动微分及编译嵌套反向。
        key_mapping: 显式规范数据键映射。

    Shape:
        规范图字典生成 node_embedding (N,(L+1)^2,C)。边包含来源与目标索引及
        笛卡尔周期平移。局部系数保留声明的 M 并使用共享可微边坐标系。
        周期标志来自输入元数据，自动半径图采用完整邻居集合，有邻居上限的图
        通过显式预计算数据提供。
    """

    def __init__(
        self,
        max_num_elements: int = 100,
        sphere_channels: int = 128,
        lmax: int = 2,
        mmax: int = 2,
        grid_resolution: int | None = None,
        otf_graph: bool = False,
        cutoff: float = 5.0,
        edge_channels: int = 128,
        distance_function: Literal["gaussian"] = "gaussian",
        num_distance_basis: int = 512,
        direct_forces: bool = True,
        regress_forces: bool = True,
        direct_stress: bool = False,
        regress_stress: bool = False,
        regress_hessian: bool = False,
        hessian_vmap: bool = True,
        num_layers: int = 2,
        hidden_channels: int = 128,
        norm_type: str = "rms_norm_sh",
        act_type: str = "gate",
        ff_type: str = "grid",
        activation_checkpointing: bool = False,
        chg_spin_emb_type: Literal["pos_emb", "lin_emb", "rand_emb"] = "pos_emb",
        cs_emb_grad: bool = False,
        dataset_emb_grad: bool = False,
        dataset_mapping: dict[str, str] | None = None,
        use_dataset_embedding: bool = True,
        charge_balanced_channels: list[int] | None = None,
        spin_balanced_channels: list[int] | None = None,
        radial_execution: str = "serial",
        so2_weight_state: str = "live",
        aligned_execution: str = "torch",
        key_mapping: Optional[dict[str, str]] = None,
    ) -> None:
        super().__init__()
        self.max_num_elements = max_num_elements
        self.lmax = lmax
        self.mmax = mmax
        self.sphere_channels = sphere_channels
        self.grid_resolution = grid_resolution
        self.otf_graph = otf_graph
        self.cutoff = cutoff
        self.edge_channels = edge_channels
        self.distance_function = distance_function
        self.num_distance_basis = num_distance_basis
        self.num_layers = num_layers
        self.hidden_channels = hidden_channels
        self.norm_type = norm_type
        self.act_type = act_type
        self.ff_type = ff_type
        self.use_dataset_embedding = use_dataset_embedding
        if radial_execution not in ("serial", "batched", "snapshot"):
            raise ValueError("radial_execution must be serial or batched or snapshot")
        if so2_weight_state not in ("live", "snapshot"):
            raise ValueError("so2_weight_state must be live or snapshot")
        self.aligned_execution = aligned_execution
        self.so2_weight_state = so2_weight_state
        self.radial_execution = radial_execution
        self.expert_routing = False

        self.regress_config = GradRegressConfig(
            direct_forces=direct_forces,
            forces=regress_forces,
            stress=regress_stress,
            direct_stress=direct_stress,
            hessian=regress_hessian,
            hessian_vmap=hessian_vmap,
        )

        self.charge_channel_start, self.charge_channel_end = (
            validate_contiguous_channels(
                list(charge_balanced_channels or []), "charge_balanced_channels"
            )
        )
        self.spin_channel_start, self.spin_channel_end = validate_contiguous_channels(
            list(spin_balanced_channels or []), "spin_balanced_channels"
        )

        self._keys = _resolve_keys(
            key_mapping,
            {
                "pos": POSITIONS_KEY,
                "atomic_numbers": "atomic_numbers",
                "edge_index": EDGE_INDEX_KEY,
                "cell": CELL_KEY,
                "pbc": PBC_KEY,
                "unit_shifts": UNIT_SHIFTS_KEY,
                "natoms": "natoms",
                "nedges": "nedges",
                "batch": BATCH_KEY,
                "charge": "charge",
                "spin": "spin",
                "dataset": "dataset",
            },
        )

        self.sph_feature_size = int((self.lmax + 1) ** 2)
        self.irreps = Irreps(self.lmax)
        self.coefficient_layout = SphericalLayout(self.lmax, self.mmax, order="m_block")

        # 单 Wigner-D 路径（equitorch 原语）
        self.wigner_calc = WignerD(lmax=self.lmax, irreps=self.irreps)
        self.edge_frame = EdgeFrame(
            self.irreps, self.mmax, reference="smooth", roll_mode="uniform", inverse_rescale=False
        )

        # atom / charge / spin / dataset embedding
        self.sphere_embedding = nn.Embedding(
            self.max_num_elements, self.sphere_channels
        )
        self.charge_embedding = ChgSpinEmbedding(
            chg_spin_emb_type, "charge", self.sphere_channels, grad=cs_emb_grad
        )
        self.spin_embedding = ChgSpinEmbedding(
            chg_spin_emb_type, "spin", self.sphere_channels, grad=cs_emb_grad
        )
        self.condition_specs = tuple(
            module.condition_spec
            for module in (self.charge_embedding, self.spin_embedding)
            if module.condition_spec is not None
        )
        if self.use_dataset_embedding:
            self.dataset_embedding = AliasedScalarEmbedding(
                self.sphere_channels, dataset_mapping, trainable=dataset_emb_grad
            )
            self.mix_csd = nn.Linear(3 * self.sphere_channels, self.sphere_channels)
        else:
            self.mix_csd = nn.Linear(2 * self.sphere_channels, self.sphere_channels)

        # edge distance embedding
        if self.distance_function == "gaussian":
            self.distance_expansion = GaussianSmearing(
                0.0, self.cutoff, self.num_distance_basis, 2.0
            )
        else:
            raise ValueError("Unknown distance function")

        self.source_embedding = nn.Embedding(self.max_num_elements, self.edge_channels)
        self.target_embedding = nn.Embedding(self.max_num_elements, self.edge_channels)
        nn.init.uniform_(self.source_embedding.weight.data, -0.001, 0.001)
        nn.init.uniform_(self.target_embedding.weight.data, -0.001, 0.001)

        self.edge_channels_list = [
            self.num_distance_basis + 2 * self.edge_channels,
            self.edge_channels,
            self.edge_channels,
        ]

        activation_checkpoint_chunk_size = None
        if activation_checkpointing:
            activation_checkpoint_chunk_size = 32

        self.edge_degree_embedding = EdgeDegreeEmbedding(
            sphere_channels=self.sphere_channels,
            lmax=self.lmax,
            mmax=self.mmax,
            edge_channels_list=self.edge_channels_list,
            rescale_factor=5.0,
            coefficient_layout=self.coefficient_layout,
            activation_checkpoint_chunk_size=activation_checkpoint_chunk_size,
        )

        self.envelope = PolynomialEnvelope(exponent=5)

        self.blocks = nn.ModuleList()
        for _ in range(self.num_layers):
            self.blocks.append(
                eSCNMD_Block(
                    sphere_channels=self.sphere_channels,
                    hidden_channels=self.hidden_channels,
                    lmax=self.lmax,
                    mmax=self.mmax,
                    coefficient_layout=self.coefficient_layout,
                    edge_channels_list=self.edge_channels_list,
                    norm_type=self.norm_type,
                    act_type=self.act_type,
                    ff_type=self.ff_type,
                    activation_checkpoint_chunk_size=activation_checkpoint_chunk_size,
                    radial_execution=self.radial_execution,
                    so2_weight_state=self.so2_weight_state,
                    aligned_execution=self.aligned_execution,
                    grid_resolution=self.grid_resolution,
                )
            )

        self.norm = get_normalization_layer(
            self.norm_type,
            lmax=self.lmax,
            num_channels=self.sphere_channels,
        )
        self.radial_snapshot = (
            ScalarMLPSnapshot(
                tuple(block.edge_wise.so2_conv_1.rad_func.net for block in self.blocks)
            )
            if radial_execution == "snapshot"
            else None
        )
        self.configure_radial_execution(radial_execution)

    def configure_radial_execution(self, mode):
        r"""选择实际径向执行策略并保留状态所有权。

        Args:
            mode (str): serial、batched 或构造时声明的 snapshot。批量执行要求
                首层为普通或已合并 nn.Linear，活跃专家径向矩阵按自身逐系统域缩并。

        Returns:
            eSCNMDBackbone: 已验证请求策略的当前主干。
        """
        if mode not in ("serial", "batched", "snapshot"):
            raise ValueError("radial_execution must be serial or batched or snapshot")
        if mode == "snapshot" and self.radial_snapshot is None:
            raise ValueError(
                "Snapshot radial execution must be declared at construction"
            )
        if mode == "batched":
            for block in self.blocks:
                network = block.edge_wise.so2_conv_1.rad_func.net
                if (
                    type(network) is not nn.Sequential
                    or not len(network)
                    or type(network[0]) is not nn.Linear
                    or network._forward_pre_hooks
                    or network._forward_hooks
                    or network[0]._forward_pre_hooks
                    or network[0]._forward_hooks
                    or network._backward_pre_hooks
                    or network._backward_hooks
                    or network[0]._backward_pre_hooks
                    or network[0]._backward_hooks
                ):
                    raise ValueError(
                        "Batched radial first layers require ordinary or merged nn.Linear modules"
                    )
        self.radial_execution = mode
        for block in self.blocks:
            block.edge_wise.so2_conv_1.radial_input = (
                "raw" if mode == "serial" else "precomputed"
            )
        return self

    def configure_aligned_execution(self, mode):
        r"""验证固定布局后选择对齐执行策略。

        Args:
            mode (str): torch 或 CUDA triton_l2，融合前向保留原始输入，以支持可微高阶 VJP。

        Returns:
            eSCNMDBackbone: 保留参数身份及快照的当前主干。
        """
        for block in self.blocks:
            validate_aligned_execution(block.edge_wise.align, mode)
            validate_aligned_execution(block.edge_wise.align_inv, mode)
        self.aligned_execution = mode
        for block in self.blocks:
            block.edge_wise.aligned_execution = mode
        return self

    def balance_channels(self, x_message_prime, charge, spin, natoms, batch):
        if self.charge_channel_end > self.charge_channel_start:
            x_message_prime = balance_channels_batched(
                emb=x_message_prime,
                target=charge,
                natoms=natoms,
                batch=batch,
                start_idx=self.charge_channel_start,
                end_idx=self.charge_channel_end,
                target_offset=0.0,
            )
        if self.spin_channel_end > self.spin_channel_start:
            x_message_prime = balance_channels_batched(
                emb=x_message_prime,
                target=spin,
                natoms=natoms,
                batch=batch,
                start_idx=self.spin_channel_start,
                end_idx=self.spin_channel_end,
                target_offset=1.0,
            )
        return x_message_prime

    # -- Wigner --------------------------------------------------------------
    def _get_rotmat_and_wigner(self, edge_distance_vec):
        return self.edge_frame(edge_distance_vec, self.wigner_calc)

    # -- graph ---------------------------------------------------------------

    def _generate_graph_otf(self, data):
        r"""在即时执行中构造规范图，再采用所声明的UMA方向。
        """
        from ....processing import radius_graph

        graph = radius_graph(
            data[self._keys["pos"]],
            data[self._keys["batch"]],
            len(data[self._keys["natoms"]]),
            self.cutoff,
            cell=data.get(self._keys["cell"]),
            pbc=data.get(self._keys["pbc"]),
        )
        return self._edge_geometry(data, graph)

    def _edge_geometry(self, data, graph):
        from ....processing import edge_geometry

        vectors, lengths = edge_geometry(
            data[self._keys["pos"]],
            graph["edge_index"],
            graph["unit_shifts"],
            graph["cell"],
            data[self._keys["batch"]],
        )
        return {
            "edge_index": graph["edge_index"],
            "edge_distance": lengths,
            "edge_distance_vec": -vectors,
        }

    def _generate_graph(self, data):
        if self.otf_graph:
            return self._generate_graph_otf(data)
        return self._edge_geometry(
            data,
            {
                "edge_index": data[self._keys["edge_index"]],
                "unit_shifts": data[self._keys["unit_shifts"]],
                "cell": data[self._keys["cell"]],
            },
        )

    # -- embeddings ----------------------------------------------------------
    def csd_embedding(self, data):
        r"""使用准备后的数据集 LabelRoute 混合标量图条件。

        Args:
            data (dict[str, object]): 规范图，类别配置使用准备后的条件，连续配置
                使用原始电荷与自旋。原始物理字段同时用于通道平衡，数据集路由须已准备。

        Returns:
            torch.Tensor: 混合后的不变图特征 (B,C)。
        """
        values = data["conditions"] if self.condition_specs else {
            name: data[self._keys[name]] for name in ("charge", "spin")
        }
        rows = data[self._keys["natoms"]].shape[0]
        if any(values[name].shape != (rows,) for name in ("charge", "spin")):
            raise ValueError("Charge/spin encodings require one condition per graph")
        chg_emb = self.charge_embedding(values["charge"])
        spin_emb = self.spin_embedding(values["spin"])
        if self.use_dataset_embedding:
            dataset = data.get("dataset_embedding_route")
            assert dataset is not None
            dataset_emb = self.dataset_embedding(dataset)
            return torch.nn.functional.silu(
                self.mix_csd(torch.cat((chg_emb, spin_emb, dataset_emb), dim=1))
            )
        return torch.nn.functional.silu(
            self.mix_csd(torch.cat((chg_emb, spin_emb), dim=1))
        )

    # -- forward -------------------------------------------------------------
    def forward(self, data: dict) -> dict:
        pos = data[self._keys["pos"]]
        atomic_numbers = validate_atomic_numbers(
            data[self._keys["atomic_numbers"]], num_embeddings=self.max_num_elements
        )
        batch = data[self._keys["batch"]]

        N = pos.shape[0]
        dtype = pos.dtype
        device = pos.device

        graph_dict = self._generate_graph(data)
        edge_index = graph_dict["edge_index"]
        edge_distance = graph_dict["edge_distance"]
        edge_distance_vec = graph_dict["edge_distance_vec"]

        csd_mixed_emb = self.csd_embedding(data)
        if self.expert_routing:
            if self.otf_graph:
                from ....data import prepare_graph_partition

                partition = prepare_graph_partition(
                    batch, edge_index, len(data[self._keys["natoms"]])
                )
            else:
                partition = data["graph_partition"]
            self.set_expert_routing(
                atomic_numbers, batch, edge_index, csd_mixed_emb, partition
            )
        # Current source routes before drawing the random local roll, including
        # eval mode. Preserve that RNG order for stochastic composition/router.
        wigner, wigner_inv = self._get_rotmat_and_wigner(edge_distance_vec)
        x_message = torch.zeros(
            N, self.sph_feature_size, self.sphere_channels, device=device, dtype=dtype
        )
        x_message[:, 0, :] = self.sphere_embedding(atomic_numbers)
        sys_node_embedding = gather_axis(csd_mixed_emb, batch, dim=0)
        x_message[:, 0, :] = x_message[:, 0, :] + sys_node_embedding

        # edge embedding
        dist_scaled = edge_distance / self.cutoff
        edge_envelope = self.envelope(dist_scaled).reshape(-1, 1, 1)
        edge_distance_embedding = self.distance_expansion(edge_distance)
        x_edge = atomic_edge_features(
            edge_distance_embedding, atomic_numbers, edge_index,
            self.source_embedding, self.target_embedding,
        )

        wigner_inv_envelope = wigner_inv * edge_envelope

        x_message = self.edge_degree_embedding(
            x_message, x_edge, edge_index, wigner_inv_envelope
        )

        if self.radial_execution == "serial":
            x_edge_per_layer = [x_edge] * self.num_layers
        elif self.radial_execution == "batched":
            x_edge_per_layer = batched_scalar_mlps(
                x_edge,
                tuple(block.edge_wise.so2_conv_1.rad_func.net for block in self.blocks),
            )
        else:
            x_edge_per_layer = self.radial_snapshot(x_edge)

        for i in range(self.num_layers):
            x_message = self.blocks[i](
                x_message,
                x_edge_per_layer[i],
                edge_index,
                wigner,
                wigner_inv_envelope,
                total_atoms_across_gp_ranks=N,
                sys_node_embedding=sys_node_embedding,
            )
            x_message = self.balance_channels(
                x_message,
                charge=data[self._keys["charge"]],
                spin=data[self._keys["spin"]],
                natoms=data[self._keys["natoms"]],
                batch=batch,
            )

        x_message = self.norm(x_message)

        data["node_embedding"] = x_message
        data["batch"] = batch
        return data

    @property
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def no_weight_decay(self) -> set:
        no_wd = set()
        for name, param in self.named_parameters():
            if param.ndim == 1 or name.endswith(".bias"):
                no_wd.add(name)
        return no_wd


__all__ = ["eSCNMDBackbone", "GradRegressConfig"]
