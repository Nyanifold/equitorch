r"""MACE 能量子模块及其力、应力组合。

参考实现为 [models.py](https://github.com/ACEsuit/mace/blob/4d2da09413ac1407f37cdbb6b81fa28e4c15655e/mace/modules/models.py)。
能量子模块包含嵌入、交互、多体组合和读出，注册在 force_out.func。
规范边向量由位置与周期平移计算，ForceStressOutput 按声明模式组织物理导数。
实际输入字段、head 选择、贡献分解与输出形状由模型类和能量子模块分别声明。
"""

from __future__ import annotations

from .radial import ZBLBasis

from typing import Optional

import torch
import torch.nn as nn
from ....data.species import validate_type_indices
from ....core._indexing import gather_axis

from ....data.keys import (
    BATCH_KEY,
    CELL_KEY,
    EDGE_ATTRS_KEY,
    EDGE_CUTOFF_KEY,
    EDGE_EMBEDDING_KEY,
    EDGE_INDEX_KEY,
    EDGE_LENGTH_KEY,
    EDGE_VECTORS_KEY,
    NODE_ATTRS_KEY,
    NODE_FEATURES_KEY,
    POSITIONS_KEY,
    TOTAL_ENERGY_KEY,
    UNIT_SHIFTS_KEY,
)
from ....irreps.o3 import Irreps
from ....core.scatter import ScatterSum
from ...spherical_harmonics import SphericalHarmonicEmbedding
from ....processing import edge_displacements
from ...readouts.gradient import ForceStressOutput
from ...mlp import _resolve_keys
from ._common import mace_coerce
from ...conditioning import ScalarConditionEmbedding
from .blocks import (
    AtomicEnergiesBlock,
    EquivariantProductBasisBlock,
    LinearNodeEmbeddingBlock,
    LinearReadoutBlock,
    NonLinearReadoutBlock,
    RadialEmbeddingBlock,
)
from .interaction import RealAgnosticResidualInteractionBlock


def _num_features_of(hidden_irreps) -> int:
    """hidden 0e 块的真 mul（均匀 mul 时 = 通道数 C）。"""
    base, C = mace_coerce(hidden_irreps)
    return C * base.get_mul(0, 1)


def _true_mul_seg(irreps) -> Irreps:
    """(base, C) → 真 mul irreps（node_feats 拼接段，供 convert_output）。"""
    base, C = mace_coerce(irreps)
    return base * C


class _EnergyModel(nn.Module):
    r"""MACE 的嵌入、交互、多体产品与能量读出。

    能量子模块注册在 ForceStressOutput.func，按图域组织中间特征和贡献。

    字典接口

    - 必需读取 `pos`、`node_attrs`、`edge_index`、`batch`、`ptr`、`cell`、`unit_shifts`。
    - 条件读取 可选固定键 `head` 指定逐图输出头。配置 joint_embedding 时必需固定键 `conditions`，内部键为 `condition_specs[*].name`。
    - 写入与输出 `node_features`、`edge_vectors`、`edge_lengths`、`edge_attrs`、`edge_embedding`、`total_energy`，固定键 `atomic_energy`、`contributions`、`node_feats`。独立 cutoff 分支写 `edge_cutoff`。交互产生的 `node_features_sc` 在能量流水线内消费后移除。 配置 scale_shift 时另写固定键 `interaction_energy`。
    - 返回与副作用 更新并返回传入字典。
    - 字段命名 所列为默认实际键名，经过本模块 `key_mapping` 解析后使用。 `atomic_energy`、`contributions`、`node_feats`、`head`、`conditions`、`node_features_sc` 是固定键。
    """

    def __init__(
        self,
        r_max: float,
        num_bessel: int,
        num_polynomial_cutoff: int,
        max_ell: int,
        interaction_cls,
        interaction_cls_first,
        num_interactions: int,
        num_elements: int,
        hidden_irreps,
        MLP_irreps,
        atomic_energies,
        avg_num_neighbors: float,
        atomic_numbers,
        correlation,
        gate,
        apply_cutoff: bool,
        use_so3: bool,
        use_agnostic_product: bool,
        use_last_readout_only: bool,
        use_edge_irreps_first: bool,
        edge_irreps,
        radial_MLP,
        radial_type: str,
        distance_transform: str,
        pair_repulsion: bool,
        heads,
        keep_last_layer_irreps: bool,
        readout_cls,
        use_reduced_cg,
        condition_specs,
        use_embedding_readout,
        key_mapping,
    ):
        super().__init__()
        self._keys = _resolve_keys(
            key_mapping,
            {
                "pos": POSITIONS_KEY,
                "node_attrs": NODE_ATTRS_KEY,
                "edge_index": EDGE_INDEX_KEY,
                "batch": BATCH_KEY,
                "ptr": "ptr",
                "cell": CELL_KEY,
                "unit_shifts": UNIT_SHIFTS_KEY,
                "edge_vectors": EDGE_VECTORS_KEY,
                "edge_length": EDGE_LENGTH_KEY,
                "edge_attrs": EDGE_ATTRS_KEY,
                "edge_embedding": EDGE_EMBEDDING_KEY,
                "edge_cutoff": EDGE_CUTOFF_KEY,
                "total_energy": TOTAL_ENERGY_KEY,
                "node_features": NODE_FEATURES_KEY,
            },
        )
        self.register_buffer(
            "atomic_numbers", torch.tensor(atomic_numbers or [], dtype=torch.int64)
        )
        if heads is None:
            heads = ["Default"]
        self.heads = tuple(heads)
        self.scale_shift = None
        if isinstance(correlation, int):
            correlation = [correlation] * num_interactions
        self.apply_cutoff = apply_cutoff
        self.use_last_readout_only = use_last_readout_only
        self.scatter = ScatterSum()

        # --- 嵌入 ---
        # 保存原始 hidden 传入序（参考 contractions/SC 表块序 = 传入序，
        # convert 需用它解析参考块序——2026-08-15）
        self.hidden_irreps_raw = str(hidden_irreps)
        base_hidden, C_hidden = mace_coerce(hidden_irreps)
        self.hidden_irreps_base = base_hidden
        self.hidden_C = C_hidden
        num_features = _num_features_of(hidden_irreps)

        node_attr_irreps = Irreps([(num_elements, (0, 1))])
        node_feats_irreps = (Irreps([(1, (0, 1))]), num_features)
        self.node_embedding = LinearNodeEmbeddingBlock(
            irreps_in=node_attr_irreps,
            irreps_out=node_feats_irreps,
        )

        self.condition_specs = (
            None if condition_specs is None else tuple(condition_specs)
        )
        self.joint_embedding = (
            ScalarConditionEmbedding(self.condition_specs, num_features)
            if self.condition_specs is not None
            else None
        )
        self.embedding_readout = (
            LinearReadoutBlock(node_feats_irreps, f"{len(heads)}x0e")
            if self.joint_embedding is not None and use_embedding_readout
            else None
        )

        self.radial_embedding = RadialEmbeddingBlock(
            r_max=r_max,
            num_bessel=num_bessel,
            num_polynomial_cutoff=num_polynomial_cutoff,
            radial_type=radial_type,
            distance_transform=distance_transform,
            apply_cutoff=apply_cutoff,
        )
        self.pair_repulsion_fn = (
            ZBLBasis(p=num_polynomial_cutoff) if pair_repulsion else None
        )
        edge_feats_irreps = Irreps(f"{self.radial_embedding.out_dim}x0e")

        sh_irreps = Irreps(max_ell) if use_so3 else Irreps.spherical(max_ell)
        self.sh_irreps = sh_irreps
        self.spherical_harmonics = SphericalHarmonicEmbedding(
            sh_irreps, input_parity=None if use_so3 else -1, cartesian_order=(2, 0, 1),
            normalization="component", normalize_input=True
        )
        # interaction_irreps（参考 models.py 同款）：hidden 含 0o（混合
        # parity）时 → 全 l 双 parity（``1x0e+1x0o+1x1e+1x1o+...``）；
        # 否则 = sh_irreps（自然 parity）。后续层 target 用它（2026-08-15：
        # 旧实现恒用 sh_irreps——混合 parity hidden 时 mid 缺 0e/0o/1e 等
        # 双份块，TP 指令数减半，l_max=1 小配置暴露）。
        sh_irreps_inter = sh_irreps
        if base_hidden.get_mul(0, -1) > 0:
            sh_irreps_inter = Irreps.both_parities(max_ell)
        self.sh_irreps_inter = sh_irreps_inter
        self.interaction_irreps = sh_irreps_inter * num_features

        self.atomic_energies_fn = AtomicEnergiesBlock(atomic_energies)

        if num_interactions == 1:
            hidden_irreps_out = (Irreps([base_hidden[0]]), C_hidden)
        else:
            hidden_irreps_out = (base_hidden, C_hidden)
        edge_irreps_first = None
        if use_edge_irreps_first and edge_irreps is not None:
            edge_irreps_first = (Irreps([(1, (0, 1))]), C_hidden)

        inter = interaction_cls_first(
            node_attrs_irreps=node_attr_irreps,
            node_feats_irreps=node_feats_irreps,
            edge_attrs_irreps=sh_irreps,
            edge_feats_irreps=edge_feats_irreps,
            target_irreps=(sh_irreps, num_features),
            hidden_irreps=hidden_irreps_out,
            edge_irreps=edge_irreps_first,
            avg_num_neighbors=avg_num_neighbors,
            radial_MLP=radial_MLP,
            key_mapping=key_mapping,
        )
        self.interactions = nn.ModuleList([inter])

        use_sc_first = False
        if "Residual" in str(interaction_cls_first):
            use_sc_first = True
        prod = EquivariantProductBasisBlock(
            node_feats_irreps=(sh_irreps, num_features),
            target_irreps=hidden_irreps_out,
            correlation=correlation[0],
            num_elements=num_elements,
            use_sc=use_sc_first,
            use_agnostic_product=use_agnostic_product,
            basis_mode="per_irrep" if use_reduced_cg else "recursive",
        )
        self.products = nn.ModuleList([prod])

        self.readouts = nn.ModuleList()
        if not use_last_readout_only:
            self.readouts.append(
                LinearReadoutBlock(hidden_irreps_out, f"{len(heads)}x0e")
            )
        self.node_feats_segments: list = [_true_mul_seg(hidden_irreps_out)]

        for i in range(num_interactions - 1):
            if i == num_interactions - 2 and not keep_last_layer_irreps:
                hidden_irreps_out = (Irreps([base_hidden[0]]), C_hidden)
            else:
                hidden_irreps_out = (base_hidden, C_hidden)
            inter = interaction_cls(
                node_attrs_irreps=node_attr_irreps,
                node_feats_irreps=(base_hidden, C_hidden),
                edge_attrs_irreps=sh_irreps,
                edge_feats_irreps=edge_feats_irreps,
                # 2026-08-15：后续层 target = sh_irreps_inter（hidden 含
                # 0o 时为全 l 双 parity，参考 models.py 同款）；旧实现恒用
                # sh_irreps——混合 parity hidden 时 mid 缺双份块。
                target_irreps=(self.sh_irreps_inter, num_features),
                hidden_irreps=hidden_irreps_out,
                avg_num_neighbors=avg_num_neighbors,
                edge_irreps=edge_irreps,
                radial_MLP=radial_MLP,
                key_mapping=key_mapping,
            )
            self.interactions.append(inter)
            prod = EquivariantProductBasisBlock(
                # 2026-08-15：SC 输入 = interaction 输出（target = sh_irreps_inter
                # 双 parity，hidden 含 0o 时）——旧实现用 sh_irreps（自然）
                # 导致 SC P_total 减半。
                node_feats_irreps=(self.sh_irreps_inter, num_features),
                target_irreps=hidden_irreps_out,
                correlation=correlation[i + 1],
                num_elements=num_elements,
                use_sc=True,
                use_agnostic_product=use_agnostic_product,
                basis_mode="per_irrep" if use_reduced_cg else "recursive",
            )
            self.products.append(prod)
            self.node_feats_segments.append(_true_mul_seg(hidden_irreps_out))
            if i == num_interactions - 2:
                self.readouts.append(
                    readout_cls(
                        hidden_irreps_out,
                        Irreps(
                            [(mul * len(heads), ir) for mul, ir in Irreps(MLP_irreps)]
                        ),
                        gate,
                        f"{len(heads)}x0e",
                        len(heads),
                    )
                )
            elif not use_last_readout_only:
                self.readouts.append(
                    LinearReadoutBlock(hidden_irreps_out, f"{len(heads)}x0e")
                )

    def forward(self, data: dict) -> dict:
        r"""计算能量字段并返回含中间特征的同一工作字典。

        Args:
            data (dict[str, torch.Tensor]): 原子图、类型属性和可选输出头/条件字段。

        Returns:
            dict[str, torch.Tensor]: total_energy、atomic_energy、contributions、
                node_feats 及几何和逐层特征。物理导数由外层封装计算。
        """
        pos = data[self._keys["pos"]]
        node_attrs = data[self._keys["node_attrs"]]
        edge_index = data[self._keys["edge_index"]]
        batch = data[self._keys["batch"]]
        cell = data[self._keys["cell"]]
        unit_shifts = data[self._keys["unit_shifts"]]
        num_graphs = data[self._keys["ptr"]].shape[0] - 1
        num_atoms = pos.shape[0]

        # 边向量（参考 get_edge_vectors_and_lengths）
        vectors = edge_displacements(
            pos, edge_index, unit_shifts=unit_shifts, cell=cell, batch=batch
        )
        lengths = torch.linalg.norm(vectors, dim=-1, keepdim=True)
        data[self._keys["edge_vectors"]] = vectors
        data[self._keys["edge_length"]] = lengths

        # 原子能量（参考 AtomicEnergiesBlock + scatter）
        num_atoms_arange = torch.arange(num_atoms, device=pos.device)
        if "head" in data:
            heads = data["head"]
            if heads.shape != (num_graphs,):
                raise ValueError("MACE head ids require one integer per graph (B,)")
            heads = validate_type_indices(heads, len(self.heads), name="head")
            node_heads = gather_axis(heads, batch, dim=0)
        else:
            node_heads = torch.zeros_like(batch)
        node_e0 = self.atomic_energies_fn(node_attrs)[num_atoms_arange, node_heads]
        e0 = self.scatter(node_e0, batch, num_nodes=num_graphs)

        # 嵌入
        node_feats = self.node_embedding(node_attrs)
        if self.joint_embedding is not None:
            node_feats = node_feats + self.joint_embedding(
                batch, data["conditions"], num_graphs=num_graphs
            )
            if self.embedding_readout is not None:
                embedding_nodes = self.embedding_readout(node_feats, node_heads)[
                    num_atoms_arange, node_heads
                ]
                # Preserve actual source graph-baseline accounting. Its node_e0
                # output does not include this optional embedding energy.
                e0 = e0 + self.scatter(embedding_nodes, batch, num_nodes=num_graphs)
        edge_attrs = self.spherical_harmonics(vectors)
        edge_feats, cutoff = self.radial_embedding(
            lengths, node_attrs, edge_index, self.atomic_numbers
        )
        data[self._keys["node_features"]] = node_feats
        data[self._keys["edge_attrs"]] = edge_attrs
        data[self._keys["edge_embedding"]] = edge_feats
        if cutoff is not None:
            data[self._keys["edge_cutoff"]] = cutoff

        pair_node = (
            self.pair_repulsion_fn(lengths, node_attrs, edge_index, self.atomic_numbers)
            if self.pair_repulsion_fn is not None
            else torch.zeros_like(node_e0)
        )
        pair_energy = self.scatter(pair_node, batch, num_nodes=num_graphs)
        energies = [e0, pair_energy]
        node_energies = [node_e0, pair_node]
        node_feats_concat = []
        for interaction, product in zip(self.interactions, self.products):
            data = interaction(data)
            node_feats = data[self._keys["node_features"]]
            sc = data.pop("node_features_sc", None)
            node_feats = product(node_feats, sc, node_attrs)
            data[self._keys["node_features"]] = node_feats
            node_feats_concat.append(node_feats)

        for i, readout in enumerate(self.readouts):
            feat_idx = -1 if len(self.readouts) == 1 else i
            node_es = readout(node_feats_concat[feat_idx], node_heads)[
                num_atoms_arange, node_heads
            ]
            energy = self.scatter(node_es, batch, num_nodes=num_graphs)
            energies.append(energy)
            node_energies.append(node_es)

        contributions = torch.stack(energies, dim=-1)
        total_energy = torch.sum(contributions, dim=-1)
        node_energy = torch.sum(torch.stack(node_energies, dim=-1), dim=-1)
        if self.scale_shift is not None:
            # Source includes pair repulsion in the interaction sum, scales
            # before graph reduction, then adds the unscaled atomic baseline.
            interaction_nodes = self.scale_shift(
                torch.stack(node_energies[1:], dim=0).sum(dim=0), node_heads
            )
            interaction_energy = self.scatter(
                interaction_nodes, batch, num_nodes=num_graphs
            )
            total_energy = e0 + interaction_energy
            node_energy = node_e0.double() + interaction_nodes.double()
            contributions = torch.stack((e0, interaction_energy), dim=-1)
            data["interaction_energy"] = interaction_energy
        node_feats_out = torch.cat(node_feats_concat, dim=-1)

        data[self._keys["total_energy"]] = total_energy
        data["atomic_energy"] = node_energy
        data["contributions"] = contributions
        data["node_feats"] = node_feats_out
        return data


class MACE(nn.Module):
    r"""MACE 的 O(3) 原子图能量及物理导数组合。

    能量流水线由 force_out.func 唯一注册，入口按当前位置重建几何。

    数学定义为

    $$
    \begin{gathered}
    E_b=\sum_{i:b(i)=b}\left(E_{z_i}^{0}+E_i^{pair}+\sum_k\operatorname{readout}_k(x_i^{(k)})\right)+E_b^{embed},\qquad \mathbf F_i=-\frac{\partial E}{\partial\mathbf r_i}
    \end{gathered}
    $$

    E_embed 为联合条件读出启用时的额外图基线，关闭该配置时为零。

    $E_b^{embed}$ 表示配置联合嵌入读出时的额外图基线，未启用时取零。

    字典接口

    - 必需读取 `pos`、`node_attrs`、`edge_index`、`batch`、`ptr`、`cell`、`unit_shifts`。
    - 条件读取 可选固定键 `head` 指定逐图输出头。配置 joint_embedding 时必需固定键 `conditions`，内部键为 `condition_specs[*].name`。 入口移除已有 `edge_vectors` 缓存，内部按当前位置重建。
    - 写入与输出 `node_features`、`edge_vectors`、`edge_lengths`、`edge_attrs`、`edge_embedding`、`total_energy`，固定键 `atomic_energy`、`contributions`、`node_feats`。独立 cutoff 分支写 `edge_cutoff`。交互产生的 `node_features_sc` 在能量流水线内消费后移除。 外层写 `forces`、`virial`、`stress`，应力计算的 `_displacement` 在返回前移除。
    - 返回与副作用 入口建立浅副本，返回包含中间图字段和物理输出的结果。
    - 字段命名 所列为默认实际键名，经过本模块 `key_mapping` 解析后使用。 能量流水线中的固定键沿用 _EnergyModel 的约定。

    Args:
        r_max: 截断半径。
        num_bessel: Bessel 基函数数。
        num_polynomial_cutoff: 截断多项式阶数。
        max_ell: 边球谐最高角动量。
        interaction_cls (typing.Callable): 交互块类（默认 equitorch 残差块）。
        interaction_cls_first (typing.Callable): 首层交互块类。
        num_interactions: 交互层数。
        num_elements: 元素数。
        hidden_irreps (Irreps | ChanneledIrreps | str | tuple): 隐藏表示。普通字符串将均匀实际 mul 解析为 C，显式通道保留
            基础副本，需满足各子模块通道匹配。
        MLP_irreps (Irreps | str): 读出头 MLP 标量 irreps。
        atomic_energies (torch.Tensor | numpy.ndarray | typing.Sequence): 原子能量表 `[H,E]`，单 head 可为 `[E]`。
        avg_num_neighbors: 邻居数归一化常数。
        atomic_numbers (typing.Sequence[int] | None): 元素原子序数列表（buffer）。
        correlation: 相关阶（int 或逐层 list）。
        gate (typing.Callable): 标量激活（`torch.nn.functional.silu`）。
        pair_repulsion (bool): 是否加入类型依赖 ZBL 排斥。
        apply_cutoff: 径向是否乘截断。
        use_reduced_cg (bool): 选择约简对称基或递归 CG 参数基。
        use_so3: 是否 SO(3)（无 parity）SH。
        use_agnostic_product: 所有 product-basis 使用单行共享权重。
        use_last_readout_only: 仅末层读出头。
        use_embedding_readout: 对联合嵌入后的节点标量增加图 baseline 读出。
        condition_specs (typing.Sequence[ConditionSpec] | None): 显式 ConditionSpec 序列；data["conditions"] 为规范输入。
        distance_transform (str): None、Agnesi 或 Soft 距离变换。
        edge_irreps (Irreps | ChanneledIrreps | str | tuple | None): 交互块线性升维目标（默认 hidden）。
        use_edge_irreps_first: 首层用标量 edge_irreps。
        radial_MLP (typing.Sequence[int] | None): 径向 MLP 维度。
        radial_type: 径向基类型。
        heads (typing.Sequence[str] | None): head 名列表。
        keep_last_layer_irreps: 保留末层完整 irreps。
        readout_cls (typing.Callable): 读出头类（默认 Nonlinear）。
        key_mapping: 默认键重映射。
    """

    def __init__(
        self,
        r_max: float,
        num_bessel: int,
        num_polynomial_cutoff: int,
        max_ell: int,
        interaction_cls=RealAgnosticResidualInteractionBlock,
        interaction_cls_first=RealAgnosticResidualInteractionBlock,
        num_interactions: int = 2,
        num_elements: int = 4,
        hidden_irreps="32x0e + 32x1o + 32x2e",
        MLP_irreps="32x0e",
        atomic_energies=None,
        avg_num_neighbors: float = 10.0,
        atomic_numbers=None,
        correlation: int = 3,
        gate=torch.nn.functional.silu,
        pair_repulsion: bool = False,
        apply_cutoff: bool = True,
        use_reduced_cg: bool = True,
        use_so3: bool = False,
        use_agnostic_product: bool = False,
        use_last_readout_only: bool = False,
        use_embedding_readout: bool = False,
        distance_transform: str = "None",
        edge_irreps=None,
        use_edge_irreps_first: bool = False,
        radial_MLP=None,
        radial_type: str = "bessel",
        heads=None,
        keep_last_layer_irreps: bool = False,
        readout_cls=NonLinearReadoutBlock,
        condition_specs=None,
        key_mapping: Optional[dict[str, str]] = None,
    ):
        super().__init__()

        self.register_buffer(
            "r_max", torch.tensor(r_max, dtype=torch.get_default_dtype())
        )
        self.register_buffer(
            "num_interactions", torch.tensor(num_interactions, dtype=torch.int64)
        )
        self.heads = heads if heads is not None else ["Default"]

        # 能量子模块（NequIP ``energy_model`` 同构，2026-08-13：组装
        # 嵌入/交互/读出 + 能量前向；ForceStressOutput 包装它——func 为
        # 独立子模块，dynamo 可 trace、无循环引用）。
        # The body has one registered owner at force_out.func.
        energy_model = _EnergyModel(
            r_max,
            num_bessel,
            num_polynomial_cutoff,
            max_ell,
            interaction_cls,
            interaction_cls_first,
            num_interactions,
            num_elements,
            hidden_irreps,
            MLP_irreps,
            atomic_energies,
            avg_num_neighbors,
            atomic_numbers,
            correlation,
            gate,
            apply_cutoff,
            use_so3,
            use_agnostic_product,
            use_last_readout_only,
            use_edge_irreps_first,
            edge_irreps,
            radial_MLP,
            radial_type,
            distance_transform,
            pair_repulsion,
            heads,
            keep_last_layer_irreps,
            readout_cls,
            use_reduced_cg,
            condition_specs,
            use_embedding_readout,
            key_mapping,
        )
        # 力/应力 = ForceStressOutput（nn/gradient.py 通用类，NequIP 同款）
        self.force_out = ForceStressOutput(
            energy_model, key_mapping=key_mapping, stress_limit=1e10, allow_unused=True
        )

    def forward(self, data: dict) -> dict:
        r"""在输入浅副本上准备位置梯度并执行能量及导数封装。

        Args:
            data (dict[str, torch.Tensor]): 规范 MACE 图及可选 head/conditions。

        Returns:
            dict[str, torch.Tensor]: 能量、中间特征及配置启用的物理导数。
        """
        # 确保 pos requires_grad（能量前向之前设置，梯度链完整）
        data = dict(data)
        data[self.force_out._keys["pos"]] = data[
            self.force_out._keys["pos"]
        ].requires_grad_(True)
        # 入口移除 edge_vectors（力走 pos 位移路径；energy_model 内部重算
        # 边向量——残留键会使 ForceStressOutput 误入 edge_forces 分支）
        data.pop(self.force_out._keys["edge_vectors"], None)
        return self.force_out(data)


class ScaleShiftMACE(MACE):
    r"""使用共享标量表对 MACE 交互能量作仿射读出。

    数学定义为

    $$
    \begin{gathered}
    E_b=\sum_{i:b(i)=b}\left[E_{z_i}^{0}+s_{h_i}[E_i^{pair}+\sum_k\operatorname{readout}_k(x_i^{(k)})]+b_{h_i}\right]+E_b^{embed}
    \end{gathered}
    $$

    E_embed 为联合条件读出启用时的额外图基线，关闭该配置时为零。

    $E_b^{embed}$ 表示配置联合嵌入读出时的额外图基线，未启用时取零。

    字典接口

    - 必需读取 `pos`、`node_attrs`、`edge_index`、`batch`、`ptr`、`cell`、`unit_shifts`。
    - 条件读取 可选固定键 `head` 指定逐图输出头。配置 joint_embedding 时必需固定键 `conditions`，内部键为 `condition_specs[*].name`。
    - 写入与输出 `node_features`、`edge_vectors`、`edge_lengths`、`edge_attrs`、`edge_embedding`、`total_energy`，固定键 `atomic_energy`、`contributions`、`node_feats`。独立 cutoff 分支写 `edge_cutoff`。交互产生的 `node_features_sc` 在能量流水线内消费后移除。 另写固定键 `interaction_energy`，外层写 `forces`、`virial`、`stress`。
    - 返回与副作用 入口及导数封装使用浅副本，返回完整中间字段和物理输出。
    - 字段命名 所列为默认实际键名，经过本模块 `key_mapping` 解析后使用。 缩放后的 `interaction_energy` 等能量明细为固定键。

    Args:
        atomic_inter_scale (float | typing.Sequence[float] | torch.Tensor): 标量或逐头交互缩放缓冲区。
        atomic_inter_shift (float | typing.Sequence[float] | torch.Tensor): 标量或逐头
            交互偏移，在汇总对势与读出交互项后逐节点应用一次。
        kwargs (object): MACE 的其他构造参数，包含显式输出头。

    Shape: 形状
        规范图生成常规物理输出与 interaction_energy (B,)。原子基线在缩放后
        添加。atomic_energy 为 float64，与来源双精度基线和双精度缩放交互能之和一致。
    """

    def __init__(self, atomic_inter_scale, atomic_inter_shift, **kwargs):
        super().__init__(**kwargs)
        from .blocks import ScaleShiftBlock

        self.force_out.func.scale_shift = ScaleShiftBlock(
            atomic_inter_scale, atomic_inter_shift
        )
