r"""DeePTB-E3（SLEM / LEM）完整等变紧束缚哈密顿量模型。

组合 `DeePTBSlemBackbone` / `DeePTBLemBackbone`、逐物种/逐键类型等变缩放平移
`DeePTBScaleShift` 与上三角轨道块 CG 逆展开读出 `DeePTBReadout`，严格对齐
`references/DeePTB` 中 `NNENV(embedding={"method": "slem"|"lem"}, prediction={"method": "e3tb"}, overlap=False)`。

对称性契约：
- 整网严格满足 $SO(3)$ / $SE(3)$ 旋转等变、全局平移不变与节点置换等变；
- 仅 `DeePTBSO2Linear` 内部使用无宇称 $SO(2)$ 复数混合，因而整网不满足空间反演 $-I$
  下的 $O(3)$ 等变（其余外围模块均为严格 $O(3)$ 等变）。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

from ....core import PerIrrepLinear, SphericalHarmonics
from ....core._indexing import gather_axis
from ....data.keys import (
    ATOM_TYPE_KEY,
    BATCH_KEY,
    CELL_KEY,
    EDGE_FEATURES_KEY,
    EDGE_INDEX_KEY,
    EDGE_MASK_KEY,
    NODE_FEATURES_KEY,
    POSITIONS_KEY,
    UNIT_SHIFTS_KEY,
)
from ....irreps import Irreps
from ....processing import edge_displacements, prepare_edge_domain
from .blocks import (
    DeePTBEdgeFrame,
    DeePTBInitLayer,
    DeePTBLemLayer,
    DeePTBReadout,
    DeePTBScaleShift,
    DeePTBSlemLayer,
)
from .orbitals import OrbitalPairSpec


def _resolve_orbital_spec(
    basis: Mapping[str, str | list[str]] | None,
    orbital_spec: OrbitalPairSpec | None,
    chemical_symbol_to_type: Mapping[str, int] | None = None,
) -> OrbitalPairSpec:
    if basis is not None:
        spec = OrbitalPairSpec(basis, chemical_symbol_to_type=chemical_symbol_to_type)
        if orbital_spec is not None and orbital_spec != spec:
            raise ValueError("Provided orbital_spec does not match basis")
        return spec
    if orbital_spec is None:
        raise ValueError("Either basis or orbital_spec must be provided")
    return orbital_spec


def _validate_hidden_irreps(
    irreps_hidden: Irreps | str, orbital_spec: OrbitalPairSpec
) -> Irreps:
    hidden = Irreps(irreps_hidden)
    if len(hidden) == 0 or not hidden.has_parity:
        raise ValueError("irreps_hidden must be non-empty O(3) irreps with parity")
    if hidden.get_mul(0, 1) == 0:
        raise ValueError("irreps_hidden must include even scalars '0e'")
    if hidden.lmax < orbital_spec.max_coupled_l:
        raise ValueError(
            f"irreps_hidden.lmax ({hidden.lmax}) must be >= orbital coupled lmax "
            f"({orbital_spec.max_coupled_l})"
        )
    if hidden.lmax > 8:
        raise ValueError(
            f"Polynomial SphericalHarmonics natively supports l_max <= 8; got {hidden.lmax}"
        )
    return hidden


class _DeePTBBackboneBase(nn.Module):
    """SLEM 与 LEM 骨干的共享几何准备、物种编码与边架逻辑。"""

    def __init__(
        self,
        *,
        orbital_spec: OrbitalPairSpec,
        irreps_hidden: Irreps,
        n_layers: int,
        r_max: float | int | Mapping[str, float],
        sh_normalized: bool,
        sh_normalization: str,
        universal: bool,
    ) -> None:
        super().__init__()
        if isinstance(n_layers, bool) or not isinstance(n_layers, int) or n_layers < 1:
            raise ValueError("n_layers must be a positive integer")
        self.orbital_spec = orbital_spec
        self.irreps_hidden = irreps_hidden
        self.n_layers = n_layers
        self.universal = bool(universal)
        self.num_species = orbital_spec.num_types
        self.n_atom = 95 if self.universal else self.num_species
        self.lmax = irreps_hidden.lmax
        self.irreps_sh = Irreps.spherical(self.lmax)
        self.orbpair_irreps = orbital_spec.orbpair_irreps

        self.sh = SphericalHarmonics(
            self.lmax,
            normalization=sh_normalization,
            normalize_input=sh_normalized,
            evaluation="polynomial",
        )
        self.edge_frame = DeePTBEdgeFrame(self.lmax)

        # Lookup buffers for atomic_numbers <-> species type indices
        max_z = max(orbital_spec.atomic_numbers)
        z_to_type = torch.full((max_z + 1,), -1, dtype=torch.long)
        for tid, z_val in enumerate(orbital_spec.atomic_numbers):
            z_to_type[z_val] = tid
        self.register_buffer("type_to_atomic_number", torch.tensor(orbital_spec.atomic_numbers, dtype=torch.long), persistent=False)
        self.register_buffer("atomic_number_to_type", z_to_type, persistent=False)

    def _prepare_graph_tensors(
        self, data: Mapping[str, torch.Tensor]
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        tuple[list[torch.Tensor], list[torch.Tensor]],
    ]:
        pos = data[POSITIONS_KEY]
        edge_index = data[EDGE_INDEX_KEY]

        if ATOM_TYPE_KEY in data:
            atom_types = data[ATOM_TYPE_KEY].reshape(-1).to(dtype=torch.long)
        elif "atomic_numbers" in data:
            z_in = data["atomic_numbers"].reshape(-1).to(dtype=torch.long)
            atom_types = gather_axis(self.atomic_number_to_type, z_in, dim=0)
        else:
            raise KeyError(
                f"Input data must contain {ATOM_TYPE_KEY!r} or 'atomic_numbers'"
            )

        edge_neighbor = edge_index[0]
        edge_center = edge_index[1]
        bond_types = (
            gather_axis(atom_types, edge_center, dim=0) * self.num_species
            + gather_axis(atom_types, edge_neighbor, dim=0)
        )

        if self.universal:
            z_vals = gather_axis(self.type_to_atomic_number, atom_types, dim=0)
            node_one_hot = F.one_hot(z_vals, num_classes=95).to(dtype=pos.dtype)
        else:
            node_one_hot = F.one_hot(atom_types, num_classes=self.n_atom).to(dtype=pos.dtype)

        has_pbc_cell = (
            CELL_KEY in data
            and UNIT_SHIFTS_KEY in data
            and data[CELL_KEY] is not None
            and data[UNIT_SHIFTS_KEY] is not None
        )
        if has_pbc_cell:
            edge_vec = edge_displacements(
                pos,
                edge_index,
                unit_shifts=data[UNIT_SHIFTS_KEY],
                cell=data[CELL_KEY],
                batch=data.get(BATCH_KEY),
            )
        else:
            edge_vec = edge_displacements(pos, edge_index)

        # equitorch edge_displacements = pos[dst] - pos[src] + shift @ cell;
        # negate to obtain center(dst) -> neighbor(src) vector matching DeePTB.
        rel_vec = -edge_vec
        edge_lengths = torch.linalg.vector_norm(rel_vec, dim=-1)
        edge_sh = self.sh(rel_vec)
        edge_frames = self.edge_frame(rel_vec)
        return (
            edge_index,
            atom_types,
            bond_types,
            node_one_hot,
            rel_vec,
            edge_lengths,
            edge_sh,
            edge_frames,
        )


class DeePTBSlemBackbone(_DeePTBBackboneBase):
    r"""SLEM（Strictly Localized Equivariant Message-passing）主干网络。

    严格复现 `dptb.nn.embedding.slem.Slem` 的 `InitLayer`、多层 `Layer`
    （`UpdateHidden` $\to$ `UpdateEdge` $\to$ `UpdateNode`）以及输出投影
    `out_node` / `out_edge`，全链路使用规范 `ir_mul` 布局与静态边掩码。

    Args:
        basis (Mapping[str, str | list[str]] | None): 化学符号到轨道基组映射。
        orbital_spec (OrbitalPairSpec | None): 可选预构造轨道规格（与 `basis` 二选一）。
        n_layers (int): SLEM 交互层数。
        n_radial_basis (int): 可训练 Bessel 径向基数目。
        r_max (float | int | Mapping[str, float]): 全局或逐物种截断半径。
        irreps_hidden (Irreps | str): 隐藏层的规范 $O(3)$ 不可约表示。
        avg_num_neighbors (float | Sequence[float] | None): 邻居数归一化常数，默认 `1.0`。
        r_start_cos_ratio (float): 余弦截断起始衰减比例。
        polynomial_cutoff_p (float): 多项式截断指数。
        cutoff_type (str): `"polynomial"` 或 `"cosine"`。
        env_embed_multiplicity (int): `InitLayer` 初始等变表示副本数。
        sh_normalized (bool): 是否单位化球谐输入向量。
        sh_normalization (str): 球谐归一化约定（`"component"` / `"norm"` / `"integral"`）。
        tp_radial_emb (bool): `DeePTBSO2Linear` 是否启用径向调制分支。
        tp_radial_channels (Sequence[int]): `DeePTBSO2Linear` 径向 MLP 隐藏通道。
        latent_channels (Sequence[int]): 标量潜变量 MLP 隐藏通道。
        latent_dim (int): 边标量潜变量宽度。
        res_update (bool): 是否启用可学习的归一化残差连接。
        res_update_ratios (float | Sequence[float] | None): 初始残差比例（`None` 对应 `0.5`）。
        res_update_ratios_learnable (bool): 残差比例是否可训练。
        universal (bool): `True` 使用 95 维原子序数独热编码，`False` 使用 `num_types` 维。
        chemical_symbol_to_type (Mapping[str, int] | None): 可选显式物种编号映射。

    Note:
        **对称性说明**：本主干严格满足 $SO(3)$ / $SE(3)$ 旋转等变、平移不变与节点置换等变；
        为保持与原版 DeePTB-E3 权重及数值等价，`DeePTBSO2Linear` 内部保留无宇称 $SO(2)$
        复数混合，因此整网不满足空间反演 $-I$ 下的 $O(3)$ 等变（其余外围模块均为 $O(3)$ 等变）。
    """

    def __init__(
        self,
        *,
        basis: Mapping[str, str | list[str]] | None = None,
        orbital_spec: OrbitalPairSpec | None = None,
        n_layers: int = 3,
        n_radial_basis: int = 10,
        r_max: float | int | Mapping[str, float] = 5.0,
        irreps_hidden: Irreps | str = "16x0e + 16x1o + 16x2e",
        avg_num_neighbors: float | Sequence[float] | None = 1.0,
        r_start_cos_ratio: float = 0.8,
        polynomial_cutoff_p: float = 6.0,
        cutoff_type: str = "polynomial",
        env_embed_multiplicity: int = 32,
        sh_normalized: bool = True,
        sh_normalization: str = "component",
        tp_radial_emb: bool = False,
        tp_radial_channels: Sequence[int] = (128, 128),
        latent_channels: Sequence[int] = (128, 128),
        latent_dim: int = 128,
        res_update: bool = True,
        res_update_ratios: float | Sequence[float] | None = None,
        res_update_ratios_learnable: bool = False,
        universal: bool = False,
        chemical_symbol_to_type: Mapping[str, int] | None = None,
    ) -> None:
        spec = _resolve_orbital_spec(basis, orbital_spec, chemical_symbol_to_type)
        hidden = _validate_hidden_irreps(irreps_hidden, spec)
        super().__init__(
            orbital_spec=spec,
            irreps_hidden=hidden,
            n_layers=n_layers,
            r_max=r_max,
            sh_normalized=sh_normalized,
            sh_normalization=sh_normalization,
            universal=universal,
        )
        self.latent_dim = int(latent_dim)
        self.init_layer = DeePTBInitLayer(
            num_types=self.n_atom,
            n_radial_basis=n_radial_basis,
            r_max=r_max,
            irreps_sh=self.irreps_sh,
            orbital_spec=spec,
            avg_num_neighbors=avg_num_neighbors,
            env_embed_multiplicity=env_embed_multiplicity,
            two_body_latent_channels=latent_channels,
            latent_dim=latent_dim,
            r_start_cos_ratio=r_start_cos_ratio,
            polynomial_cutoff_p=polynomial_cutoff_p,
            cutoff_type=cutoff_type,
            with_hidden=True,
        )

        layers: list[DeePTBSlemLayer] = []
        for idx in range(n_layers):
            irreps_in = self.init_layer.irreps_out if idx == 0 else hidden
            irreps_hidden_in = self.init_layer.irreps_out if idx == 0 else hidden
            irreps_out = self.orbpair_irreps if idx == n_layers - 1 else hidden
            layers.append(
                DeePTBSlemLayer(
                    num_types=self.n_atom,
                    avg_num_neighbors=avg_num_neighbors,
                    irreps_in=irreps_in,
                    irreps_out=irreps_out,
                    irreps_hidden_in=irreps_hidden_in,
                    irreps_hidden_out=hidden,
                    tp_radial_emb=tp_radial_emb,
                    tp_radial_channels=tp_radial_channels,
                    latent_channels=latent_channels,
                    latent_dim=latent_dim,
                    res_update=res_update,
                    res_update_ratios=res_update_ratios,
                    res_update_ratios_learnable=res_update_ratios_learnable,
                )
            )
        self.layers = nn.ModuleList(layers)

        final_irreps = self.layers[-1].irreps_out
        self.out_node = PerIrrepLinear(
            final_irreps,
            self.orbpair_irreps,
            bias=True,
            channel_normalize=True,
        )
        self.out_edge = PerIrrepLinear(
            final_irreps,
            self.orbpair_irreps,
            bias=True,
            channel_normalize=True,
        )

    def forward(
        self, data: Mapping[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""前向计算规范 `ir_mul` 节点/边耦合 RME、有效边掩码与类型索引。"""
        (
            edge_index,
            atom_types,
            bond_types,
            node_one_hot,
            _rel_vec,
            edge_lengths,
            edge_sh,
            edge_frames,
        ) = self._prepare_graph_tensors(data)

        (
            latents,
            node_features,
            edge_features,
            hidden_features,
            cutoff_coeffs,
            edge_mask,
        ) = self.init_layer(
            edge_index, atom_types, bond_types, edge_sh, edge_lengths, node_one_hot
        )

        for i, layer in enumerate(self.layers):
            _ = i
            latents, hidden_features, node_features, edge_features = layer(
                latents,
                node_features,
                hidden_features,
                edge_features,
                node_one_hot,
                edge_index,
                edge_frames,
                atom_types,
                cutoff_coeffs,
                edge_mask,
            )

        node_out = self.out_node(node_features)
        edge_out = self.out_edge(edge_features)
        edge_out = torch.where(edge_mask.unsqueeze(-1), edge_out, torch.zeros_like(edge_out))
        return node_out, edge_out, edge_mask, atom_types, bond_types, latents


class DeePTBLemBackbone(_DeePTBBackboneBase):
    r"""LEM（Localized Equivariant Message-passing）主干网络。

    严格复现 `dptb.nn.embedding.lem.Lem`，与 `DeePTBSlemBackbone` 共享全部基础原语，
    省去独立 `hidden_features` 分支，每层依次执行 `UpdateEdge` 与 `UpdateNode`。

    Args:
        basis (Mapping[str, str | list[str]] | None): 化学符号到轨道基组映射。
        orbital_spec (OrbitalPairSpec | None): 可选预构造轨道规格（与 `basis` 二选一）。
        n_layers (int): LEM 交互层数。
        n_radial_basis (int): 可训练 Bessel 径向基数目。
        r_max (float | int | Mapping[str, float]): 全局或逐物种截断半径。
        irreps_hidden (Irreps | str): 隐藏层的规范 $O(3)$ 不可约表示。
        avg_num_neighbors (float | Sequence[float] | None): 邻居数归一化常数，默认 `1.0`。
        r_start_cos_ratio (float): 余弦截断起始衰减比例。
        polynomial_cutoff_p (float): 多项式截断指数。
        cutoff_type (str): `"polynomial"` 或 `"cosine"`。
        env_embed_multiplicity (int): `InitLayer` 初始等变表示副本数。
        sh_normalized (bool): 是否单位化球谐输入向量。
        sh_normalization (str): 球谐归一化约定。
        tp_radial_emb (bool): `DeePTBSO2Linear` 是否启用径向调制分支。
        tp_radial_channels (Sequence[int]): `DeePTBSO2Linear` 径向 MLP 隐藏通道。
        latent_channels (Sequence[int]): 标量潜变量 MLP 隐藏通道。
        latent_dim (int): 边标量潜变量宽度。
        res_update (bool): 是否启用可学习的归一化残差连接。
        res_update_ratios (float | Sequence[float] | None): 初始残差比例。
        res_update_ratios_learnable (bool): 残差比例是否可训练。
        universal (bool): `True` 使用 95 维原子序数独热编码，`False` 使用 `num_types` 维。
        chemical_symbol_to_type (Mapping[str, int] | None): 可选显式物种编号映射。

    Note:
        **对称性说明**：本主干严格满足 $SO(3)$ / $SE(3)$ 旋转等变、平移不变与节点置换等变；
        为保持与原版 DeePTB-E3 权重及数值等价，`DeePTBSO2Linear` 内部保留无宇称 $SO(2)$
        复数混合，因此整网不满足空间反演 $-I$ 下的 $O(3)$ 等变（其余外围模块均为 $O(3)$ 等变）。
    """

    def __init__(
        self,
        *,
        basis: Mapping[str, str | list[str]] | None = None,
        orbital_spec: OrbitalPairSpec | None = None,
        n_layers: int = 3,
        n_radial_basis: int = 10,
        r_max: float | int | Mapping[str, float] = 5.0,
        irreps_hidden: Irreps | str = "16x0e + 16x1o + 16x2e",
        avg_num_neighbors: float | Sequence[float] | None = 1.0,
        r_start_cos_ratio: float = 0.8,
        polynomial_cutoff_p: float = 6.0,
        cutoff_type: str = "polynomial",
        env_embed_multiplicity: int = 32,
        sh_normalized: bool = True,
        sh_normalization: str = "component",
        tp_radial_emb: bool = False,
        tp_radial_channels: Sequence[int] = (128, 128),
        latent_channels: Sequence[int] = (128, 128),
        latent_dim: int = 128,
        res_update: bool = True,
        res_update_ratios: float | Sequence[float] | None = None,
        res_update_ratios_learnable: bool = False,
        universal: bool = False,
        chemical_symbol_to_type: Mapping[str, int] | None = None,
    ) -> None:
        spec = _resolve_orbital_spec(basis, orbital_spec, chemical_symbol_to_type)
        hidden = _validate_hidden_irreps(irreps_hidden, spec)
        super().__init__(
            orbital_spec=spec,
            irreps_hidden=hidden,
            n_layers=n_layers,
            r_max=r_max,
            sh_normalized=sh_normalized,
            sh_normalization=sh_normalization,
            universal=universal,
        )
        self.latent_dim = int(latent_dim)
        self.init_layer = DeePTBInitLayer(
            num_types=self.n_atom,
            n_radial_basis=n_radial_basis,
            r_max=r_max,
            irreps_sh=self.irreps_sh,
            orbital_spec=spec,
            avg_num_neighbors=avg_num_neighbors,
            env_embed_multiplicity=env_embed_multiplicity,
            two_body_latent_channels=latent_channels,
            latent_dim=latent_dim,
            r_start_cos_ratio=r_start_cos_ratio,
            polynomial_cutoff_p=polynomial_cutoff_p,
            cutoff_type=cutoff_type,
            with_hidden=False,
        )

        layers: list[DeePTBLemLayer] = []
        for idx in range(n_layers):
            irreps_in = self.init_layer.irreps_out if idx == 0 else hidden
            irreps_out = self.orbpair_irreps if idx == n_layers - 1 else hidden
            layers.append(
                DeePTBLemLayer(
                    num_types=self.n_atom,
                    avg_num_neighbors=avg_num_neighbors,
                    irreps_in=irreps_in,
                    irreps_out=irreps_out,
                    tp_radial_emb=tp_radial_emb,
                    tp_radial_channels=tp_radial_channels,
                    latent_channels=latent_channels,
                    latent_dim=latent_dim,
                    res_update=res_update,
                    res_update_ratios=res_update_ratios,
                    res_update_ratios_learnable=res_update_ratios_learnable,
                )
            )
        self.layers = nn.ModuleList(layers)

        final_irreps = self.layers[-1].irreps_out
        self.out_node = PerIrrepLinear(
            final_irreps,
            self.orbpair_irreps,
            bias=True,
            channel_normalize=True,
        )
        self.out_edge = PerIrrepLinear(
            final_irreps,
            self.orbpair_irreps,
            bias=True,
            channel_normalize=True,
        )

    def forward(
        self, data: Mapping[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""前向计算规范 `ir_mul` 节点/边耦合 RME、有效边掩码与类型索引。"""
        (
            edge_index,
            atom_types,
            bond_types,
            node_one_hot,
            _rel_vec,
            edge_lengths,
            edge_sh,
            edge_frames,
        ) = self._prepare_graph_tensors(data)

        (
            latents,
            node_features,
            edge_features,
            cutoff_coeffs,
            edge_mask,
        ) = self.init_layer(
            edge_index, atom_types, bond_types, edge_sh, edge_lengths, node_one_hot
        )

        for i, layer in enumerate(self.layers):
            _ = i
            latents, node_features, edge_features = layer(
                latents,
                node_features,
                edge_features,
                node_one_hot,
                edge_index,
                edge_frames,
                atom_types,
                cutoff_coeffs,
                edge_mask,
            )

        node_out = self.out_node(node_features)
        edge_out = self.out_edge(edge_features)
        edge_out = torch.where(edge_mask.unsqueeze(-1), edge_out, torch.zeros_like(edge_out))
        return node_out, edge_out, edge_mask, atom_types, bond_types, latents


class DeePTBE3(nn.Module):
    r"""DeePTB-E3 等变紧束缚哈密顿量整网（支持 SLEM / LEM 骨干与 RME / 轨道块读出）。

    模型顺序组合以下三段：
    1. 等变主干 `DeePTBSlemBackbone`（`backbone="slem"`）或 `DeePTBLemBackbone`（`backbone="lem"`）；
    2. 逐物种节点缩放平移 `node_scale_shift` 与逐有向键类型边缩放平移 `edge_scale_shift`；
    3. 轨道 CG 逆展开读出 `DeePTBReadout`（`factorize=True` 输出上三角展开轨道块，
       `factorize=False` 输出规范 `ir_mul` 耦合 RME）。

    $$
    \bigl(r^{\mathrm{node}}, r^{\mathrm{edge}}\bigr) = \operatorname{ScaleShift}\!\bigl(\operatorname{Backbone}(\mathcal{G})\bigr),
    \qquad
    \bigl(H^{\mathrm{node}}, H^{\mathrm{edge}}\bigr) = \operatorname{Readout}\!\bigl(r^{\mathrm{node}}, r^{\mathrm{edge}}\bigr).
    $$

    字典接口：
    - 输入读取 `pos` `(N, 3)`、`edge_index` `(2, E)`（规范 `[src, dst]`，`dst` 为中心节点与聚合目标）、
      `atom_types` `(N,)`（或 `atomic_numbers` `(N,)`），周期图另读 `cell` 与 `unit_shifts`（批图含 `batch`）；
    - 若输入缺少 `edge_index`，`prepare(data)` 通过 `equitorch.processing.prepare_edge_domain` 构建图域；
    - 返回仅含输出字段的新字典（不修改输入字典）：
      `node_features` `(N, D_RME)`、`edge_features` `(E, D_RME)`、`edge_mask` `(E,)`、`edge_index` `(2, E)`
      （周期输入附带 `unit_shifts`）。

    Args:
        basis (Mapping[str, str | list[str]] | None): 化学符号到轨道基组映射（支持 `s..g` 轨道）。
        orbital_spec (OrbitalPairSpec | None): 可选预构造 `OrbitalPairSpec`。
        backbone (str): `"slem"` 或 `"lem"`。
        n_layers (int): 消息传递层数。
        n_radial_basis (int): Bessel 径向基数。
        r_max (float | int | Mapping[str, float]): 全局或逐物种截断半径。
        irreps_hidden (Irreps | str): 隐藏层规范 $O(3)$ 不可约表示。
        avg_num_neighbors (float | Sequence[float] | None): 邻居数归一化常数。
        r_start_cos_ratio (float): 余弦截断起始衰减比例。
        polynomial_cutoff_p (float): 多项式截断指数。
        cutoff_type (str): `"polynomial"` 或 `"cosine"`。
        env_embed_multiplicity (int): 初始环境嵌入副本数。
        sh_normalized (bool): 球谐是否归一化方向向量。
        sh_normalization (str): 球谐归一化约定。
        tp_radial_emb (bool): `DeePTBSO2Linear` 是否启用径向调制分支。
        tp_radial_channels (Sequence[int]): 径向调制 MLP 隐藏宽度。
        latent_channels (Sequence[int]): 潜变量 MLP 隐藏宽度。
        latent_dim (int): 边标量潜变量宽度。
        res_update (bool): 是否启用残差更新。
        res_update_ratios (float | Sequence[float] | None): 初始残差比例。
        res_update_ratios_learnable (bool): 残差比例是否可学习。
        universal (bool): 是否启用 95 维原子序数通用编码。
        scales_trainable (bool): 输出缩放系数是否可学习。
        shifts_trainable (bool): 输出 `0e` 平移系数是否可学习。
        factorize (bool): `True` 输出 CG 逆展开轨道块（对齐原版 `transform=True`），
            `False` 输出规范 `ir_mul` 耦合 RME（对齐原版 `transform=False`）。
        chemical_symbol_to_type (Mapping[str, int] | None): 可选显式物种编号映射。

    Note:
        **对称性说明**：整网严格满足 $SO(3)$ / $SE(3)$ 等变、全局平移不变与节点置换等变；
        为保持与原版 DeePTB-E3 权重及数值等价，`DeePTBSO2Linear` 保留无宇称 $SO(2)$
        复数混合，因此不满足空间反演 $-I$ 下的 $O(3)$ 等变（其余外围模块均为严格 $O(3)$ 等变）。
    """

    def __init__(
        self,
        *,
        basis: Mapping[str, str | list[str]] | None = None,
        orbital_spec: OrbitalPairSpec | None = None,
        backbone: str = "slem",
        n_layers: int = 3,
        n_radial_basis: int = 10,
        r_max: float | int | Mapping[str, float] = 5.0,
        irreps_hidden: Irreps | str = "16x0e + 16x1o + 16x2e",
        avg_num_neighbors: float | Sequence[float] | None = 1.0,
        r_start_cos_ratio: float = 0.8,
        polynomial_cutoff_p: float = 6.0,
        cutoff_type: str = "polynomial",
        env_embed_multiplicity: int = 32,
        sh_normalized: bool = True,
        sh_normalization: str = "component",
        tp_radial_emb: bool = False,
        tp_radial_channels: Sequence[int] = (128, 128),
        latent_channels: Sequence[int] = (128, 128),
        latent_dim: int = 128,
        res_update: bool = True,
        res_update_ratios: float | Sequence[float] | None = None,
        res_update_ratios_learnable: bool = False,
        universal: bool = False,
        scales_trainable: bool = False,
        shifts_trainable: bool = False,
        factorize: bool = True,
        chemical_symbol_to_type: Mapping[str, int] | None = None,
    ) -> None:
        super().__init__()
        if backbone not in ("slem", "lem"):
            raise ValueError(f"Unsupported backbone {backbone!r}; expected 'slem' or 'lem'")
        spec = _resolve_orbital_spec(basis, orbital_spec, chemical_symbol_to_type)
        self.orbital_spec = spec
        self.backbone_type = backbone
        self.factorize = bool(factorize)

        backbone_cls = DeePTBSlemBackbone if backbone == "slem" else DeePTBLemBackbone
        self.backbone: DeePTBSlemBackbone | DeePTBLemBackbone = backbone_cls(
            orbital_spec=spec,
            n_layers=n_layers,
            n_radial_basis=n_radial_basis,
            r_max=r_max,
            irreps_hidden=irreps_hidden,
            avg_num_neighbors=avg_num_neighbors,
            r_start_cos_ratio=r_start_cos_ratio,
            polynomial_cutoff_p=polynomial_cutoff_p,
            cutoff_type=cutoff_type,
            env_embed_multiplicity=env_embed_multiplicity,
            sh_normalized=sh_normalized,
            sh_normalization=sh_normalization,
            tp_radial_emb=tp_radial_emb,
            tp_radial_channels=tp_radial_channels,
            latent_channels=latent_channels,
            latent_dim=latent_dim,
            res_update=res_update,
            res_update_ratios=res_update_ratios,
            res_update_ratios_learnable=res_update_ratios_learnable,
            universal=universal,
        )
        self.cutoff_radius = self.backbone.init_layer.r_max

        self.node_scale_shift = DeePTBScaleShift(
            num_entries=spec.num_types,
            irreps_in=spec.orbpair_irreps,
            scales=1.0,
            shifts=0.0,
            scales_trainable=scales_trainable,
            shifts_trainable=shifts_trainable,
        )
        self.edge_scale_shift = DeePTBScaleShift(
            num_entries=spec.num_types * spec.num_types,
            irreps_in=spec.orbpair_irreps,
            scales=1.0,
            shifts=0.0,
            scales_trainable=scales_trainable,
            shifts_trainable=shifts_trainable,
        )
        self.readout = DeePTBReadout(spec, factorize=self.factorize)

        self.config: dict[str, Any] = dict(
            basis=spec.basis,
            backbone=backbone,
            n_layers=n_layers,
            n_radial_basis=n_radial_basis,
            r_max=dict(r_max) if isinstance(r_max, Mapping) else float(r_max),
            irreps_hidden=str(self.backbone.irreps_hidden),
            avg_num_neighbors=avg_num_neighbors,
            r_start_cos_ratio=r_start_cos_ratio,
            polynomial_cutoff_p=polynomial_cutoff_p,
            cutoff_type=cutoff_type,
            env_embed_multiplicity=env_embed_multiplicity,
            sh_normalized=sh_normalized,
            sh_normalization=sh_normalization,
            tp_radial_emb=tp_radial_emb,
            tp_radial_channels=list(tp_radial_channels),
            latent_channels=list(latent_channels),
            latent_dim=latent_dim,
            res_update=res_update,
            res_update_ratios=res_update_ratios,
            res_update_ratios_learnable=res_update_ratios_learnable,
            universal=universal,
            scales_trainable=scales_trainable,
            shifts_trainable=shifts_trainable,
            factorize=self.factorize,
        )

    def prepare(self, data: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        r"""准备缺失的邻居边域并保留原始坐标/晶胞自动微分连接。"""
        return prepare_edge_domain(
            dict(data),
            self.cutoff_radius,
            allow_atoms_alias=False,
        )

    def forward(self, data: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        r"""前向预测紧束缚哈密顿量节点/边轨道块或耦合 RME。"""
        if EDGE_INDEX_KEY not in data:
            data = self.prepare(data)
        node_rme, edge_rme, edge_mask, atom_types, bond_types, _latents = self.backbone(data)
        node_rme = self.node_scale_shift(node_rme, atom_types)
        edge_rme = self.edge_scale_shift(edge_rme, bond_types, mask=edge_mask)
        node_out, edge_out = self.readout(node_rme, edge_rme)

        result: dict[str, torch.Tensor] = {
            NODE_FEATURES_KEY: node_out,
            EDGE_FEATURES_KEY: edge_out,
            EDGE_MASK_KEY: edge_mask,
            EDGE_INDEX_KEY: data[EDGE_INDEX_KEY],
        }
        if UNIT_SHIFTS_KEY in data and data[UNIT_SHIFTS_KEY] is not None:
            result[UNIT_SHIFTS_KEY] = data[UNIT_SHIFTS_KEY]
        return result


def unpack_upper_triangular_blocks(
    packed: torch.Tensor,
    orbital_spec: OrbitalPairSpec,
    *,
    symmetrize: bool = False,
) -> torch.Tensor:
    r"""将上三角展开轨道块 `(M, D_RME)` 解包为公共基组方阵 `(M, N_orb, N_orb)`。

    Args:
        packed (torch.Tensor): `DeePTBReadout(factorize=True)` 输出的上三角轨道块。
        orbital_spec (OrbitalPairSpec): 对应的轨道基组规格。
        symmetrize (bool): `True` 时将非对角块镜像填充至下三角（常用于现场 onsite 块）。

    Returns:
        torch.Tensor: 形状 `(M, full_basis_norb, full_basis_norb)` 的轨道块矩阵。
    """
    m_count = packed.shape[0]
    norb = orbital_spec.full_basis_norb
    mat = packed.new_zeros((m_count, norb, norb))
    for i_idx, io in enumerate(orbital_spec.full_basis):
        sli_i = orbital_spec.full_orbital_maps[io]
        d1 = sli_i.stop - sli_i.start
        for jo in orbital_spec.full_basis[i_idx:]:
            sli_j = orbital_spec.full_orbital_maps[jo]
            d2 = sli_j.stop - sli_j.start
            sli_pair = orbital_spec.orbpair_maps[f"{io}-{jo}"]
            block = packed[:, sli_pair].reshape(m_count, d1, d2)
            mat[:, sli_i, sli_j] = block
            if symmetrize and io != jo:
                mat[:, sli_j, sli_i] = block.transpose(-1, -2)
    return mat
