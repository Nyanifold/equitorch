r"""UMA 的局部双卷积与全局前馈双残差块。

来源为 fairchem/core/models/uma/escn_md_block.py。共享对齐、SO(2)线性、
门/网格和节点归约按显式SphericalLayout连接。
"""

from __future__ import annotations

from ....irreps import Irreps, ChanneledIrreps

from ....irreps import SphericalLayout

import copy
from typing import Literal

import torch
import torch.nn as nn

from ....core.scatter import ScatterSum
from ....core.o2_o3 import SO2AlignedToSO3, SO3ToSO2Aligned
from ....core.spherical_grid import ToSphericalGrid
from ...gating import SphericalGate
from ...execution import checkpoint_call
from .activation import make_grid_activation
from .common import _coefficient_layout
from .layer_norm import get_normalization_layer
from .mole import capture_mole_routing, mole_routing_scope
from ..._aligned_execution import (
    validate_aligned_execution,
    gather_aligned_pair,
    inverse_aligned_edges,
)
from .so2_layers import SO2_Convolution
from .so3 import SO3_Linear


class Edgewise(torch.nn.Module):
    r"""组合端点对齐、双SO(2)卷积、局部非线性与目标归约。

    $$
     y_i=\sum_{e:t(e)=i}\overline D_e^{-1}
     L_2^{SO(2)}\mathcal A\!\left(L_1^{SO(2)}P_MD_e[x_s\oplus x_t];r_e\right).
    $$

    包络已包含在传入的逆旋转中，检查点按边分块，节点输出相加。

    Args:
        sphere_channels (int): 节点通道C，端点拼接为2*C。
        hidden_channels (int): 局部隐藏通道。
        lmax (int): 全局最高阶L。
        mmax (int): 局部最高频率M。
        edge_channels_list (list[int]): 径向网络输入/隐藏宽度。
        coefficient_layout (SphericalLayout): 每阶单副本、统一截断的m_block布局。
        activation_checkpoint_chunk_size (int | None): 边重计算块大小。
        radial_execution (str): serial读取原始边标量，其余读取预计算门。
        so2_weight_state (str): live或分离快照。
        aligned_execution (str): torch或已满足布局要求的triton_l2。
        act_type (str): gate或s2。
        grid_resolution (int | None): s2的网格采样分辨率。

    Shape:
        x(N,D,C)、x_edge(E,I或G)、edge_index(2,E)、正旋转(E,D_M,D)与
        加权逆旋转(E,D,D_M)生成(N,D,C)节点增量。node_offset平移目标索引域。
    """

    def __init__(
        self,
        sphere_channels: int,
        hidden_channels: int,
        lmax: int,
        mmax: int,
        edge_channels_list: list[int],
        coefficient_layout: SphericalLayout,
        activation_checkpoint_chunk_size: int | None,
        radial_execution: str = "serial",
        so2_weight_state: str = "live",
        aligned_execution: str = "torch",
        act_type: Literal["gate", "s2"] = "gate",
        grid_resolution: int | None = None,
    ):
        super().__init__()

        self.sphere_channels = sphere_channels
        self.hidden_channels = hidden_channels
        self.lmax = lmax
        self.mmax = mmax
        self.activation_checkpoint_chunk_size = activation_checkpoint_chunk_size
        if radial_execution not in ("serial", "batched", "snapshot"):
            raise ValueError("radial_execution must be serial or batched or snapshot")

        self.coefficient_layout = _coefficient_layout(coefficient_layout, lmax, mmax)
        self.act_type = act_type
        self.grid_resolution = grid_resolution

        # equitorch 范式：Wigner 保持 dense rectangular l-major；l↔m 置换
        # 由 SO3ToSO2Aligned / SO2AlignedToSO3 原语完成（EqV2 同款）。
        _so3_irreps = Irreps(self.lmax)
        self.align = SO3ToSO2Aligned(
            ChanneledIrreps(_so3_irreps, 2 * self.sphere_channels), self.mmax
        )
        self.align_inv = SO2AlignedToSO3(
            ChanneledIrreps(_so3_irreps, self.sphere_channels), self.mmax
        )
        validate_aligned_execution(self.align, aligned_execution)
        validate_aligned_execution(self.align_inv, aligned_execution)
        self.aligned_execution = aligned_execution
        self.scatter = ScatterSum()

        if self.act_type == "gate":
            # 边侧 gate 直接消费 m-block 特征；门控值展开到 SO(2) 布局，
            # 无需把特征重排回 l-major。
            self.act = SphericalGate(
                lmax=self.lmax,
                mmax=self.mmax,
                num_channels=self.hidden_channels,
                order="m_block",
            )
            extra_m0_output_channels = self.lmax * self.hidden_channels
        elif self.act_type == "s2":
            # S² 也直接消费 m-block：网格矩阵在构造期按基函数次序重排
            self.act = make_grid_activation(
                separable=True,
                lmax=self.lmax,
                mmax=self.mmax,
                grid_resolution=self.grid_resolution,
                order="m_block",
            )
            extra_m0_output_channels = self.hidden_channels
        else:
            raise ValueError(f"Unknown activation type {self.act_type}")

        self.so2_conv_1 = SO2_Convolution(
            2 * self.sphere_channels,
            self.hidden_channels,
            self.lmax,
            self.mmax,
            self.coefficient_layout,
            internal_weights=False,
            edge_channels_list=copy.deepcopy(edge_channels_list),
            extra_m0_output_channels=extra_m0_output_channels,
            radial_input="raw" if radial_execution == "serial" else "precomputed",
            weight_state=so2_weight_state,
        )
        self.so2_conv_2 = SO2_Convolution(
            self.hidden_channels,
            self.sphere_channels,
            self.lmax,
            self.mmax,
            self.coefficient_layout,
            internal_weights=True,
            edge_channels_list=None,
            extra_m0_output_channels=None,
            weight_state=so2_weight_state,
        )

    def forward(
        self,
        x,
        x_edge,
        edge_index,
        wigner,
        wigner_inv_envelope,
        total_atoms_across_gp_ranks,
        node_offset: int = 0,
    ):
        x_full = x
        routing = capture_mole_routing(self)

        if self.activation_checkpoint_chunk_size is None:
            return self.forward_chunk(
                x_full,
                x.shape[0],
                x_edge,
                edge_index,
                wigner,
                wigner_inv_envelope,
                node_offset,
                routing=routing,
            )
        edge_index_partitions = edge_index.split(
            self.activation_checkpoint_chunk_size, dim=1
        )
        wigner_partitions = wigner.split(self.activation_checkpoint_chunk_size, dim=0)
        wigner_inv_partitions = wigner_inv_envelope.split(
            self.activation_checkpoint_chunk_size, dim=0
        )
        x_edge_partitions = x_edge.split(self.activation_checkpoint_chunk_size, dim=0)
        new_embeddings = []
        ac_mole_start_idx = 0

        for idx in range(len(edge_index_partitions)):
            args = (
                x_full,
                x.shape[0],
                x_edge_partitions[idx],
                edge_index_partitions[idx],
                wigner_partitions[idx],
                wigner_inv_partitions[idx],
                node_offset,
            )
            if routing and torch.compiler.is_compiling():
                # Bind outside the checkpoint HOP. Its pure tensor graph lifts
                # the current coefficients/partitions into explicit saved inputs.
                with mole_routing_scope(routing, start=ac_mole_start_idx):
                    value = checkpoint_call(self._compute_chunk, *args)
            else:
                value = checkpoint_call(
                    self.forward_chunk, *args, ac_mole_start_idx, routing=routing
                )
            new_embeddings.append(value)
            ac_mole_start_idx += edge_index_partitions[idx].shape[1]

            if len(new_embeddings) > 8:
                new_embeddings = [torch.stack(new_embeddings).sum(axis=0)]
        return torch.stack(new_embeddings).sum(axis=0)

    def forward_chunk(
        self,
        x_full,
        x_original_shape,
        x_edge,
        edge_index,
        wigner,
        wigner_inv_envelope,
        node_offset: int = 0,
        ac_mole_start_idx: int = 0,
        *,
        routing,
    ):
        r"""按显式前向专属路由处理一个边块。

        Args:
            x_full (torch.Tensor): 节点系数 (N,D,C)。
            x_original_shape (int): 输出节点数 N。
            x_edge (torch.Tensor): 当前块的不变径向特征。
            edge_index (torch.Tensor): 当前规范边索引 (2,E_chunk)。
            wigner (torch.Tensor): 当前块的正向旋转矩阵。
            wigner_inv_envelope (torch.Tensor): 包络加权逆向旋转矩阵。
            node_offset: 目标节点域偏移。
            ac_mole_start_idx: 已捕获边划分中的块偏移。
            routing (typing.Sequence[equitorch.nn.models.fairchem.mole.MOLERouting]): 捕获的路由绑定，普通投影为空。

        Returns:
            torch.Tensor: 节点更新 (N,D,C)，各退出路径均恢复调用方路由状态。
        """
        if not routing:
            return self._compute_chunk(
                x_full,
                x_original_shape,
                x_edge,
                edge_index,
                wigner,
                wigner_inv_envelope,
                node_offset,
            )
        with mole_routing_scope(routing, start=ac_mole_start_idx):
            return self._compute_chunk(
                x_full,
                x_original_shape,
                x_edge,
                edge_index,
                wigner,
                wigner_inv_envelope,
                node_offset,
            )

    def _compute_chunk(
        self,
        x_full,
        x_original_shape,
        x_edge,
        edge_index,
        wigner,
        wigner_inv_envelope,
        node_offset,
    ):

        x_message = gather_aligned_pair(
            self.align, x_full, edge_index, wigner, execution=self.aligned_execution
        )

        x_message, x_0_gating = self.so2_conv_1(x_message, x_edge)

        # gate / S² 均已按 m-block 布局实现：门控值或网格基函数在构造期
        # 完成重排，forward 零特征重排。
        if self.act_type == "gate":
            x_message = self.act(
                x_message, x_0_gating.unflatten(-1, (self.lmax, self.hidden_channels))
            )
        else:
            x_message = self.act(x_message, scalars=x_0_gating.unsqueeze(-2))

        x_message = self.so2_conv_2(x_message)

        # m-block -> 逆旋转到全 l-major
        x_message_full = inverse_aligned_edges(
            self.align_inv,
            x_message,
            wigner_inv_envelope,
            execution=self.aligned_execution,
        )
        new_embedding = self.scatter(
            x_message_full, edge_index[1] - node_offset, num_nodes=x_original_shape
        )

        return new_embedding


class SpectralAtomwise(torch.nn.Module):
    r"""用逐阶通道线性和零阶生成的门更新完整节点表示。

    $$
     y=L_2\operatorname{Gate}(L_1x;\operatorname{scalar\_mlp}(x^{(0)})).
    $$

    Args:
        sphere_channels (int): 节点输入/输出通道C。
        hidden_channels (int): 中间通道H。
        lmax (int): 最高节点阶L。
        mmax (int): 保存的局部配置，谱域节点操作覆盖完整L。

    Shape:
        输入及输出(N,(L+1)^2,C)，门标量(N,L,H)从输入零阶生成。
    """

    def __init__(
        self,
        sphere_channels: int,
        hidden_channels: int,
        lmax: int,
        mmax: int,
    ):
        super().__init__()
        self.sphere_channels = sphere_channels
        self.hidden_channels = hidden_channels
        self.lmax = lmax
        self.mmax = mmax

        self.scalar_mlp = nn.Sequential(
            nn.Linear(
                self.sphere_channels,
                self.lmax * self.hidden_channels,
                bias=True,
            ),
            nn.SiLU(),
        )

        self.so3_linear_1 = SO3_Linear(
            self.sphere_channels, self.hidden_channels, lmax=self.lmax
        )
        self.act = SphericalGate(
            lmax=self.lmax, mmax=self.lmax, num_channels=self.hidden_channels
        )
        self.so3_linear_2 = SO3_Linear(
            self.hidden_channels, self.sphere_channels, lmax=self.lmax
        )

    def forward(self, x):
        gating_scalars = self.scalar_mlp(x.narrow(1, 0, 1))
        x = self.so3_linear_1(x)
        x = self.act(
            x,
            gating_scalars.squeeze(1).unflatten(-1, (self.lmax, self.hidden_channels)),
        )
        x = self.so3_linear_2(x)
        return x


class GridAtomwise(torch.nn.Module):
    r"""在来源固定基的完整球面网格上执行通道MLP。

    $$
     y=A\operatorname{MLP}(Sx).
    $$

    投影采用integral归一化、e3nn尺度和等角采样。规范到来源的固定基在
    构造时吸收入S/A。MLP为三层无偏置通道线性及两次SiLU。

    Args:
        sphere_channels (int): 节点输入/输出通道C。
        hidden_channels (int): 网格隐藏通道H。
        lmax (int): 完整节点最高阶L。
        mmax (int): 保存的局部配置，节点网格覆盖完整L。
        grid_resolution (int | None): 等角网格分辨率。

    Shape:
        输入及输出(N,(L+1)^2,C)，中间网格为(N,G,C或H)。
    """

    def __init__(
        self,
        sphere_channels: int,
        hidden_channels: int,
        lmax: int,
        mmax: int,
        grid_resolution: int | None = None,
    ):
        super().__init__()
        self.sphere_channels = sphere_channels
        self.hidden_channels = hidden_channels
        self.lmax = lmax
        self.mmax = mmax
        self.grid_resolution = grid_resolution

        ir = Irreps(lmax)
        self.grid_projection = ToSphericalGrid(
            ir,
            grid_precision=grid_resolution,
            grid="equiangular",
            normalization="integral",
            projection_scale="e3nn",
        )
        # Fold the fixed global basis into the projection matrices once.
        from .common import global_basis_matrix

        basis = global_basis_matrix(lmax).to(self.grid_projection.to_grid_mat)
        self.grid_projection.to_grid_mat = self.grid_projection.to_grid_mat @ basis
        self.grid_projection.from_grid_mat = (
            basis.T @ self.grid_projection.from_grid_mat
        )

        self.grid_mlp = nn.Sequential(
            nn.Linear(self.sphere_channels, self.hidden_channels, bias=False),
            nn.SiLU(),
            nn.Linear(self.hidden_channels, self.hidden_channels, bias=False),
            nn.SiLU(),
            nn.Linear(self.hidden_channels, self.sphere_channels, bias=False),
        )

    def forward(self, x):
        x_grid = self.grid_projection.to_grid(x)
        x_grid = self.grid_mlp(x_grid)
        x = self.grid_projection.from_grid(x_grid)
        return x


class eSCNMD_Block(torch.nn.Module):
    r"""按预归一化、条件注入与双残差组织UMA块。

    $$
     \begin{aligned}
     u&=x+\operatorname{Edgewise}(\operatorname{Norm}_1x+\operatorname{Lift}_0c),\\
     y&=u+\operatorname{Atomwise}(\operatorname{Norm}_2u).
     \end{aligned}
    $$

    Args:
        sphere_channels (int): 节点通道C。
        hidden_channels (int): 消息及前馈隐藏通道。
        lmax (int): 全局最高阶L。
        mmax (int): 局部保留频率M。
        coefficient_layout (SphericalLayout): 每阶单副本的m_block布局。
        edge_channels_list (list[int]): 径向输入及隐藏宽度。
        norm_type (str): layer_norm、layer_norm_sh或rms_norm_sh。
        act_type (str): 局部门gate或网格s2。
        ff_type (str): 全局spectral或grid。
        activation_checkpoint_chunk_size (int | None): 边分块重计算大小。
        radial_execution (str): serial、batched或snapshot。
        so2_weight_state (str): live或snapshot。
        aligned_execution (str): torch或triton_l2。
        grid_resolution (int | None): 网格分辨率。

    Shape:
        x(N,D,C)与Edgewise的边标量、拓扑和正/逆旋转产生同形节点输出。
        可选sys_node_embedding(N,C)按节点广播的系统不变量在消息前注入零阶。
    """

    def __init__(
        self,
        sphere_channels: int,
        hidden_channels: int,
        lmax: int,
        mmax: int,
        coefficient_layout: SphericalLayout,
        edge_channels_list: list[int],
        norm_type: Literal["layer_norm", "layer_norm_sh", "rms_norm_sh"],
        act_type: Literal["gate", "s2"],
        ff_type: Literal["spectral", "grid"],
        activation_checkpoint_chunk_size: int | None,
        radial_execution: str = "serial",
        so2_weight_state: str = "live",
        aligned_execution: str = "torch",
        grid_resolution: int | None = None,
    ) -> None:
        super().__init__()
        self.sphere_channels = sphere_channels
        self.hidden_channels = hidden_channels
        self.lmax = lmax
        self.mmax = mmax

        self.norm_1 = get_normalization_layer(
            norm_type, lmax=self.lmax, num_channels=sphere_channels
        )

        self.edge_wise = Edgewise(
            sphere_channels=sphere_channels,
            hidden_channels=hidden_channels,
            lmax=lmax,
            mmax=mmax,
            edge_channels_list=edge_channels_list,
            coefficient_layout=coefficient_layout,
            act_type=act_type,
            activation_checkpoint_chunk_size=activation_checkpoint_chunk_size,
            radial_execution=radial_execution,
            so2_weight_state=so2_weight_state,
            aligned_execution=aligned_execution,
            grid_resolution=grid_resolution,
        )

        self.norm_2 = get_normalization_layer(
            norm_type, lmax=self.lmax, num_channels=sphere_channels
        )

        if ff_type == "spectral":
            self.atom_wise = SpectralAtomwise(
                sphere_channels=sphere_channels,
                hidden_channels=hidden_channels,
                lmax=lmax,
                mmax=mmax,
            )
        elif ff_type == "grid":
            self.atom_wise = GridAtomwise(
                sphere_channels=sphere_channels,
                hidden_channels=hidden_channels,
                lmax=lmax,
                mmax=mmax,
                grid_resolution=grid_resolution,
            )
        else:
            raise ValueError(f"Unknown ff_type {ff_type}")

    def forward(
        self,
        x,
        x_edge,
        edge_index,
        wigner,
        wigner_inv_envelope,
        total_atoms_across_gp_ranks,
        sys_node_embedding=None,
        node_offset: int = 0,
    ):
        x_res = x
        x = self.norm_1(x)

        if sys_node_embedding is not None:
            x[:, 0, :] = x[:, 0, :] + sys_node_embedding

        x = self.edge_wise(
            x,
            x_edge,
            edge_index,
            wigner,
            wigner_inv_envelope,
            total_atoms_across_gp_ranks=total_atoms_across_gp_ranks,
            node_offset=node_offset,
        )
        x = x + x_res

        x_res = x
        x = self.norm_2(x)

        x = self.atom_wise(x)
        x = x + x_res

        return x


__all__ = ["Edgewise", "SpectralAtomwise", "GridAtomwise", "eSCNMD_Block"]
