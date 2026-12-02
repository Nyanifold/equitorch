r"""UMA 的轴对称边初始化与电荷/自旋条件编码。

来源为 fairchem/core/models/uma/nn/embedding.py，节点提升与归约使用
共享原语，数据集表通过AliasedScalarEmbedding和准备后的LabelRoute消费。
"""

from __future__ import annotations

from ....irreps import ChanneledIrreps

from ....irreps import SphericalLayout
from ....data import ConditionSpec, validate_type_indices

import copy
from typing import Literal

import torch
import torch.nn as nn

from ....core.scatter import ScatterSum
from ....core.scalar_functions import sin_cos, replace_scalar_zero
from ....core.o2_o3 import SO2AlignedToSO3
from .common import _coefficient_layout
from .radial import RadialMLP
from ...execution import checkpoint_call
from ...initial_embedding import lift_zonal


class EdgeDegreeEmbedding(torch.nn.Module):
    r"""将径向m=0系数逆旋转并加到接收节点。

    $$
     x_i'=x_i+\bar d^{-1}\sum_{e:t(e)=i}\overline D_e^{-1}
           \operatorname{Lift}_{m=0}[\operatorname{rad\_func}(a_e)].
    $$

    Args:
        sphere_channels (int): 独立节点通道C。
        lmax (int): 全局最高阶L。
        mmax (int): 保留局部频率M。
        edge_channels_list (typing.Sequence[int]): 径向输入及隐藏宽度。
        rescale_factor (float): 节点增量的固定除数bar_d。
        coefficient_layout (SphericalLayout): 每阶单副本的m_block布局。
        activation_checkpoint_chunk_size (int | None): 按边重计算的块大小。

    Shape:
        节点(N,D,C)、边标量(E,I)、拓扑(2,E)和包络加权逆旋转(E,D,D_M)
        生成同形节点输出，径向网络输出(E,(L+1)*C)作为零频系数。
    """

    def __init__(
        self,
        sphere_channels: int,
        lmax: int,
        mmax: int,
        edge_channels_list,
        rescale_factor,
        coefficient_layout: SphericalLayout,
        activation_checkpoint_chunk_size: int | None,
    ):
        super().__init__()
        self.sphere_channels = sphere_channels
        self.lmax = lmax
        self.mmax = mmax
        self.coefficient_layout = _coefficient_layout(coefficient_layout, lmax, mmax)
        self.activation_checkpoint_chunk_size = activation_checkpoint_chunk_size

        self.m_0_num_coefficients: int = self.coefficient_layout.order_multiplicities[0]

        edge_channels_list = copy.deepcopy(edge_channels_list)
        edge_channels_list.append(self.m_0_num_coefficients * self.sphere_channels)
        self.rad_func = RadialMLP(edge_channels_list)

        self.rescale_factor = rescale_factor
        self.scatter = ScatterSum()
        self.align_inv = SO2AlignedToSO3(
            ChanneledIrreps(self.lmax, self.sphere_channels), self.mmax
        )

    def forward_chunk(
        self,
        x,
        x_edge,
        edge_index,
        wigner_inv_envelope,
        node_offset=0,
    ):
        radial = self.rad_func(x_edge)  # [E, m0*C]
        x_edge_m_0 = radial.reshape(-1, self.m_0_num_coefficients, self.sphere_channels)
        x_edge_full = lift_zonal(x_edge_m_0, wigner_inv_envelope, self.align_inv)

        dst = edge_index[1] - node_offset
        out = self.scatter(x_edge_full, dst, num_nodes=x.shape[0])
        return x + out / self.rescale_factor

    def forward(
        self,
        x,
        x_edge,
        edge_index,
        wigner_inv_envelope,
        node_offset=0,
    ):
        if self.activation_checkpoint_chunk_size is None:
            return self.forward_chunk(
                x, x_edge, edge_index, wigner_inv_envelope, node_offset
            )

        edge_index_partitions = edge_index.split(
            self.activation_checkpoint_chunk_size, dim=1
        )
        wigner_inv_partitions = wigner_inv_envelope.split(
            self.activation_checkpoint_chunk_size, dim=0
        )
        x_edge_partitions = x_edge.split(self.activation_checkpoint_chunk_size, dim=0)

        for idx in range(len(edge_index_partitions)):
            x = checkpoint_call(
                self.forward_chunk,
                x,
                x_edge_partitions[idx],
                edge_index_partitions[idx],
                wigner_inv_partitions[idx],
                node_offset,
            )

        return x


class ChgSpinEmbedding(nn.Module):
    r"""组合 UMA 电荷与自旋的标量编码策略。

    数学定义为

    $$
    \begin{gathered}
    E(q)=\begin{cases}[\sin(2\pi Wq),\cos(2\pi Wq)],&\mathrm{pos\_emb},\\Wq+b,&\mathrm{lin\_emb},\\T[q],&\mathrm{rand\_emb}.\end{cases}
    \end{gathered}
    $$

    自旋的位置编码在 q=0 时置零，线性自旋编码先将零值替换为 -100。类别编码消费已准备的整数编号。

    Args:
        embedding_type (str): pos_emb、lin_emb 或 rand_emb 编码方式。
        embedding_target (str): charge 或 spin，spin 的零值采用离散空标记约定。
        embedding_size (int): 偶数输出标量宽度 C。
        grad (bool): 编码参数的可训练性。
        scale (float): 位置编码学习频率的初始缩放。

    Shape:
        连续模式输入原始标量 (B,)，类别模式输入准备后的零起始整数 (B,)，
        输出均为 (B,C)。

    Note:
        线性输入显式转换为 FP32，参数须与该计算兼容。位置空自旋输出为零，
        线性空自旋以 -100 为输入，零值替换采用对应分段导数。
    """

    def __init__(
        self,
        embedding_type: Literal["pos_emb", "lin_emb", "rand_emb"],
        embedding_target: Literal["charge", "spin"],
        embedding_size: int,
        grad: bool,
        scale: float = 1.0,
    ) -> None:
        super().__init__()
        assert embedding_type in ["pos_emb", "lin_emb", "rand_emb"]
        self.embedding_type = embedding_type
        assert embedding_target in ["charge", "spin"]
        self.embedding_target = embedding_target
        assert embedding_size % 2 == 0, f"{embedding_size=} must be even"

        index_offset = 100 if self.embedding_target == "charge" else 0
        num_embeddings = 201 if self.embedding_target == "charge" else 101
        self.condition_spec = (
            ConditionSpec(
                embedding_target, "categorical", "graph", embedding_size,
                num_classes=num_embeddings, offset=index_offset,
            )
            if embedding_type == "rand_emb" else None
        )

        if self.embedding_type == "pos_emb":
            if not grad:
                self.W = nn.Parameter(
                    torch.randn(embedding_size // 2) * scale, requires_grad=False
                )
            else:
                self.W = nn.Parameter(
                    torch.randn(embedding_size // 2) * scale, requires_grad=True
                )
        elif self.embedding_type == "lin_emb":
            self.lin_emb = nn.Linear(in_features=1, out_features=embedding_size)
            if not grad:
                for param in self.lin_emb.parameters():
                    param.requires_grad = False
        elif self.embedding_type == "rand_emb":
            self.rand_emb = nn.Embedding(num_embeddings, embedding_size)
            if not grad:
                for param in self.rand_emb.parameters():
                    param.requires_grad = False
        else:
            raise ValueError(f"embedding type {self.embedding_type} not implemented")

    def forward(self, x):
        if self.embedding_type == "pos_emb":
            x_proj = x[:, None] * self.W[None, :] * 2 * torch.pi
            if self.embedding_target == "charge":
                return torch.cat(sin_cos(x_proj), dim=-1)
            elif self.embedding_target == "spin":
                emb = torch.cat(sin_cos(x_proj), dim=-1)
                return torch.where((x == 0).unsqueeze(-1), 0.0, emb)
        elif self.embedding_type == "lin_emb":
            if self.embedding_target == "spin":
                x = replace_scalar_zero(x, -100)
            return self.lin_emb(x.unsqueeze(-1).float())
        elif self.embedding_type == "rand_emb":
            if x.ndim != 1:
                raise ValueError("Categorical charge/spin ids require (B,) storage")
            indices = validate_type_indices(
                x, self.rand_emb.num_embeddings, name=self.embedding_target
            )
            return self.rand_emb(indices)
        raise ValueError(f"embedding type {self.embedding_type} not implemented")


__all__ = ["EdgeDegreeEmbedding", "ChgSpinEmbedding"]
