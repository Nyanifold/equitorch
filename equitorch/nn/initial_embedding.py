"""带显式图轴的共享几何与不变环境初始特征。"""

import math
import torch
from torch import nn

from ..core.scatter import ScatterSum
from ..core.o2_o3 import SO2AlignedToSO3
from ..data.conditions import ConditionSpec
from ..data.species import edge_type_pairs, validate_type_indices
from .gating import spherical_tensor_gate


def lift_zonal(radial, inverse, alignment):
    r"""通过声明的逆旋转提升局部 m=0 径向通道。

    数学定义为

    $$
    \begin{gathered}
     x_{\rm global}=A_{\rm supplied}P^{\mathsf T}[a_{m=0},0,\ldots,0].
     \end{gathered}
    $$

    Args:
        radial (torch.Tensor): 局部轴对称浮点系数 (...,Z,C)，至少含一个前导批次轴，
            Z 为声明 SO(3) 副本数之和。
        inverse (torch.Tensor): 符合对齐模块矩阵格式的当前逆向矩阵，前导轴须与 radial 一致。
        alignment (equitorch.core.SO2AlignedToSO3): 输入采用带通道 m_block 存储的对齐模块，
            其布局声明 Z、保留系数数和独立 C。

    Returns:
        torch.Tensor: 全局系数 (...,D_full,C)，正局部阶数在逆向变换前填零。
            径向与矩阵导数、精度及设备遵循该变换，包络、聚合和归一化由调用方处理。

    Raises:
        ValueError: 对齐存储或径向轴与声明不一致。
    """
    if (
        not isinstance(alignment, SO2AlignedToSO3)
        or not alignment.feature_layout.channeled
        or alignment.layout.order != "m_block"
    ):
        raise ValueError("Zonal lifting requires channeled m_block alignment")
    zonal_dim = alignment.layout.order_multiplicities[0]
    if (
        radial.ndim < 3
        or radial.shape[-2:] != (zonal_dim, alignment.num_channels)
        or not radial.is_floating_point()
    ):
        raise ValueError("Zonal coefficients require floating (...,Z,C) storage")
    padding = radial.new_zeros(
        (*radial.shape[:-2], alignment.dim_red - zonal_dim, alignment.num_channels)
    )
    return alignment(torch.cat((radial, padding), dim=-2), inverse)


class GeometricSeed(nn.Module):
    r"""用轴对称球谐函数提升不变径向通道并聚合至节点。

    数学定义为

    $$
    \begin{gathered}
    h^{(l)}_{i m c}=d_i^{-1}\sum_{e:t(e)=i}w_e R_{e l c}Y^l_m(\widehat{\mathbf r}_e),\quad l>0,\qquad h_i^{(0)}=0
    \end{gathered}
    $$

    Args:
        lmax (int): 完整 SO(3) 最高角动量 L。
        channels (int): 独立通道数 C。

    Shape: 形状
        轴对称系数 (E,(L+1)**2-1)、径向 (E,L,C)、edge_index (2,E) 和
        inverse_degree (N,1,1) 生成 (N,(L+1)**2,C)。轴对称输入为显式全局
        系数，例如逆 Wigner 矩阵列，输出 l=0 精确为零。来源权重为 (E,1)
        不变标量，梯度保留计算图连接。
    """

    def __init__(self, lmax, channels):
        super().__init__()
        if isinstance(lmax, bool) or not isinstance(lmax, int) or lmax < 0:
            raise ValueError("lmax must be a nonnegative integer")
        if isinstance(channels, bool) or not isinstance(channels, int) or channels < 1:
            raise ValueError("channels must be a positive integer")
        self.lmax, self.channels = lmax, channels
        self.dim = (lmax + 1) ** 2
        self.gate = spherical_tensor_gate(lmax, lmax, channels, include_scalar=False)
        self.scatter = ScatterSum()

    def forward(self, zonal, radial, edge_index, inverse_degree, *, source_weight=None):
        r"""按声明的目标节点聚合提升后的非标量消息。"""
        E, N = edge_index.shape[1], inverse_degree.shape[0]
        if zonal.shape != (E, self.dim - 1) or radial.shape != (
            E,
            self.lmax,
            self.channels,
        ):
            raise ValueError("Geometric seed zonal/radial dimensions differ")
        if inverse_degree.shape != (N, 1, 1):
            raise ValueError("inverse_degree must have shape (N,1,1)")
        if self.lmax == 0:
            # Retain valid zero derivatives for empty/non-scalar input spaces.
            return (
                radial.new_zeros(N, 1, self.channels) + (radial.sum() + zonal.sum()) * 0
            )
        message = self.gate(
            zonal.unsqueeze(-1).expand(E, self.dim - 1, self.channels), radial
        )
        if source_weight is not None:
            if source_weight.shape != (E, 1):
                raise ValueError("source_weight must have shape (E,1)")
            message = message * source_weight.to(message).unsqueeze(-1)
        non_scalar = self.scatter(message, edge_index, num_nodes=N)
        scalar = non_scalar.new_zeros(N, 1, self.channels)
        return torch.cat((scalar, non_scalar), dim=1) * inverse_degree


class EnvironmentSeed(nn.Module):
    r"""由标量/向量环境的Gram内积生成不变FiLM调制特征。

    向量为$\boldsymbol v_e\in\mathbb R^3$，平滑距离为
    $r_e=\sqrt{\|\boldsymbol v_e\|^2+\epsilon^2}$，包络为$c_e$。
    径向特征及两端类型生成不变滤波器$f_e\in\mathbb R^S$，S=embed_dim。
    令a=axis_dim，s_e为可选来源标量权重，eta_i为传入inverse_degree，则

    $$
     \begin{aligned}
     u_e&=c_e\begin{pmatrix}r_e^{-1}\\\boldsymbol v_e/r_e^2\end{pmatrix}
           \in\mathbb R^4,\\
     A_i&=\eta_i\sum_{e:t(e)=i}s_eu_ef_e^{\mathsf T}\in\mathbb R^{4\times S},\\
     G_i&=A_i^{\mathsf T}A_i[:,0:a]\in\mathbb R^{S\times a},\qquad
     h_i=\operatorname{projection}(\operatorname{vec}G_i).
     \end{aligned}
    $$

    旋转以正交矩阵diag(1,R)左乘A_i，内积抵消该作用。前a列取自滤波器轴，
    因此输出投影消费不变量。SeZM选择(N,2*C)作为两组FiLM调制特征。

    Args:
        type_embedding (torch.nn.Module): 独立普通节点类型嵌入表。
        radial_projection (torch.nn.Module): 作用于径向基值的标量网络。
        filter_network (torch.nn.Module): 作用于投影径向特征及两端类型的标量网络。
        output_projection (torch.nn.Module): 环境 Gram 矩阵的标量投影。
        embed_dim (int): 滤波器输出宽度 S。
        axis_dim (int): 保留滤波器列数a，满足0<a<S。
        epsilon (float): 正范数平滑常数。
        dtype (torch.dtype | None): 持久平方 epsilon 的构造精度。

    Shape: 形状
        向量 (E,3)、径向 (E,K)、包络 (E,1)、类型 (N,)、边 (2,E) 和
        inverse_degree (N,1,1) 生成 (N,2*C) 调制特征。笛卡尔旋转在 Gram
        矩阵中抵消，标量来源权重在目标聚合前相乘。
    """

    def __init__(
        self,
        type_embedding,
        radial_projection,
        filter_network,
        output_projection,
        *,
        embed_dim,
        axis_dim,
        epsilon=1e-7,
        dtype=None,
    ):
        super().__init__()
        if not 0 < axis_dim < embed_dim:
            raise ValueError("Require 0 < axis_dim < embed_dim")
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("Environment epsilon must be positive and finite")
        self.type_embedding = type_embedding
        self.radial_projection = radial_projection
        self.filter_network = filter_network
        self.output_projection = output_projection
        self.embed_dim, self.axis_dim, self.epsilon = embed_dim, axis_dim, epsilon
        self.register_buffer("epsilon_squared", torch.tensor(epsilon**2, dtype=dtype))
        self.scatter = ScatterSum()

    def forward(
        self,
        vectors,
        radial,
        envelope,
        types,
        edge_index,
        inverse_degree,
        *,
        source_weight=None,
    ):
        r"""形成并聚合环境，再投影其不变 Gram 矩阵。"""
        E, N = edge_index.shape[1], types.shape[0]
        if (
            vectors.shape != (E, 3)
            or envelope.shape != (E, 1)
            or radial.ndim != 2
            or radial.shape[0] != E
            or inverse_degree.shape != (N, 1, 1)
            or types.ndim != 1
        ):
            raise ValueError("Environment seed input axes differ")
        endpoint_types = edge_type_pairs(
            types, edge_index, self.type_embedding.num_embeddings
        )
        inv_r = torch.rsqrt(
            vectors.square().sum(-1, keepdim=True) + self.epsilon_squared
        )
        scalar = envelope * inv_r
        environment = torch.cat((scalar, scalar * (vectors * inv_r)), dim=-1)
        features = torch.cat(
            (
                self.radial_projection(radial),
                self.type_embedding(endpoint_types[0]),
                self.type_embedding(endpoint_types[1]),
            ),
            dim=-1,
        )
        filters = self.filter_network(features)
        outer = torch.einsum("ei,ej->eij", environment, filters).reshape(
            E, 4 * self.embed_dim
        )
        if source_weight is not None:
            if source_weight.shape != (E, 1):
                raise ValueError("source_weight must have shape (E,1)")
            outer = outer * source_weight.to(outer)
        aggregated = self.scatter(outer, edge_index, num_nodes=N).reshape(
            N, 4, self.embed_dim
        )
        aggregated = aggregated * inverse_degree
        gram = torch.bmm(aggregated.transpose(1, 2), aggregated[:, :, : self.axis_dim])
        return self.output_projection(gram.reshape(N, self.embed_dim * self.axis_dim))


class ChargeSpinCondition(nn.Module):
    r"""将类别电荷、自旋嵌入与标量混合网络组合。

    数学定义为

    $$
    \begin{gathered}
    c_b=\operatorname{mixing}\!\left(E_q(q_b)\oplus E_s(s_b)\right)
    \end{gathered}
    $$

    字典接口

    - 必需读取 `conditions["charge"]`、`conditions["spin"]`。
    - 写入与输出 返回 `(B,C)` 条件张量。
    - 返回与副作用 消费条件字典，输出为张量。
    - 字段命名 固定键名。

    Args:
        charge_embedding (torch.nn.Embedding): 按准备后的零起始电荷编号索引的参数表。
        spin_embedding (torch.nn.Embedding): 按准备后的零起始自旋编号索引的参数表。
        mixing (torch.nn.Module): 对拼接嵌入应用的标量网络。
        charge_offset (int): 电荷条件规范的数据准备索引偏移。

    Shape: 形状
        含整数 charge/spin (B,) 的规范条件映射为图特征 (B,C)，图到节点的广播
        由调用方执行。来源截断和偏移由 condition_specs 声明，张量执行前通过
        prepare_conditions 应用。类别编号按离散变量处理。
    """

    def __init__(self, charge_embedding, spin_embedding, mixing, *, charge_offset=100):
        super().__init__()
        self.charge_embedding, self.spin_embedding = charge_embedding, spin_embedding
        self.mixing = mixing
        self.condition_specs = (
            ConditionSpec(
                "charge", "categorical", "graph", charge_embedding.embedding_dim,
                num_classes=charge_embedding.num_embeddings, offset=charge_offset,
                category_cast="truncate_first",
            ),
            ConditionSpec(
                "spin", "categorical", "graph", spin_embedding.embedding_dim,
                num_classes=spin_embedding.num_embeddings, category_cast="truncate_first",
            ),
        )

    def forward(self, conditions):
        r"""查询两个类别条件表并混合标量特征。"""
        if not isinstance(conditions, dict):
            raise TypeError("Charge/spin conditions require a canonical mapping")
        charge, spin = conditions["charge"], conditions["spin"]
        if charge.ndim != 1 or spin.shape != charge.shape:
            raise ValueError("Canonical charge/spin ids must have matching (B,) storage")
        charge = validate_type_indices(charge, self.charge_embedding.num_embeddings, name="charge")
        spin = validate_type_indices(spin, self.spin_embedding.num_embeddings, name="spin")
        return self.mixing(
            torch.cat(
                (self.charge_embedding(charge), self.spin_embedding(spin)), dim=-1
            )
        )
