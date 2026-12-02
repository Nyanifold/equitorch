"""共享自动微分工具与显式保守边力组合。"""

import torch
from torch import nn
from ...core.scatter import ScatterSum
from ...core.radial_functions import screened_coulomb
from ...data import keys


class DenoisingReadout(nn.Module):
    r"""对扁平节点应用直接力及残差能量统计量。

    令 z_i 为输入类型，安全索引为 bar_z_i=max(z_i,0)，有效原子掩码为
    a_i=1_{z_i>=0} int32(type_keep[bar_z_i])。非负类型须在表域内，
    保留表使用布尔或 0/1 值。e_i、f_clean、f_denoise 为归一化输入，
    M_i 为布尔噪声掩码，实际统计读出为

    $$
    \begin{aligned}
     \widetilde e_i&=a_ie_i,&
     E_b&=\sum_{i:b(i)=b}\left[\widetilde e_i(a_i\sigma_{\bar z_i})+a_i\mu_{\bar z_i}\right],\\
     \widetilde{\mathbf f}_{i,\rm clean}&=a_i\mathbf f_{i,\rm clean},&
     \widetilde{\mathbf f}_{i,\rm denoise}&=a_i\mathbf f_{i,\rm denoise},\\
     \widetilde{\mathbf f}_i&=(1-M_i)\widetilde{\mathbf f}_{i,\rm clean}
         +M_i\widetilde{\mathbf f}_{i,\rm denoise},&
     \mathbf F_i^{\rm phys}&=s_F\widetilde{\mathbf f}_{i,\rm clean}.
    \end{aligned}
    $$

    sigma、mu 和 s_F 分别来自 type_std、type_bias 与 force_scale。
    物理力使用有效原子上的干净分支，噪声掩码选择归一化训练目标。

    字典接口

    - 必需读取 输入为能量、干净力、去噪力、类型、图索引与掩码等显式张量参数。
    - 写入与输出 `atomic_energy`、`total_energy`、`forces`、`normalized_atomic_energy`、`normalized_total_energy`、`normalized_forces`、`normalized_clean_forces`、`normalized_denoising_forces`、`atom_mask`。
    - 返回与副作用 返回仅含所列输出的新字典。
    - 字段命名 固定键名。

    Args:
        type_std (torch.Tensor): 逐类型残差能量缩放 (T,1)。
        force_scale (torch.Tensor): 物理力均方根标量。
        reduction_dtype (torch.dtype): 图能量累加精度。

    Shape: 形状
        标量能量 (N,1)、干净力及去噪向量 (N,3)、类型与批次 (N,)、噪声掩码
        (N,)、外部 type_bias (T,1) 与 type_keep (T,)。返回物理原子能、图能量
        和干净力，以及单独的归一化能量与力目标，掩码仅选择归一化力目标。
    """

    def __init__(self, type_std, force_scale, *, reduction_dtype):
        super().__init__()
        if type_std.ndim != 2 or type_std.shape[1] != 1 or type_std.shape[0] < 1:
            raise ValueError("Energy standard deviations must have shape (T,1)")
        if force_scale.numel() != 1:
            raise ValueError("Force RMSD must be scalar")
        self.register_buffer("type_std", type_std.detach().clone())
        self.register_buffer("force_scale", force_scale.detach().clone().reshape(()))
        self.reduction_dtype = reduction_dtype
        self.scatter = ScatterSum()

    def _bias_mask(self, types, type_bias, type_keep, dtype):
        safe = types.clamp_min(0)
        mask = (types >= 0).to(torch.int32) * type_keep[safe].to(torch.int32)
        bias = type_bias[safe].to(dtype) * mask[:, None].to(dtype)
        return bias, mask

    def normalize_energy(
        self, energy, types, batch, num_graphs, *, type_bias, type_keep
    ):
        r"""使用原子偏置之和及第零类型标准差归一化图目标。"""
        bias, _ = self._bias_mask(types, type_bias, type_keep, energy.dtype)
        return (
            energy - self.scatter(bias, batch, num_graphs).squeeze(-1)
        ) / self.type_std[0, 0].to(energy)

    def denormalize_energy(
        self, energy, types, batch, num_graphs, *, type_bias, type_keep
    ):
        r"""恢复图目标尺度，按图目标归一化规则处理。"""
        bias, _ = self._bias_mask(types, type_bias, type_keep, energy.dtype)
        return energy * self.type_std[0, 0].to(energy) + self.scatter(
            bias, batch, num_graphs
        ).squeeze(-1)

    def normalize_force(self, force):
        r"""使用全局均方根归一化笛卡尔力目标。"""
        return force / self.force_scale.to(force)

    def denormalize_force(self, force):
        r"""恢复物理笛卡尔力尺度。"""
        return force * self.force_scale.to(force)

    def forward(
        self,
        energy,
        clean,
        denoising,
        types,
        batch,
        num_graphs,
        *,
        mask,
        type_bias,
        type_keep,
    ):
        r"""返回物理干净预测与掩码选择的归一化目标。"""
        N = types.shape[0]
        if (
            energy.shape != (N, 1)
            or clean.shape != (N, 3)
            or denoising.shape != (N, 3)
            or mask.shape != (N,)
        ):
            raise ValueError("Denoising readout node/output axes differ")
        bias, atom_mask = self._bias_mask(types, type_bias, type_keep, energy.dtype)
        energy_norm = energy * atom_mask[:, None].to(energy)
        std = self.type_std[types.clamp_min(0)].to(energy) * atom_mask[:, None].to(
            energy
        )
        physical_energy = energy_norm * std + bias
        clean_norm = clean * atom_mask[:, None].to(clean)
        denoising_norm = denoising * atom_mask[:, None].to(denoising)
        return {
            keys.ATOMIC_ENERGY_KEY: physical_energy,
            keys.TOTAL_ENERGY_KEY: self.scatter(
                physical_energy.to(self.reduction_dtype), batch, num_graphs
            ).squeeze(-1),
            keys.FORCES_KEY: self.denormalize_force(clean_norm),
            keys.NORMALIZED_ATOMIC_ENERGY_KEY: energy_norm,
            keys.NORMALIZED_TOTAL_ENERGY_KEY: self.scatter(
                energy_norm.to(self.reduction_dtype), batch, num_graphs
            ).squeeze(-1),
            keys.NORMALIZED_FORCES_KEY: torch.where(
                mask[:, None], denoising_norm, clean_norm
            ),
            keys.NORMALIZED_CLEAN_FORCES_KEY: clean_norm,
            keys.NORMALIZED_DENOISING_FORCES_KEY: denoising_norm,
            keys.ATOM_MASK_KEY: atom_mask,
        }


def scalar_gradients(
    scalar,
    variables,
    *,
    create_graph,
    retain_graph=True,
    allow_unused=False,
    grad_outputs=None,
):
    r"""按显式计算图策略对标量和或指定 VJP 目标求导。

    $$
     g_k=\frac{\partial(\sum s)}{\partial x_k}\quad\text{或}\quad
     g_k=\left(\frac{\partial s}{\partial x_k}\right)^{\mathsf T}v.
    $$

    Args:
        scalar (torch.Tensor): 构成可微目标的张量。
        variables (typing.Sequence[torch.Tensor]): 被微分的张量序列。
        create_graph (bool): 是否为导数构建图，用于导数损失和高阶微分。
        retain_graph (bool): 是否保留目标图以继续求导。
        allow_unused (bool): 是否允许未连接变量返回 None。
        grad_outputs (torch.Tensor | None): 显式 VJP 种子，None 对 scalar.sum() 求导。

    Returns:
        tuple[torch.Tensor | None, ...]: 按变量顺序返回的梯度，形状与变量一致。

    Note:
        返回直接梯度，物理符号和几何归约由调用方声明。
    """
    return torch.autograd.grad(
        scalar.sum() if grad_outputs is None else scalar,
        variables,
        grad_outputs=grad_outputs,
        create_graph=create_graph,
        retain_graph=retain_graph,
        allow_unused=allow_unused,
    )


class ConservativeEdgeReadout(nn.Module):
    r"""将规范边梯度归约为力与笛卡尔位力。

    规范边向量为 v_e=r_target-r_source+shift。位置力的保守解释要求能量的全部
    位置依赖经这些向量进入，且周期偏移在该位置导数中固定。令 k_e 为 keep 的0/1值，
    对输入能量的全部元素求和，并使用掩码后的边梯度

    $$
    \begin{gathered}
     g_e=\frac{\partial\sum E}{\partial\mathbf v_e},\quad
     \widetilde g_e=k_eg_e,\quad
     \mathbf F_i=\sum_{e:s(e)=i}\widetilde g_e-\sum_{e:t(e)=i}\widetilde g_e,\quad
     \mathcal V=-\sum_e\widetilde g_e\otimes\mathbf v_e.
    \end{gathered}
    $$

    散射端点与向量的位置依赖对应，且被丢弃边的能量梯度为零时，链式法则
    保证该力与报告能量的位置负梯度一致。同步能量掩码是满足该条件的一种方式。
    一般边筛选按其物理映射解释，筛除非零能量梯度可使两者不同。
    原子位力由两端各分配一半，提供坐标修正时额外加 F_i tensor delta_r_i。

    Args:
        reduction_dtype (torch.dtype): 显式图位力归约精度。

    Shape: 形状
        能量 (B,1)、规范向量 (E,3)、聚合边 (2,E)、节点批次 (N_scatter,) 和
        保留掩码 (E,) 生成力 (N_scatter,3)、原子位力 (N_scatter,3,3) 和图位力 (B,3,3)。

    Note: 说明
        规范向量为接收位置减发送位置，力为掩码后边梯度的发送方和减接收方和。
        位力为负梯度与向量的外积，每边均分至两端。坐标修正在图归约前添加
        力与修正向量的外积。应力与体积规则由独立读出负责。
    """

    def __init__(self, *, reduction_dtype):
        super().__init__()
        self.reduction_dtype = reduction_dtype
        self.scatter = ScatterSum()

    def forward(
        self,
        energy,
        vectors,
        scatter_edges,
        node_batch,
        keep,
        num_graphs,
        *,
        create_graph,
        coordinate_correction=None,
    ):
        r"""执行一次求导并保留声明的力与位力计算图。"""
        (gradient,) = scalar_gradients(energy, (vectors,), create_graph=create_graph)
        return self.assemble(
            gradient,
            vectors,
            scatter_edges,
            node_batch,
            keep,
            num_graphs,
            coordinate_correction=coordinate_correction,
        )

    def assemble(
        self,
        gradient,
        vectors,
        scatter_edges,
        node_batch,
        keep,
        num_graphs,
        *,
        coordinate_correction=None,
    ):
        r"""从已计算的规范边梯度组装物理输出。"""
        gradient = torch.where(keep[:, None], gradient, torch.zeros_like(gradient))
        N = node_batch.shape[0]
        src, dst = scatter_edges.unbind(0)
        force = self.scatter(-gradient, dst, N) + self.scatter(gradient, src, N)
        edge_virial = -torch.einsum("ek,ej->ekj", gradient, vectors)
        half = edge_virial * 0.5
        atomic = self.scatter(half, dst, N) + self.scatter(half, src, N)
        if coordinate_correction is not None:
            if coordinate_correction.shape != force.shape:
                raise ValueError(
                    "Coordinate correction must match the scatter node set"
                )
            atomic = atomic + force.unsqueeze(-1) * coordinate_correction.to(
                force
            ).unsqueeze(-2)
        virial = self.scatter(atomic.to(self.reduction_dtype), node_batch, num_graphs)
        return force, atomic, virial


class ScreenedPairEnergy(nn.Module):
    r"""组合核电荷查表、屏蔽核势与有向边能量归约。

    $$
     e_i=\frac12\sum_{e:t(e)=i}k_C\frac{Z_{s(e)}Z_i}{r_e}
           \sum_n a_n\exp[-b_nr_e/a(Z_{s(e)},Z_i)].
    $$

    Args:
        atomic_numbers (torch.Tensor): 模型类型顺序的核电荷表。
        real_type_count (int): 真实类型数，扩展类型减去该值映回核电荷表。
        screening_length (float): 屏蔽长度系数，单位为 Angstrom。
        exponent (float): 核电荷屏蔽指数。
        coefficients (typing.Sequence[float]): 屏蔽振幅。
        decays (typing.Sequence[float]): 屏蔽指数衰减系数。
        coulomb (float): eV Angstrom 单位的 Coulomb 常数。
        distance_floor (float): FP64 距离求值的正下界。

    Shape:
        向量 (E,3)、边 (2,E)、类型 (N,) 与保留掩码 (E,) 生成原子能量 (N,1)。
        每条有向边向接收端贡献一半成对能量，恢复向量输入精度。

    Note:
        输入 keep 及两端类型小于 real_type_count 的条件共同筛选能量贡献。
        其他截断和原子有效性由调用方声明。负类型先映为零，扩展类型减去上限
    一次后查表，全部映射索引须在表域内，边掩码在查表之后应用。
    """

    def __init__(
        self,
        atomic_numbers,
        *,
        real_type_count,
        screening_length=0.88534 * 0.5291772109,
        exponent=0.23,
        coefficients=(0.18175, 0.50986, 0.28022, 0.028171),
        decays=(3.1998, 0.94229, 0.4029, 0.20162),
        coulomb=14.3996,
        distance_floor=1e-10,
    ):
        super().__init__()
        self.register_buffer("atomic_numbers", atomic_numbers.detach().clone())
        self.real_type_count = real_type_count
        self.screening_length, self.exponent = screening_length, exponent
        self.coefficients, self.decays = tuple(coefficients), tuple(decays)
        self.coulomb, self.distance_floor = coulomb, distance_floor
        self.scatter = ScatterSum()

    def forward(self, vectors, edges, types, keep):
        r"""以 FP64 计算核势，按接收节点求和并恢复向量精度。

        Args:
            vectors (torch.Tensor): 笛卡尔边向量 (E,3)。
            edges (torch.Tensor): 发送端在前、接收端在后的 (2,E) 索引。
            types (torch.Tensor): 节点类型 (N,)。
            keep (torch.Tensor): 布尔边保留掩码 (E,)。

        Returns:
            torch.Tensor: 原子能量 (N,1)。
        """
        mapped = types.clamp_min(0)
        mapped = torch.where(
            mapped >= self.real_type_count, mapped - self.real_type_count, mapped
        )
        numbers = self.atomic_numbers[mapped]
        src, dst = edges.unbind(0)
        r = vectors.double().norm(dim=-1).clamp_min(self.distance_floor)
        pair = screened_coulomb(
            r,
            numbers[src],
            numbers[dst],
            screening_length=self.screening_length,
            exponent=self.exponent,
            coefficients=self.coefficients,
            decays=self.decays,
            coulomb=self.coulomb,
        )
        real = types < self.real_type_count
        pair = pair * (keep & real[src] & real[dst]).to(pair)
        return (
            self.scatter(pair * 0.5, dst, types.shape[0])
            .to(vectors.dtype)
            .unsqueeze(-1)
        )
