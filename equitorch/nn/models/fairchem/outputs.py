r"""UMA 的FP64能量归约、力/应力与单系统能量Hessian辅助运算。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ....core.scatter import ScatterSum
from ...readouts.physical_readout import scalar_gradients


def get_l_component_range(x: torch.Tensor, l_min: int, l_max: int) -> torch.Tensor:
    r"""按固定表示轴读取l_major中连续角阶的分量视图。

    Args:
        x (torch.Tensor): 系数(N,D,C)，表示轴为第1轴。
        l_min (int): 包含的最低角阶。
        l_max (int): 包含的最高角阶。

    Returns:
        torch.Tensor: 从l_min**2起、长度为(l_max+1)**2-l_min**2的视图。
    """
    start_idx = l_min * l_min
    num_components = (l_max + 1) ** 2 - l_min**2
    return x.narrow(1, start_idx, num_components)


def reduce_node_to_system(
    node_values: torch.Tensor, batch: torch.Tensor, num_systems: int
) -> torch.Tensor:
    r"""以来源FP64精度按显式图域求和。

    $$
     y_b=\sum_{i:batch(i)=b}\operatorname{float64}(x_i).
    $$

    Args:
        node_values (torch.Tensor): 节点行值(N,...)。
        batch (torch.Tensor): 节点图索引(N,)。
        num_systems (int): 包含空图的显式图数B。

    Returns:
        torch.Tensor: (B,...)的FP64归约值。
    """
    return ScatterSum()(
        node_values.to(torch.float64),
        batch,
        num_nodes=num_systems,
    )


def compute_energy(
    emb: dict,
    energy_block: nn.Module,
    batch: torch.Tensor,
    num_systems: int,
    natoms: torch.Tensor | None = None,
    reduce: str = "sum",
) -> torch.Tensor:
    r"""读取node_embedding零阶，返回图归约能量。

    $$
     E_b=\operatorname{reduce}_{i\in b}\operatorname{energy\_block}(x_i^{(0)}).
    $$

    Args:
        emb (dict): 读取node_embedding(N,D,C)，生成新的标量输出。
        energy_block (nn.Module): 节点标量(N,C)到(N,1)的读出。
        batch (torch.Tensor): 节点图索引(N,)。
        num_systems (int): 显式图数B。
        natoms (torch.Tensor | None): mean所需的图节点数(B,)。
        reduce (str): sum或mean，mean除以实际计数。

    Returns:
        torch.Tensor: FP64图能量(B,)。
    """
    return compute_energy_and_part(
        emb, energy_block, batch, num_systems, natoms=natoms, reduce=reduce
    )[0]


def compute_energy_and_part(
    emb, energy_block, batch, num_systems, natoms=None, reduce="sum"
):
    r"""一次归约得到报告能量与物理导数使用的未归一化能量。

    $$
     E_b^{part}=\sum_{i\in b}e_i,\qquad
     E_b=E_b^{part}\ \mathrm{或}\ E_b^{part}/n_b.
    $$

    Args:
        emb (dict): 读取node_embedding(N,D,C)，字典字段保持调用方所有权。
        energy_block (nn.Module): 标量节点读出(N,C)到(N,1)。
        batch (torch.Tensor): 节点图索引(N,)。
        num_systems (int): 显式图数B。
        natoms (torch.Tensor | None): mean所需图节点数(B,)。
        reduce (str): sum或mean，仅后者归一化报告能量。

    Returns:
        tuple[torch.Tensor, torch.Tensor]: (energy,energy_part)，均为FP64的(B,)。

    Raises:
        ValueError: 归约名未知或mean缺少natoms。
    """
    if reduce not in ("sum", "mean"):
        raise ValueError(f"reduce can only be sum or mean, got: {reduce}")
    if reduce == "mean" and natoms is None:
        raise ValueError("natoms must be provided when reduce='mean'")
    scalar_embedding = get_l_component_range(
        emb["node_embedding"], l_min=0, l_max=0
    ).squeeze(1)
    node_energy = energy_block(scalar_embedding)
    energy_part = reduce_node_to_system(node_energy, batch, num_systems)
    energy_part = energy_part.view(num_systems)
    energy = energy_part
    if reduce == "mean":
        energy = energy / natoms
    return energy, energy_part


def compute_forces(energy_part, pos, training=True):
    r"""对未归一化图能量求物理位置力。

    $$
     F_i=-\frac{\partial\sum_b E_b^{part}}{\partial r_i}.
    $$

    Args:
        energy_part (torch.Tensor): 与位置连接的未归一化图能量(B,)。
        pos (torch.Tensor): 位置(N,3)，已启用梯度。
        training (bool): 是否创建并保留导数图。

    Returns:
        torch.Tensor: 位置精度的物理力(N,3)。
    """
    (grad,) = scalar_gradients(
        energy_part, (pos,), create_graph=training, retain_graph=training
    )
    return torch.neg(grad)


def compute_forces_and_stress(energy_part, pos, cell, batch, training=True):
    r"""由位置和晶胞梯度同时组装力与对称应力。

    $$
     F=-P,\qquad
     \sigma_b=\frac{\operatorname{sym}(\sum_{i\in b}P_i\otimes r_i
           +A_b^{\mathsf T}G_b)}{|\det A_b|},\quad
     P=\partial E/\partial r,\ G=\partial E/\partial A.
    $$

    Args:
        energy_part (torch.Tensor): 与几何连接的未归一化图能量(B,)。
        pos (torch.Tensor): 可微位置(N,3)。
        cell (torch.Tensor): 可微且非奇异的晶胞(B,3,3)。
        batch (torch.Tensor): 节点图索引(N,)。
        training (bool): 是否创建并保留导数图。

    Returns:
        tuple[torch.Tensor, torch.Tensor]: forces(N,3)及stress(B,9)。
            位置位力按FP64归约，体积采用绝对行列式。
    """
    grads = scalar_gradients(
        energy_part, (pos, cell), create_graph=training, retain_graph=training
    )
    num_systems = cell.shape[0]
    forces = torch.neg(grads[0])
    pos_virial_per_atom = grads[0].unsqueeze(2) * pos.unsqueeze(1)
    pos_virial = reduce_node_to_system(pos_virial_per_atom, batch, num_systems)
    cell_virial = cell.mT @ grads[1]
    virial = (pos_virial + pos_virial.mT + cell_virial + cell_virial.mT) / 2
    volume = torch.det(cell).abs().unsqueeze(-1)
    stress = virial / volume.view(-1, 1, 1)
    return forces, stress.view(-1, 9)


def compute_hessian_vmap(forces_flat, pos, create_graph):
    r"""以标准基协向量的批量VJP计算单系统能量Hessian。

    $$
     H_{ab}=-\partial F_a/\partial r_b.
    $$

    Args:
        forces_flat (torch.Tensor): 已连接位置图的展平力(3*N,)。
        pos (torch.Tensor): 可微位置(N,3)。
        create_graph (bool): 是否为Hessian保留后续导数图。

    Returns:
        torch.Tensor: (3*N,3*N)能量Hessian。
    """
    def grad_component(vec):
        return scalar_gradients(
            -1 * forces_flat,
            (pos,),
            grad_outputs=vec,
            retain_graph=True,
            create_graph=create_graph,
        )[0]

    hessian = torch.vmap(grad_component)(
        torch.eye(
            forces_flat.shape[0], device=forces_flat.device, dtype=forces_flat.dtype
        )
    )
    n_dof = forces_flat.numel()
    return hessian.reshape(n_dof, n_dof)


def compute_hessian(forces, pos, vmap=True, training=False):
    r"""由力的位置导数返回带单图轴的能量Hessian。

    $$
     H_{ab}=\partial^2E/(\partial r_a\partial r_b).
    $$

    Args:
        forces (torch.Tensor): 与位置图连接的物理力(N,3)。
        pos (torch.Tensor): 可微位置(N,3)。
        vmap (bool): True批量VJP，False逐力分量求导。
        training (bool): 是否保留Hessian的后续导数图。

    Returns:
        torch.Tensor: 单系统Hessian(1,3*N,3*N)。
    """
    forces_flat = forces.flatten()
    if vmap:
        h = compute_hessian_vmap(forces_flat, pos, create_graph=training)
    else:
        n = forces_flat.shape[0]
        h = torch.zeros(n, n, device=forces.device, dtype=forces.dtype)
        for i in range(n):
            h[:, i] = scalar_gradients(
                -forces_flat[i],
                (pos,),
                retain_graph=training or i < n - 1,
                create_graph=training,
            )[0].flatten()
    return h.unsqueeze(0)


__all__ = [
    "get_l_component_range",
    "reduce_node_to_system",
    "compute_energy",
    "compute_energy_and_part",
    "compute_forces",
    "compute_forces_and_stress",
    "compute_hessian",
    "compute_hessian_vmap",
]
