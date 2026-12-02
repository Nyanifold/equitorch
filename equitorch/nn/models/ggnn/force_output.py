r"""EquFlash 与 EquFlashV2 的边导数物理读出。

edge_vec 为发送端减接收端的周期位移，读出按该方向组织力的符号。
应力采用 edge_vec 与边梯度的外积和有符号晶胞体积。
"""

from __future__ import annotations

import torch
import torch.nn as nn
from ....core.scatter import ScatterSum
from ...readouts.physical_readout import scalar_gradients


class ForceStressOutputFromEdge(nn.Module):
    r"""由边能量梯度归约笛卡尔力与应力。

    数学定义为

    $$
     \begin{aligned}
     g_e&=\partial E/\partial v_e,\\
     F_i&=\sum_{e:edge[0,e]=i}g_e-\sum_{e:edge[1,e]=i}g_e,\\
     \sigma_b&=\det(cell_b)^{-1}\sum_{e\in b}v_e\otimes g_e.
     \end{aligned}
    $$

    symmetrize=True 时在体积除法前取外积和的对称部分。

    字典接口

    - 读取 total_energy、edge_vec (E,3)、edge_index (2,E)、batch (N,)、natoms (B,)、cell (B,3,3)。
    - 字典写入为空，返回 forces (N,3) 与 stress (B,9) 的张量元组。
    - edge_vec 须在产生能量前启用梯度，字典键固定。

    Args:
        symmetrize: 是否对称化应力外积，V1 False，V2 True。
        per_graph: True 按节点所属图归约，False 使用全节点和并广播到给定晶胞。

    Note:
        应力先按发送节点累加，再按图处理，除数为有符号 det(cell)。
        训练保留导数图，评估 create_graph/retain_graph 为 False。
        未连接边变量时返回规范零，实际来源读出的该情形会报错。
    """

    def __init__(self, *, symmetrize: bool = False, per_graph: bool = True):
        super().__init__()
        if not isinstance(symmetrize, bool) or not isinstance(per_graph, bool):
            raise ValueError("symmetrize and per_graph must be bool")
        self.symmetrize = symmetrize
        self.per_graph = per_graph
        self.node_sum = ScatterSum()
        self.graph_sum = ScatterSum()

    def get_grad_key(self):
        r"""返回该读出求导的边位移字段名。

        Returns:
            str: 固定字段 edge_vec。
        """
        return "edge_vec"

    def forward(self, batch):
        r"""对全部图能量之和求边梯度并执行物理归约。

        Args:
            batch (dict): 包含已连接能量和所需图/晶胞字段的工作字典。

        Returns:
            tuple[torch.Tensor,torch.Tensor]: 笛卡尔 forces (N,3) 与行优先 stress (B,9)。
        """
        tot_num = batch["batch"].shape[0]
        rij = batch["edge_vec"]
        if not rij.requires_grad:
            raise ValueError(
                "Edge derivative input must require gradients before forward"
            )
        energy = batch["total_energy"]
        edge_idx = batch["edge_index"]
        grad = scalar_gradients(
            energy,
            [rij],
            create_graph=self.training,
            retain_graph=self.training,
            allow_unused=True,
        )
        cell_volume = torch.linalg.det(batch["cell"])

        fij = grad[0]

        if fij is None:
            return rij.new_zeros(tot_num, 3), rij.new_zeros(batch["natoms"].shape[0], 9)

        pf = self.node_sum(fij, edge_idx[0], tot_num)
        nf = self.node_sum(fij, edge_idx[1], tot_num)
        forces = pf - nf

        _virial = (rij.unsqueeze(-1) * fij.unsqueeze(-2)).reshape(-1, 9)

        _s = self.node_sum(_virial, edge_idx[1], tot_num)

        if self.per_graph:
            sout = self.graph_sum(_s, batch["batch"], batch["natoms"].shape[0])
        else:
            sout = torch.sum(_s, dim=0)

        if self.symmetrize:
            matrix = sout.reshape(-1, 3, 3)
            sout = ((matrix + matrix.transpose(-1, -2)) * 0.5).reshape(-1, 9)
        stress = sout / cell_volume.unsqueeze(-1)

        return forces, stress


__all__ = ["ForceStressOutputFromEdge"]
