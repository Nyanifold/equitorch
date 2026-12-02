r"""GGNN 边能量模型的物理求导与输出组装。
"""

import torch
from torch import nn


class EdgeEnergyModel(nn.Module):
    r"""将声明的边能量核心连接到力和应力读出。

    子类提供 forward_energy、regress_forces、regress_stress 和 force_output。
    前向在任一导数请求下对 edge_vec 原位启用梯度，调用能量核心，再返回
    新的 energy/atomic_energy/forces/stress 输出字典。字段和形状随子类声明。
    """

    def forward(self, batch):
        r"""执行能量核心及请求的物理输出。

        Args:
            batch (dict): 含边位移、拓扑、物种和所需图/晶胞字段的工作字典。

        Returns:
            dict: 新输出字典，能量核心同时按其契约更新输入工作字典。
        """
        need_grad = self.regress_forces or self.regress_stress
        with (
            torch.enable_grad()
            if need_grad
            else torch.set_grad_enabled(torch.is_grad_enabled())
        ):
            if need_grad:
                batch["edge_vec"].requires_grad_(True)
            batch = self.forward_energy(batch)
            out = {
                "energy": batch["total_energy"],
                "atomic_energy": batch["atomic_energy"],
            }
            if need_grad:
                forces, stress = self.force_output(batch)
                if self.regress_forces:
                    out["forces"] = forces
                if self.regress_stress:
                    out["stress"] = stress
            return out
