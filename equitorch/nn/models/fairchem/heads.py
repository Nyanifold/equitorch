r"""UMA 的独立线性能量/向量头与MLP几何导数头。

来源为 fairchem/core/models/uma/escn_md.py，字段、归约与导数配置按实际
头结构定义，标量网络与物理导数复用共享设施。
"""

from __future__ import annotations

from contextlib import nullcontext
import torch
import torch.nn as nn
from ....core.o2_o3 import ToEuc
from .so3 import SO3_Linear

from .outputs import (
    compute_energy,
    compute_energy_and_part,
    compute_forces,
    compute_forces_and_stress,
    compute_hessian,
)


class Linear_Energy_Head(nn.Module):
    r"""读取不变原子标量并使用共享能量设施归约。

    数学定义为

    $$
    \begin{gathered}
    E_b=\operatorname{reduce}_{i:b(i)=b}\operatorname{energy\_block}(x_i^{(0)})
    \end{gathered}
    $$

    字典接口

    - 必需读取 `data["batch"]`、`data["natoms"]`、`emb["node_embedding"]`。
    - 写入与输出 `energy`。
    - 返回与副作用 返回仅含所列输出的新字典。
    - 字段命名 固定键名。

    Args:
        backbone (torch.nn.Module): 提供 sphere_channels 的原生主干。
        reduce (str): sum 或 mean 图归约。
    """

    def __init__(self, backbone, reduce="sum"):
        super().__init__()
        self.reduce = reduce
        self.energy_block = nn.Linear(backbone.sphere_channels, 1)

    def forward(self, data, emb):
        r"""由各节点标量系数返回图能量。"""
        return {
            "energy": compute_energy(
                emb,
                self.energy_block,
                data["batch"],
                len(data["natoms"]),
                natoms=data["natoms"],
                reduce=self.reduce,
            )
        }


class Linear_Force_Head(nn.Module):
    r"""使用共享 SO(3) 线性映射和 ToEuc 读取笛卡尔向量。

    数学定义为

    $$
    \begin{gathered}
    \mathbf F_i=C_{\rm Cartesian}P_{l=1}L(x_i)
    \end{gathered}
    $$

    字典接口

    - 必需读取 `emb["node_embedding"]`。
    - 写入与输出 `forces`。
    - 返回与副作用 返回仅含所列输出的新字典。
    - 字段命名 固定键名。

    `data` 为统一头接口参数，本头的前向直接使用嵌入字典。

    Args:
        backbone (torch.nn.Module): 提供 sphere_channels 的原生主干。
    """

    def __init__(self, backbone):
        super().__init__()
        self.linear = SO3_Linear(backbone.sphere_channels, 1, lmax=1)
        self.cartesian = ToEuc("1x1")

    def forward(self, data, emb):
        r"""由 l=1 系数块返回直接预测物理力 (N,3)。"""
        projected = self.linear(emb["node_embedding"][:, :4])[:, 1:4, 0]
        return {"forces": self.cartesian(projected)}


class MLP_EFS_Head(nn.Module):
    r"""共享标量多层感知机与物理能量、力及应力导数读出。

    数学定义为

    $$
    \begin{aligned}
    E_b^{part}&=\sum_{i:b(i)=b}\operatorname{MLP}(x_i^{(0)}),\\
    E_b&=E_b^{part}\ \mathrm{或}\ E_b^{part}/n_b,\\
    \mathbf F_i&=-\partial\sum_bE_b^{part}/\partial\mathbf r_i,\qquad
    \sigma_b=V_b^{-1}\partial E_b^{part}/\partial\epsilon_b.
    \end{aligned}
    $$

    字典接口

    - 必需读取 `data["batch"]`、`data["natoms"]`、`emb["node_embedding"]`。
    - 条件读取 梯度力或 Hessian 读取 `data["pos"]`，梯度应力还读取 `data["cell"]`。Hessian 仅接受单个图。
    - 写入与输出 始终输出 `energy`、`embeddings`，导数配置按分支输出 `forces`、`stress`、`hessian`。设置 `prefix` 时 energy/forces/stress/hessian 的外层键为 `prefix + "_" + name`，`embeddings` 保持固定名。 `embeddings` 是 node_embedding 的分离梯度视图。
    - 返回与副作用 返回仅含所列输出的新字典。
    - 字段命名 `wrap_property=True` 时每个外层值为 `{name: tensor}`，内层 name 是未加 prefix 的属性名。False 时直接存张量。

    Args:
        backbone (torch.nn.Module): 提供通道数和 regress_config 的当前主干。
        reduce: 图能量 sum 或 mean。导数使用未归一化 energy_part，保留实际来源
            均值读出语义。
        prefix: 可选物理输出前缀，嵌入保留原键。
        wrap_property: 是否将张量输出封装在其属性名下。
        energy_block: 可选显式标量读出，None 构造当前来源的三层 SiLU 网络。

    Shape: 形状
        节点嵌入 (N,D,C) 及规范几何生成图能量 (B,)、分离的嵌入 (N,D,C)、
        可选力 (N,3)、应力 (B,9) 以及显式启用的单系统 Hessian。
        调用读出头前须构建具有坐标连接的计算图。
    """

    def __init__(
        self,
        backbone,
        reduce: str = "sum",
        prefix: str | None = None,
        wrap_property: bool = True,
        *,
        energy_block: nn.Module | None = None,
    ):
        super().__init__()
        self.reduce = reduce
        self.prefix = prefix
        self.wrap_property = wrap_property
        self.sphere_channels = backbone.sphere_channels
        self.hidden_channels = backbone.hidden_channels
        self.energy_block = (
            energy_block
            if energy_block is not None
            else nn.Sequential(
                nn.Linear(self.sphere_channels, self.hidden_channels, bias=True),
                nn.SiLU(),
                nn.Linear(self.hidden_channels, self.hidden_channels, bias=True),
                nn.SiLU(),
                nn.Linear(self.hidden_channels, 1, bias=True),
            )
        )
        self.regress_config = backbone.regress_config

    def forward(self, data, emb):
        r"""按声明的来源自动微分策略执行，包括外部无梯度上下文中的调用。"""
        gradients = self.regress_config.forces and not self.regress_config.direct_forces
        with torch.enable_grad() if gradients else nullcontext():
            return self._compute(data, emb)

    def _compute(self, data, emb):
        energy, energy_part = compute_energy_and_part(
            emb,
            self.energy_block,
            data["batch"],
            len(data["natoms"]),
            natoms=data["natoms"],
            reduce=self.reduce,
        )
        ekey = f"{self.prefix}_energy" if self.prefix else "energy"
        fkey = f"{self.prefix}_forces" if self.prefix else "forces"
        skey = f"{self.prefix}_stress" if self.prefix else "stress"

        out = {}
        out[ekey] = {"energy": energy} if self.wrap_property else energy
        embeddings = emb["node_embedding"].detach()
        out["embeddings"] = (
            {"embeddings": embeddings} if self.wrap_property else embeddings
        )
        training = self.training

        forces = None
        if self.regress_config.stress and not self.regress_config.direct_stress:
            forces, stress = compute_forces_and_stress(
                energy_part,
                data["pos"],
                data["cell"],
                batch=data["batch"],
                training=training or self.regress_config.hessian,
            )
            out[fkey] = {"forces": forces} if self.wrap_property else forces
            out[skey] = {"stress": stress} if self.wrap_property else stress
        elif self.regress_config.forces and not self.regress_config.direct_forces:
            forces = compute_forces(
                energy_part,
                data["pos"],
                training=training or self.regress_config.hessian,
            )
            out[fkey] = {"forces": forces} if self.wrap_property else forces

        if self.regress_config.hessian:
            if forces is None:
                raise ValueError(
                    "Hessian computation requires forces. "
                    "Please enable regress_forces or regress_stress."
                )
            if data["natoms"].numel() != 1:
                raise ValueError(
                    f"Hessian computation requires exactly 1 system in batch, "
                    f"found {data['natoms'].numel()}"
                )
            hessian = compute_hessian(
                forces,
                data["pos"],
                vmap=self.regress_config.hessian_vmap,
                training=training or self.regress_config.hessian,
            )
            hkey = f"{self.prefix}_hessian" if self.prefix else "hessian"
            out[hkey] = {"hessian": hessian} if self.wrap_property else hessian
        return out


__all__ = ["MLP_EFS_Head", "Linear_Energy_Head", "Linear_Force_Head"]
