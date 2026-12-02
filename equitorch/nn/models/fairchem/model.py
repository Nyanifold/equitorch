r"""UMA 主干与能量、直接力及配置几何导数头的模型组合。
"""

from __future__ import annotations

from typing import Optional

import torch.nn as nn

from ....data.keys import (
    BATCH_KEY,
    CELL_KEY,
    FORCES_KEY,
    POSITIONS_KEY,
    TOTAL_ENERGY_KEY,
    STRESS_KEY,
)
from ...mlp import _resolve_keys
from .escn_md import eSCNMDBackbone
from .outputs import compute_energy, get_l_component_range
from .so3 import SO3_Linear
from ....core.o2_o3 import ToEuc
from .heads import MLP_EFS_Head
from .physical_model import run_physical_model


class FairchemEnergyModel(nn.Module):
    r"""组合标量能量读出与可选直接力预测。

    数学定义为

    $$
    \begin{gathered}
    E_b=\operatorname{reduce}_{i:b(i)=b}\operatorname{energy\_block}(x_i^{(0)}),\qquad\mathbf F_i=C_{\rm Cartesian}P_{l=1}\operatorname{direct\_force\_head}(x_i)
    \end{gathered}
    $$

    能量 reduce 为 sum 或 mean，直接力按 direct_forces 配置启用。

    字典接口

    - 必需读取 所传 backbone 的图字段，随后读取其 `node_embedding`、`batch`、`natoms`。
    - 条件读取 `pos`、`atomic_numbers`、`batch`、`natoms`、`charge`、`spin`。 `otf_graph=False` 还需 `edge_index`、`unit_shifts`、`cell`，True 时消费可选 `cell`、`pbc`。类别编码时须有固定键 `conditions`，内部包含准备后的 `charge`、`spin`，物理 `charge`、`spin` 仍用于通道平衡。数据集嵌入启用时须有 `dataset_embedding_route`。
    - 写入与输出 `total_energy`，`direct_forces=True` 时写 `forces`，同时返回主干留下的图和特征字段。
    - 返回与副作用 更新主干返回的字典并作为结果返回。
    - 字段命名 所列为默认实际键名，经过本模块 `key_mapping` 解析后使用。 底层主干自己的映射须按其契约配置。

    Args:
        backbone: 原生球面主干。
        energy_block: 显式标量读出，None 使用来源 SiLU 网络。
        reduce: 图能量 sum 或 mean 归约。
        direct_forces: 是否从 l=1 系数直接预测向量。
        key_mapping: 显式输入与输出图字段名。

    Shape: 形状
        含显式 natoms (B,) 的规范图生成 total_energy (B,) 及可选直接预测
        forces (N,3)。该路径遵循调用方梯度模式。
    """

    def __init__(
        self,
        backbone: eSCNMDBackbone,
        energy_block: Optional[nn.Module] = None,
        reduce: str = "sum",
        direct_forces: bool = False,
        key_mapping: Optional[dict[str, str]] = None,
    ):
        super().__init__()
        self.backbone = backbone
        self.reduce = reduce
        self.direct_forces = direct_forces
        self.sphere_channels = backbone.sphere_channels
        self.hidden_channels = backbone.hidden_channels

        if energy_block is None:
            energy_block = nn.Sequential(
                nn.Linear(self.sphere_channels, self.hidden_channels, bias=True),
                nn.SiLU(),
                nn.Linear(self.hidden_channels, self.hidden_channels, bias=True),
                nn.SiLU(),
                nn.Linear(self.hidden_channels, 1, bias=True),
            )
        self.energy_block = energy_block

        if direct_forces:
            self.direct_force_head = SO3_Linear(self.sphere_channels, 1, lmax=1)
        else:
            self.direct_force_head = None

        self.cartesian = ToEuc("1x1") if direct_forces else None

        self._keys = _resolve_keys(
            key_mapping,
            {
                "pos": POSITIONS_KEY,
                "batch": BATCH_KEY,
                "natoms": "natoms",
                "node_embedding": "node_embedding",
                "total_energy": TOTAL_ENERGY_KEY,
                "forces": FORCES_KEY,
            },
        )

    def forward(self, data: dict) -> dict:
        data = self.backbone(data)

        node_embedding = data[self._keys["node_embedding"]]
        batch = data[self._keys["batch"]]
        natoms = data[self._keys["natoms"]]
        num_systems = natoms.shape[0]
        energy = compute_energy(
            {"node_embedding": node_embedding},
            self.energy_block,
            batch,
            num_systems=num_systems,
            natoms=natoms,
            reduce=self.reduce,
        )
        data[self._keys["total_energy"]] = energy

        if self.direct_forces:
            l0_l1 = get_l_component_range(node_embedding, 0, 1)
            out = self.direct_force_head(l0_l1)  # (N, 4, 1)
            l1 = out[:, 1:4, 0]  # equitorch l=1 基 (y,z,x)
            data[self._keys["forces"]] = self.cartesian(l1)

        return data


class FairchemGradientModel(nn.Module):
    r"""组合原生 UMA 主干与配置的导数输出头。

    数学定义为

    $$
    \begin{gathered}
    \mathbf F_i=-\frac{\partial E^{part}}{\partial\mathbf r_i},\quad\sigma_b=|\det C_b|^{-1}\frac{\partial E^{part}}{\partial\epsilon_b},\quad H_{ij}=\frac{\partial^2E^{part}}{\partial\mathbf r_i\partial\mathbf r_j}
    \end{gathered}
    $$

    字典接口

    - 必需读取 所传 backbone 的输入字段以及 `pos`、`cell`、`batch`、`natoms`。
    - 条件读取 `otf_graph=False` 还需 `edge_index`、`unit_shifts`、`cell`，True 时消费可选 `cell`、`pbc`。类别编码时须有固定键 `conditions`，内部包含准备后的 `charge`、`spin`，物理 `charge`、`spin` 仍用于通道平衡。数据集嵌入启用时须有 `dataset_embedding_route`。 可选 `batch_full` 须与 `batch` 声明同一节点域，物理执行助手在工作图内写入 `batch_full`。
    - 写入与输出 头返回的 `energy` 转写为 `total_energy`。其他声明属性按实际返回写 `embeddings`、`forces`、`stress`、`hessian`，默认 EFS 头始终有 energy 和 embeddings，同时返回原输入字段。
    - 返回与副作用 浅复制输入建立工作图，再将物理头输出合入另一份输入浅副本。
    - 字段命名 所列为默认实际键名，经过本模块 `key_mapping` 解析后使用。 物理助手使用规范 `pos`、`cell`、`batch`、`natoms`，包装先准备这些键。

    Args:
        backbone: 显式包含 regress_config 的原生主干，标志选择力、应力及
            Hessian 输出和直接预测或导数域。
        energy_block: 可选标量节点读出，None 使用来源多层感知机。
        reduce: 报告能量的 sum 或 mean 规则。物理导数始终使用未归一化 energy_part。
        key_mapping: 显式规范输入与输出字段名。

    Shape: 形状
        规范图生成 total_energy (B,)、分离嵌入 (N,D,C)、配置的 forces (N,3)、
        stress (B,9) 和单系统 Hessian。主干执行前启用几何张量的自动微分，包括无梯度上下文中的调用。
    """

    def __init__(
        self,
        backbone: eSCNMDBackbone,
        energy_block: Optional[nn.Module] = None,
        reduce: str = "sum",
        key_mapping: Optional[dict[str, str]] = None,
    ):
        super().__init__()
        self.backbone = backbone
        self.head = MLP_EFS_Head(
            backbone, reduce=reduce, wrap_property=False, energy_block=energy_block
        )
        self._keys = _resolve_keys(
            key_mapping,
            {
                "pos": POSITIONS_KEY,
                "cell": CELL_KEY,
                "batch": BATCH_KEY,
                "natoms": "natoms",
                "total_energy": TOTAL_ENERGY_KEY,
                "forces": FORCES_KEY,
                "stress": STRESS_KEY,
                "hessian": "hessian",
                "embeddings": "embeddings",
            },
        )

    def forward(self, data: dict) -> dict:
        r"""返回声明的 UMA 输出并保留输入字典。"""
        graph = dict(data)
        for name in ("pos", "cell", "batch", "natoms"):
            graph[name] = data[self._keys[name]]
        output = run_physical_model(
            self.backbone, self.head, graph, self.head.regress_config
        )
        result = dict(data)
        for name, value in output.items():
            key = "total_energy" if name == "energy" else name
            result[self._keys[key]] = value
        return result


__all__ = ["FairchemEnergyModel", "FairchemGradientModel"]
