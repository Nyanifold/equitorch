r"""UMA 标量与四极矩读出及对称张量重建。

来源为 fairchem/core/models/uma/escn_md.py 的MLP_Stress_Head，
SymmetricTensorReadout使用native/factorized路径重建物理笛卡尔应力。
"""

from __future__ import annotations

import torch.nn as nn

from .outputs import get_l_component_range, reduce_node_to_system
from .so3 import SO3_Linear
from ...readouts.tensor_readout import SymmetricTensorReadout


class MLP_Stress_Head(nn.Module):
    r"""使用多层感知机直接预测应力张量。

    签名与参考 MLP_Stress_Head 一致，直接应力按独立读出定义。

    数学定义为

    $$
    \begin{aligned}
    s_b&=\operatorname{reduce}_{i\in b}\operatorname{scalar\_block}(x_i^{(0)}),\\
    q_b&=\operatorname{reduce}_{i\in b}P_{l=2}L_2(x_i),\\
    \sigma_b&=\operatorname{Reconstruct}(s_b,q_b).
    \end{aligned}
    $$

    字典接口

    - 必需读取 `data_dict["batch"]`、`data_dict["natoms"]`、`emb["node_embedding"]`。
    - 写入与输出 `stress`。
    - 返回与副作用 返回仅含所列输出的新字典。
    - 字段命名 固定键名。
    """

    def __init__(self, backbone, reduce: str = "mean"):
        super().__init__()
        self.reduce = reduce
        assert reduce in ["sum", "mean"]
        self.sphere_channels = backbone.sphere_channels
        self.hidden_channels = backbone.hidden_channels

        self.scalar_block = nn.Sequential(
            nn.Linear(self.sphere_channels, self.hidden_channels, bias=True),
            nn.SiLU(),
            nn.Linear(self.hidden_channels, self.hidden_channels, bias=True),
            nn.SiLU(),
            nn.Linear(self.hidden_channels, 1, bias=True),
        )

        self.l2_linear = SO3_Linear(backbone.sphere_channels, 1, lmax=2)
        self.tensor_readout = SymmetricTensorReadout(
            coefficient_basis="native", execution="factorized"
        )

    def forward(self, data_dict: dict, emb: dict) -> dict:
        num_systems = len(data_dict["natoms"])
        batch = data_dict["batch"]

        # l=0 迹部分
        scalar_embedding = get_l_component_range(
            emb["node_embedding"], l_min=0, l_max=0
        ).squeeze(1)
        node_scalar = self.scalar_block(scalar_embedding).view(-1)
        iso_stress = reduce_node_to_system(node_scalar, batch, num_systems)
        if self.reduce == "mean":
            iso_stress = iso_stress / data_dict["natoms"]

        # l=2 对称无迹部分
        l0l1l2_embedding = get_l_component_range(
            emb["node_embedding"], l_min=0, l_max=2
        )
        l2_output = self.l2_linear(l0l1l2_embedding)
        node_l2 = (
            get_l_component_range(l2_output, l_min=2, l_max=2).view(-1, 5).contiguous()
        )
        aniso_stress = reduce_node_to_system(node_l2, batch, num_systems)
        if self.reduce == "mean":
            aniso_stress = aniso_stress / data_dict["natoms"].unsqueeze(1)

        stress = self.tensor_readout.parts(iso_stress[:, None], aniso_stress)

        return {"stress": stress}


__all__ = ["MLP_Stress_Head"]
