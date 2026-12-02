"""使用现有表示原语的固定布局与基变换计划。"""

from __future__ import annotations

import torch
from torch import nn

from ...irreps import Irreps, IrrepsLayout
from ...core.rotation import RepresentationAction, representation_from_matrix


class FixedBasisRotation(nn.Module):
    r"""在显式布局中组合固定表示矩阵与RepresentationAction。

    $$
     y^{l,p}_{amc}=\sum_nD^l_{mn}(R)x^{l,p}_{anc}.
    $$

    构造时以FP64计算固定正旋转的打包表示矩阵，矩阵作为持久缓冲区保存。
    前向按实际副本与通道声明显式展平前导轴，应用同一矩阵后恢复输入形状。

    Args:
        layout: 明确基础multiplicity、通道和存储轴的IrrepsLayout。
        rotation: 两坐标基间固定正旋转，形状(3,3)。

    Shape:
        普通(...,D)或带通道(...,D,C)输入，输出形状相同。

    Note:
        matrix随标准Module.to迁移，前向特征与矩阵使用匹配的dtype/device。
        空表示在reshape(-1,0)的前导轴展平处产生RuntimeError。
    """

    def __init__(self, layout: IrrepsLayout, rotation: torch.Tensor):
        super().__init__()
        self.layout = layout
        true_irreps = Irreps(
            [
                (block.multiplicity * layout.channels, block.irrep)
                for block in layout.blocks
            ]
        )
        self.action = RepresentationAction(true_irreps)
        matrix = representation_from_matrix(
            layout.irreps, rotation.double().reshape(1, 3, 3)
        )[0]
        self.register_buffer("matrix", matrix)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r"""按声明形状应用固定逐表示矩阵。

        Args:
            x: 与layout声明一致、dtype/device与matrix匹配的特征。

        Returns:
            torch.Tensor: 与输入形状相同的基旋转结果。
        """
        self.layout.validate(x)
        result = self.action(x.reshape(-1, self.layout.flat_dim), rep=self.matrix)
        return result.reshape_as(x)
