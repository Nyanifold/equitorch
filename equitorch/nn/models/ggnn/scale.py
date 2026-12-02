r"""EquFlash/EquFlashV2 的物种系数表仿射包装。
"""

from __future__ import annotations

from typing import Union

import torch
from ...readouts.scaling import ScalarScaleShift


class SpeciesWiseRescale(ScalarScaleShift):
    r"""按显式物种行应用共享 ScalarScaleShift。

    数学定义为

    $$
     y_i=s_{z_i}x_i+b_{z_i}.
    $$

    Args:
        shift: Python float 或按原子序数索引的值列表。
        scale: Python float 或按原子序数索引的值列表。
        type_map (dict[int,int]): 原子序数到模型行的双射。
        train_shift: 平移 Parameter 是否可训练。
        train_scale: 缩放 Parameter 是否可训练。

    Shape:
        标量性质 (N,K) 与类型编号 (N,) 输入，(N,K) 输出。

    Note:
        系数表初始固定 FP32，随后随 Module.to 迁移，两个表均保持 Parameter 身份。
    """

    def __init__(
        self,
        shift: Union[list, float],
        scale: Union[list, float],
        type_map,
        train_shift: bool = False,
        train_scale: bool = False,
    ):
        num_species = len(type_map)
        if isinstance(shift, float):
            shift = [shift] * num_species
        else:
            shift = [shift[z] for z in sorted(type_map, key=lambda x: type_map[x])]
        if isinstance(scale, float):
            scale = [scale] * num_species
        else:
            scale = [scale[z] for z in sorted(type_map, key=lambda x: type_map[x])]

        super().__init__(
            torch.tensor(scale, dtype=torch.float32),
            torch.tensor(shift, dtype=torch.float32),
            scale_mode="indexed",
            shift_mode="indexed",
            scale_trainable=train_scale,
            shift_trainable=train_shift,
        )


__all__ = ["SpeciesWiseRescale"]
