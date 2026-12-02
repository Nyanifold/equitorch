r"""Allegro 的逐类余弦窗径向嵌入。

参考实现位于 [spline.py](https://github.com/mir-group/allegro/blob/8bd074c87645b3f0c3c0cd45c73db3fea4eb270f/allegro/nn/spline.py)。每类保存独立通道与
基函数权重，有限支撑基由共享 cosine_spline 求值。
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from ....core.radial_functions import cosine_spline
from ....data.species import validate_type_indices


class PerClassSpline(nn.Module):
    r"""逐类样条径向嵌入（Allegro PerClassSpline 参数化）。

    每个类（= 边类型对）一张样条权重表 $W^{(c)} \in
    \mathbb{R}^{C \times S}$（$S$ = 样条基函数数），输入归一化距离
    $x \in [0, 1]$ 上的有限支撑余弦差平方窗基：

    $$
     \begin{gathered}
     \psi_s(x)=\tfrac14[1-\cos(\kappa(x-\mathrm{lower}_s))]^2
     \mathbf1_{\mathrm{lower}_s\le x\le\mathrm{upper}_s},\\
     \kappa=2\pi/\delta,\qquad\delta=(h+1)/S.
     \end{gathered}
    $$

    h 为 spline_span，S 为 num_splines。

    输出为逐类查表权重与基函数的矩阵乘积：
    $y_{eo}=\sum_s W_{class(e),o,s}\,\psi_s(x_e)$，其中 o 为输出通道。

    Args:
        num_classes (int): 类数（`index_select` 查表维度）。
        num_channels (int): 输出通道数。
        num_splines (int): 样条基函数数。
        spline_span (int): 重叠的样条基函数数（`0 <= spline_span <= num_splines`）。
        dtype (torch.dtype | None): 窗口缓冲区与 Embedding 的构造精度，
            None 使用 torch.get_default_dtype()。

    Shape:
        归一化距离 x 为浮点 (E,1)。
        类号为整数 (E,)，处于 [0,num_classes)。
        输出为 (E,C) 不变标量。

    Attributes:
        frequency: 乘归一化窗坐标的Python标量，转换按完整窗口基定义核对。
    """

    def __init__(
        self,
        num_classes: int,
        num_channels: int,
        num_splines: int,
        spline_span: int,
        dtype: Optional[torch.dtype] = None,
    ):
        super().__init__()

        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 1
            for value in (num_classes, num_channels, num_splines)
        ):
            raise ValueError("Spline class/channel/basis counts must be positive integers")
        if (
            isinstance(spline_span, bool)
            or not isinstance(spline_span, int)
            or not 0 <= spline_span <= num_splines
        ):
            raise ValueError("Spline span must be an integer in 0..num_splines")

        # === save inputs parameters ===
        self.num_classes = num_classes
        self.num_channels = num_channels
        self.num_splines = num_splines
        self.spline_span = spline_span
        # 参考默认 _GLOBAL_DTYPE（恒 fp64）；equitorch 默认跟随 torch.get_default_dtype()
        self.dtype = torch.get_default_dtype() if dtype is None else dtype

        # === spline grid parameters ===
        lower = (
            torch.arange(
                -self.spline_span, self.num_splines - spline_span, dtype=self.dtype
            )
            / self.num_splines
        )
        diff = (self.spline_span + 1) / self.num_splines

        self.register_buffer("lower", lower)
        self.register_buffer("upper", lower + diff)
        self.frequency = 2 * math.pi / diff

        # === use torch.nn.Embedding for spline weights ===
        self.class_embed = nn.Embedding(
            num_embeddings=self.num_classes,
            embedding_dim=self.num_channels * self.num_splines,
            dtype=self.dtype,
        )

    def extra_repr(self) -> str:
        msg = f"num classes : {self.num_classes}\n"
        msg += f"num channels: {self.num_channels}\n"
        msg += f"num splines : {self.num_splines}\n"
        msg += f"spline span : {self.spline_span}"
        return msg

    def forward(self, x: torch.Tensor, classes: torch.Tensor) -> torch.Tensor:
        r"""按类号选择权重并与固定窗口基收缩。

        Args:
            x (torch.Tensor): 浮点归一化距离 (E,1)。
            classes (torch.Tensor): 模型表域内的整数类号 (E,)，支持 INT8/UINT8/INT16/INT32/INT64，
                求值前转换为 INT64。

        Returns:
            torch.Tensor: 不变标量嵌入 (E,num_channels)。
        """
        if (
            classes.ndim != 1
            or x.ndim != 2
            or x.shape != (classes.shape[0], 1)
            or not x.is_floating_point()
        ):
            raise ValueError("Spline inputs require floating (E,1) and integer classes (E,)")
        classes = validate_type_indices(classes, self.num_classes, name="spline classes")
        # index out weights based on classes: -> (z, num_channels, num_splines)
        spline_weights = self.class_embed(classes).view(
            classes.size(0), self.num_channels, self.num_splines
        )
        spline_basis = self._get_basis(x)
        # (z, num_channels, num_splines) @ (z, num_splines, 1) -> (z, num_channels)
        return torch.bmm(spline_weights, spline_basis.unsqueeze(-1)).squeeze(-1)

    def _get_basis(self, x: torch.Tensor) -> torch.Tensor:
        r"""用共享cosine_spline求值固定上下界的有限支撑窗基。
        """
        return cosine_spline(x, self.lower, self.upper, self.frequency)
