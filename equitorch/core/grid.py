"""供 S2、SO(3) 坐标架与重排模型网格共享的固定矩阵投影。"""

import math
import torch
from torch import nn


class GridProjection(nn.Module):
    r"""执行声明的合成与分析投影矩阵对。

    数学定义为

    $$
    \begin{gathered}
    f_{g c}=\sum_j A_{gj}x_{jc},\qquad x_{jc}^{\prime}=\sum_g B_{jg}f_{gc}
    \end{gathered}
    $$

    Args:
        to_grid (torch.Tensor): 形状为 (G,J) 的合成矩阵。
        from_grid (torch.Tensor): 形状为 (J,G) 的匹配分析矩阵。
        layout (object | None): 可选的不可变系数布局元数据。
        grid_shape (typing.Sequence[int] | None): 可选物理采样或函数形状，维度乘积为 G。

    Shape: 形状
        系数 `(...,J,C)` 与网格值 `(...,G,C)` 相互映射。C 和全部前导轴
        独立，轴的语义由调用方声明。

    Note: 说明
        实际矩阵作为持久模型常量保存，设备与精度迁移和检查点重载均保留来源
        舍入及固定基底变换。
    """

    def __init__(self, to_grid, from_grid, *, layout=None, grid_shape=None):
        super().__init__()
        if to_grid.ndim != 2 or from_grid.shape != to_grid.T.shape:
            raise ValueError("Projection synthesis/analysis matrix axes differ")
        if not torch.isfinite(to_grid).all() or not torch.isfinite(from_grid).all():
            raise ValueError("Projection matrices must be finite")
        self.layout = layout
        self.grid_shape = tuple(
            (to_grid.shape[0],) if grid_shape is None else grid_shape
        )
        self.grid_size, self.coefficient_dim = to_grid.shape
        if (
            not self.grid_shape
            or any(
                isinstance(size, bool) or not isinstance(size, int) or size < 1
                for size in self.grid_shape
            )
            or math.prod(self.grid_shape) != self.grid_size
        ):
            raise ValueError("Grid shape must multiply to the sampling dimension")
        if layout is not None and layout.dim != self.coefficient_dim:
            raise ValueError("Coefficient layout dimension differs from matrices")
        self.register_buffer("to_grid_mat", to_grid.detach().clone())
        self.register_buffer("from_grid_mat", from_grid.detach().clone())

    def to_grid(self, x):
        r"""对 (...,J,C) 系数应用合成投影并保留独立通道轴。"""
        if x.ndim < 2 or x.shape[-2] != self.coefficient_dim:
            raise ValueError("Projection coefficient shape differs")
        return torch.einsum("gj,...jc->...gc", self.to_grid_mat, x)

    def from_grid(self, x):
        r"""对 (...,G,C) 网格值应用求积分析投影，非线性恢复精度取决于求积规则。"""
        if x.ndim < 2 or x.shape[-2] != self.grid_size:
            raise ValueError("Projection grid shape differs")
        return torch.einsum("jg,...gc->...jc", self.from_grid_mat, x)
