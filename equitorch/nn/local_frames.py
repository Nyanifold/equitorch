"""全频局部坐标映射与表示系数恢复。"""

import torch
from torch import nn

from ..irreps import ChanneledIrreps, IrrepsLayout
from ..core import (
    RepresentationMatrix,
    RepresentationAction,
    SO3ToSO2,
    SO2ToSO3,
)
from .geometry import EdgeFrame


class LocalFrameMap(nn.Module):
    r"""在精确 +Z 边坐标中限制完整 SO(3) 表示及恢复全局系数。

    数学定义为

    $$
    \begin{gathered}
    x_{\rm local}=P D(R)x,\qquad x_{\rm global}=D(R)^{-1}P^{\mathsf T}x_{\rm local}
    \end{gathered}
    $$

    Args:
        irreps (Irreps | ChanneledIrreps | str | tuple): 普通或显式带通道的 SO(3) 表示，支持不同 degree 的 multiplicity。

    Shape:
        特征为 (...,D) 或 (...,D,C)，几何为 (...,3)。所有频率均保留。
        matrices 返回可复用的正、逆打包表示矩阵。
    """

    def __init__(self, irreps):
        super().__init__()
        self.layout = IrrepsLayout(irreps)
        if not self.layout.blocks or self.layout.irreps.has_parity:
            raise ValueError("Local frames require nonempty SO(3) irreps")
        self.matrix = RepresentationMatrix(self.layout.irreps)
        self.action = RepresentationAction(irreps)
        self.restrict = SO3ToSO2(irreps, mmax=self.layout.irreps.lmax)
        self.local_irreps = (
            ChanneledIrreps(self.restrict.so2_irreps, self.layout.channels)
            if self.layout.channeled
            else self.restrict.so2_irreps
        )
        self.lift = SO2ToSO3(self.local_irreps, irreps)
        self.edge_frame = EdgeFrame(
            self.layout.irreps,
            self.layout.irreps.lmax,
            reference="least_aligned",
            matrix_format="packed",
            compute_dtype=torch.float64,
            inverse_rescale=False,
        )

    def matrices(self, vectors, roll=None):
        r"""构建正交坐标架，返回正逆表示矩阵。

        Args:
            vectors (torch.Tensor): 有限非零向量 (...,3)。
            roll (torch.Tensor | None): 可选局部绕轴角，形状为 vectors.shape[:-1]。

        Returns:
            tuple: 正向与逆向打包 Wigner-D，保留几何导数。
        """
        return self.edge_frame(vectors, self.matrix.calculator, roll)

    def to_local(self, features, matrix):
        r"""作用预先计算的旋转并重排为局部频率块。

        Args:
            features (torch.Tensor): 构造时声明的全局 SO(3) 特征。
            matrix (torch.Tensor): matrices 返回的正向打包表示矩阵。

        Returns:
            torch.Tensor: 保留所有频率的局部 SO(2) 系数。
        """
        return self.restrict(self.action(features, matrix))

    def to_global(self, features, inverse):
        r"""按同一完整表示回升并逆旋转。

        Args:
            features (torch.Tensor): local_irreps 声明的局部系数。
            inverse (torch.Tensor): matrices 返回的逆向打包表示矩阵。

        Returns:
            torch.Tensor: 与全局输入表示同形的系数。
        """
        return self.action(self.lift(features), inverse)
