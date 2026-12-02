r"""UMA 的球面布局校验与规范到来源循环实基的固定变换。
"""

from __future__ import annotations

import torch

from ....core.rotation import RepresentationMatrix
from ....irreps import Irreps, SphericalLayout


def _coefficient_layout(layout, lmax, mmax):
    r"""校验UMA每阶单基础副本的角阶域及统一保留频率。
    """
    expected = SphericalLayout(lmax, mmax, order="m_block")
    layout.require(lmax, mmax, order="m_block")
    if (layout.source_irreps, layout.components) != (
        expected.source_irreps, expected.components
    ):
        raise ValueError("UMA coefficient layout requires one copy per degree and uniform truncation")
    return layout


def global_basis_matrix(lmax: int) -> torch.Tensor:
    r"""构造规范实系数到UMA循环全局基的固定矩阵。

    $$
     x_{\rm UMA}=D(R_{\rm cyc})x_{\rm canonical}.
    $$

    Args:
        lmax (int): 每阶一个基础副本的最高角动量L。

    Returns:
        torch.Tensor: CPU/FP64的((L+1)^2,(L+1)^2)正交表示矩阵。

    Note:
        有限网格的实际合成/分析矩阵按此基处理，基变换在构造或转换时吸收。
    """
    rotation = torch.tensor(
        [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float64
    )
    return RepresentationMatrix(Irreps(lmax), mmax=lmax)(rotation)
