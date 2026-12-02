"""Shared local hamiltonian models helpers.

Kept separate from test modules so callers share state without importing tests.
"""

import torch
from equitorch import RepresentationMatrix
from equitorch.irreps.layout import TransposeIrrepsLayout


def orbital_matrix(irreps, rotation):
    matrix = RepresentationMatrix(irreps).to(rotation)(rotation)
    from equitorch import RepresentationAction

    # 输入单位基向量的变换，恢复 canonical -> shell order 的表示矩阵。
    eye = torch.eye(irreps.dim, dtype=rotation.dtype, device=rotation.device)
    action = RepresentationAction(irreps).to(rotation)
    canonical = action(eye, matrix).T
    index = TransposeIrrepsLayout(irreps).to(rotation.device).to_source_index
    return canonical.index_select(0, index).index_select(1, index)
