r"""UMA来源的CUDA L=2融合块作用及独立原生算子注册。

来源为本地Fairchem参考实现，MIT许可及来源记录随本包保存。
布局与支持域由对齐计划和NN包装检查，导数规则共同作用于特征和矩阵。
"""

from . import custom_ops  # noqa: F401 - register native operator namespace
from .node_to_edge_wigner_permute import (
    NodeToEdgeWignerPermuteFunction,
)
from .permute_wigner_inv_edge_to_node import (
    PermuteWignerInvEdgeToNodeFunction,
)

__all__ = [
    "NodeToEdgeWignerPermuteFunction",
    "PermuteWignerInvEdgeToNodeFunction",
]
