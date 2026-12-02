r"""GGNN 的 EquFlash 与 EquFlashV2 原子图网络。

来源为 [EquFlash 源码](https://github.com/SamsungDS/GGNN/tree/f57619d9f5d91bb703af573436ac71d66166d356/GGNN/model/EquFlash) 和 [EquFlashV2 源码](https://github.com/SamsungDS/GGNN/tree/f57619d9f5d91bb703af573436ac71d66166d356/GGNN/model/EquFlashV2)。
节点及边嵌入建立图字段，共享带权消息、线性、门、归一化和多体组合更新节点。
原子读出及图归约产生能量，边位移导数产生笛卡尔力和应力。
公共模型使用显式物种表与准备好的图，内部节点存储为规范扁平布局。
"""

from .activation import (
    ACTIVATION,
    ACTIVATION_DICT,
    ACTIVATION_FOR_EVEN,
    ACTIVATION_FOR_ODD,
)
from .atomic_reduce import AtomicReduce
from .convolution import IntegratedConv
from .edge_embedding import (
    BesselBasis,
    EdgeEmbedding,
    PolynomialCutoff,
    SphericalEncoding,
    XPLORCutoff,
)
from .equivariant_gate import EquivariantGate
from .feed_foward import FeedForward
from .linear import Linear
from .force_output import ForceStressOutputFromEdge
from .interaction_blocks import InteractionBlock
from .model import EquFlash, generate_irreps
from .node_embedding import OneHotNodeEmbedding
from .scale import SpeciesWiseRescale

__all__ = [
    "ACTIVATION",
    "ACTIVATION_FOR_EVEN",
    "ACTIVATION_FOR_ODD",
    "ACTIVATION_DICT",
    "BesselBasis",
    "PolynomialCutoff",
    "XPLORCutoff",
    "SphericalEncoding",
    "EdgeEmbedding",
    "OneHotNodeEmbedding",
    "IntegratedConv",
    "Linear",
    "EquivariantGate",
    "InteractionBlock",
    "FeedForward",
    "AtomicReduce",
    "ForceStressOutputFromEdge",
    "SpeciesWiseRescale",
    "EquFlash",
    "generate_irreps",
    "EquFlashV2",
]

from .model_v2 import EquFlashV2
