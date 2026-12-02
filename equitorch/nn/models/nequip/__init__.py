r"""NequIP 的原子图能量网络与组合模块。

参考实现位于 [nn](https://github.com/mir-group/nequip/tree/0cb886607c20c22c17a4ab7703d8eba7a13b4ad2/nequip/nn)。
类型和径向嵌入建立节点及边属性，InteractionBlock 组合方向条件消息与
标量属性自连接，非线性层更新表示，原子读出和归约形成图能量。
GraphModel 声明入口字段，SequentialGraphNetwork 连接各层，
ForceStressOutput 根据能量图组织物理导数。
"""

from .atomwise import AtomwiseReduce, ScalarMLP
from .convnetlayer import ConvNetLayer
from .embedding import (
    ApplyFactor,
    BesselEdgeLengthEncoding,
    EdgeLengthNormalizer,
    NodeTypeEmbed,
    SphericalHarmonicEdgeAttrs,
)
from ...readouts.gradient import ForceStressOutput
from .interaction_block import InteractionBlock
from .model import build_nequip_model, build_simple_nequip_model
from .norm import AvgNumNeighborsNorm
from .pair_potential import ZBL, AddRadialCutoffToData

__all__ = [
    "NodeTypeEmbed",
    "EdgeLengthNormalizer",
    "BesselEdgeLengthEncoding",
    "SphericalHarmonicEdgeAttrs",
    "ApplyFactor",
    "InteractionBlock",
    "AvgNumNeighborsNorm",
    "ConvNetLayer",
    "ScalarMLP",
    "AtomwiseReduce",
    "ForceStressOutput",
    "build_nequip_model",
    "build_simple_nequip_model",
    "ZBL",
    "AddRadialCutoffToData",
]
