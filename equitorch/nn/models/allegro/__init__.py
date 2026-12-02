r"""Allegro 的径向/类型嵌入、边张量环境与能量读出。

来源为 [nn](https://github.com/mir-group/allegro/tree/8bd074c87645b3f0c3c0cd45c73db3fea4eb270f/allegro/nn) 及 [Allegro 模型工厂](https://github.com/mir-group/allegro/blob/8bd074c87645b3f0c3c0cd45c73db3fea4eb270f/allegro/model/allegro_models.py)。
张量轨迹采用(E,D,C)，共享TensorProduct执行uuu路径，中心聚合、标量网络、
类型仿射及能量导数由共享组合连接。
"""

from ._allegro import Allegro_Module
from .channels import MakeWeightedChannels
from .contracter import Contracter
from .edgeembed import ProductTypeEmbedding
from .edgewise import EdgewiseReduce
from .model import AllegroModel, FullAllegroModel
from .scalarembed import (
    TwoBodyBesselScalarEmbed,
    TwoBodySplineScalarEmbed,
)
from .spline import PerClassSpline
from .tensorembed import TwoBodySphericalHarmonicTensorEmbed

__all__ = [
    "AllegroModel",
    "Allegro_Module",
    "Contracter",
    "EdgewiseReduce",
    "FullAllegroModel",
    "MakeWeightedChannels",
    "ProductTypeEmbedding",
    "PerClassSpline",
    "TwoBodyBesselScalarEmbed",
    "TwoBodySplineScalarEmbed",
    "TwoBodySphericalHarmonicTensorEmbed",
]
