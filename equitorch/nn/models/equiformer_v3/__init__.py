r"""EquiformerV3 的局部注意力、球面乘积、残差和物理读出。

来源为 [EquiformerV3 源码](https://github.com/atomicarchitects/equiformer_v3/tree/a7300c58df683dc99cb48027d5bfd4c887486c48/experimental/models/equiformer_v3)。
线性、旋转、门/网格、标量网络、归约和张量重建由共享原语与组合执行。
"""

from .activation import (
    check_activation_name,
    get_activation,
    has_scalars,
)
from .envelope import PolynomialEnvelope
from .input_block import EdgeDegreeEmbedding
from .layer_norm import (
    get_normalization_layer,
)
from .model import (
    EquiformerV3EnergyModel,
    EquiformerV3GradientModel,
)
from .radial_function import GaussianSmearing, RadialFunction
from .so2_ops import SO2Linear, SO2MLinear
from .so3 import SO3_Linear
from .stress_block import (
    EquivariantGraphAttentionStressHead,
    FeedForwardNetworkStressHead,
)
from .transformer_block import (
    EquivariantGraphAttention,
    FeedForwardNetwork,
    TransBlockV3,
)

__all__ = [
    "check_activation_name",
    "get_activation",
    "has_scalars",
    "PolynomialEnvelope",
    "EdgeDegreeEmbedding",
    "get_normalization_layer",
    "EquiformerV3EnergyModel",
    "EquiformerV3GradientModel",
    "GaussianSmearing",
    "RadialFunction",
    "SO2Linear",
    "SO2MLinear",
    "SO3_Linear",
    "EquivariantGraphAttentionStressHead",
    "FeedForwardNetworkStressHead",
    "EquivariantGraphAttention",
    "FeedForwardNetwork",
    "TransBlockV3",
]
