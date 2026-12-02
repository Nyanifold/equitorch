r"""等变网络组合与任务模型。

共享组合连接张量原语、显式图域、条件和任务读出。图模块通过字典字段传递
命名量，张量组合声明形状、irreps 与多个输入的匹配规则。框架子包提供
有明确来源的模型结构，转换器负责参数、固定状态和输入输出约定的映射。
"""

from . import mlp, normalization
from .readouts import gradient
from .normalization import IrrepsScaleShift
from .readouts.scaling import ScalarScaleShift, AtomwiseAffine, scale_shift

from .geometry import (
    EdgeFrame,
    random_edge_frame,
    smooth_edge_quaternion,
)

from .spherical_harmonics import SphericalHarmonicEmbedding
from .readouts.tensor_readout import (
    PairMatrixReadout,
    Rank2TensorReadout,
    SymmetricTensorReadout,
)
from .readouts.hamiltonian import OrbitalExpansion
from .graph_model import GraphModel, SequentialGraphNetwork
from .linears import DegreeChannelLinear, SphericalChannelLinear
from .models.qhnet import QHNet
from .models.qhnet_v2 import QHNetV2
from .models.qhflow2 import QHFlow2
from .models.deeph2 import DeepH2
from .models.deeptb_e3 import (
    DeePTBE3,
    DeePTBLemBackbone,
    DeePTBSlemBackbone,
    OrbitalPairSpec,
)
from .local_frames import LocalFrameMap
from .readouts.operator_readout import OperatorBlockReadout
from .conditioning import ScalarConditionEmbedding, AliasedScalarEmbedding, atomic_edge_features

from .gating import IrrepsNormGate, SO2GatedMLP, SphericalGate
from .ffn import FocusSphericalGate, EquivariantFeedForward
from .so2 import FocusSO2Linear, RadialDegreeMixing
from .spherical_message import SphericalMessagePassing
from .interaction import SphericalInteraction

from .scalar_snapshot import ScalarMLPSnapshot
from .scalar_network import ScaledScalarLinear, DeepLinearProduct, VarianceScalarMLP, batched_scalar_mlps
from .scalar_network import ScalarAffine, ScalarFeedForward, ScalarGatedProduct, ScalarLayerNorm
from .radial import RadialFeatures, GaussianSmearing
from .initial_embedding import GeometricSeed, EnvironmentSeed, ChargeSpinCondition, lift_zonal
from .models.dpa4 import SeZMDescriptor, SeZMModel
from .readouts.denoising import ForceEmbedding, SphericalVectorHead, DenoisingFitting
from .readouts.physical_readout import (
    ConservativeEdgeReadout,
    DenoisingReadout,
    ScreenedPairEnergy,
    scalar_gradients,
)
from .readouts.fitting import (
    ScalarGatedLayer,
    ScalarFiLM,
    ScalarFittingNetwork,
    ScalarPropertyFitting,
)
from .low_rank import (
    LowRankWeight,
    parametrize_low_rank,
    low_rank_adapter,
    merge_low_rank,
)
from .experts import (
    ExpertLinear,
    ExpertSO2Linear,
    ExpertCoefficientNorm,
    SegmentPartition,
    mix_expert_weights,
    merge_expert_layers,
)

from .regularization import GraphDropPath, EquivariantDropout, spherical_dropout

from .scalars import (
    SmoothLeakyReLU,
    LinearSwiGLU,
    LinearPairProduct,
    GroupedScalarLinear,
)
from .grid_network import PolynomialGridNetwork


from .feature_normalization import SphericalNorm, ScalarNorm, NormalizationPolicy

from .message_passing import TensorProductMessage

from .contraction import ContractionWeights
from .grid import (
    SphericalGridActivation,
    GatedSphericalGridActivation,
    FocusFrameProjection,
)


from .routing import IrrepsRoute
from .feature_normalization import IrrepsRMSNorm
from .gating import IrrepsGatedActivation
from .polynomial import BilinearGatedProduct, SO2Polynomial, SymmetricPolynomial


from .attention import (
    EnvelopeAttentionWeights,
    SourceFreezeGate,
    DepthAttentionResidual,
    FocusEdgeAttention,
    FocusCompetition,
)


from .attention import AttentionValueAggregation, MultiHeadAttentionAggregation
from .models.esen import ESENBackbone, ESENModel
from .models.escn import ESCN, ESCNBackbone, ESCNEnergyHead, ESCNForceHead, ESCNHydra

__all__ = [
    "ESCN",
    "ESCNBackbone",
    "ESCNEnergyHead",
    "ESCNForceHead",
    "ESCNHydra",
    "ESENBackbone",
    "ESENModel",
    "QHNet",
    "QHNetV2", "QHFlow2", "DeepH2",
    "DeePTBE3", "DeePTBSlemBackbone", "DeePTBLemBackbone", "OrbitalPairSpec",
    "LocalFrameMap", "SO2GatedMLP", "SO2Polynomial", "OperatorBlockReadout",
    "IrrepsNormGate",
    "OrbitalExpansion",
    "ScalarMLPSnapshot",
    "batched_scalar_mlps",
    "SphericalHarmonicEmbedding",
    "SymmetricTensorReadout",
    "Rank2TensorReadout",
    "PairMatrixReadout",
    "ScalarConditionEmbedding",
    "atomic_edge_features",
    "AliasedScalarEmbedding",
    "EdgeFrame",
    "random_edge_frame",
    "smooth_edge_quaternion",
    "ScalarScaleShift",
    "IrrepsScaleShift",
    "AtomwiseAffine",
    "scale_shift",
    "ExpertLinear",
    "ExpertSO2Linear",
    "ExpertCoefficientNorm",
    "SegmentPartition",
    "mix_expert_weights",
    "merge_expert_layers",
    "DenoisingReadout",
    "ForceEmbedding",
    "SphericalVectorHead",
    "DenoisingFitting",
    "LowRankWeight",
    "parametrize_low_rank",
    "low_rank_adapter",
    "merge_low_rank",
    "SeZMModel",
    "ConservativeEdgeReadout",
    "ScreenedPairEnergy",
    "scalar_gradients",
    "ScalarGatedLayer",
    "ScalarFiLM",
    "ScalarFittingNetwork",
    "ScalarPropertyFitting",
    "SeZMDescriptor",
    "gradient",
    "mlp",
    "normalization",
    "TensorProductMessage",
    "ContractionWeights",
    "SphericalNorm",
    "ScalarNorm",
    "NormalizationPolicy",
    "SphericalGate",
    "SmoothLeakyReLU",
    "LinearSwiGLU",
    "LinearPairProduct",
    "FocusSphericalGate",
    "EquivariantFeedForward",
    "FocusSO2Linear",
    "RadialDegreeMixing",
    "SphericalMessagePassing",
    "SphericalInteraction",
    "ScaledScalarLinear",
    "DeepLinearProduct",
    "VarianceScalarMLP",
    "ScalarAffine",
    "ScalarFeedForward",
    "ScalarLayerNorm",
    "ScalarGatedProduct",
    "RadialFeatures",
    "GaussianSmearing",
    "GeometricSeed",
    "lift_zonal",
    "EnvironmentSeed",
    "ChargeSpinCondition",
    "GraphDropPath",
    "EquivariantDropout",
    "spherical_dropout",
    "GroupedScalarLinear",
    "PolynomialGridNetwork",
    "SphericalGridActivation",
    "GatedSphericalGridActivation",
    "FocusFrameProjection",
    "DegreeChannelLinear",
    "SphericalChannelLinear",
    "GraphModel",
    "SequentialGraphNetwork",
    "IrrepsRoute",
    "IrrepsRMSNorm",
    "IrrepsGatedActivation",
    "BilinearGatedProduct",
    "SymmetricPolynomial",
    "EnvelopeAttentionWeights",
    "SourceFreezeGate",
    "DepthAttentionResidual",
    "FocusEdgeAttention",
    "FocusCompetition",
    "AttentionValueAggregation",
    "MultiHeadAttentionAggregation",
]
