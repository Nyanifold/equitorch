"""等变基础原语。"""

from .spherical_harmonics import SphericalHarmonics
from ._execution import clear_execution_caches, configure_execution
from .rotation import (
    RepresentationMatrix, RepresentationAction, RotationBlockPlan,
    representation_from_eulers, representation_from_matrix,
    representation_from_quaternion, representation_from_vector,
)
from .linears import PerIrrepLinear, PerIrrepsBilinear
from .o2.linear import LinearO2, SO2Linear
from .o2.tensor_product import (
    TensorProductO2,
    FullTensorProductO2,
    SO2TensorProduct,
    SO2FullTensorProduct,
)
from .tensor_product import TensorProduct, FullTensorProduct
from .aligned_convolution import AlignedSO3Convolution
from .tensor_dot import TensorDot, TensorNorm
from .symmetric_contraction import SymmetricContraction
from .spherical_grid import ToSphericalGrid, FromSphericalGrid
from .grid import GridProjection
from .so3_grid import SO3GridProjection
from .o2.fourier import (
    FourierBasis,
    ZRotation,
    RepresentationMatrixO2,
    RepresentationActionO2,
    representation_from_matrix_o2,
)
from .o2_o3 import (
    O3ToO2,
    O2ToO3,
    O3ToO2Aligned,
    O2AlignedToO3,
    SO3ToSO2,
    SO2ToSO3,
    SO3ToSO2Aligned,
    SO2AlignedToSO3,
    ToEuc,
    FromEuc,
)
from .normalized_activation import (
    NormalizedActivation,
    NormalizedSiLU, NormalizedSoftplus,
    NormalizedShiftedSoftplus, NormalizedGeLU, NormalizedMish, NormalizedSigmoid,
    NormalizedTanh,
)
from .activations import Gate, ScalarActivation, SwiGLU, PairProduct
from .o2.gate import GateO2, SO2RealGate
from .o2.norm import NormO2, SO2RealNorm
from .normalization import EquivariantNorm
from .radials import (
    RadialBasis,
    ExponentialBernsteinRadialBasis,
    PolynomialCutoff, C3Cutoff, CosineCutoff, XPLORCutoff, InnerClamp, BridgingSwitch,
)
from .scatter import ScatterSum, ScatterSoftmax
from .others import SplitIrreps, Separable
from .irreps_product import IrrepsProduct, IrrepsFactorize

__all__ = [
    "clear_execution_caches",
    "configure_execution",
    "FourierBasis", "ZRotation",
    "RepresentationMatrixO2", "RepresentationActionO2", "representation_from_matrix_o2",
    "SphericalHarmonics",
    "RepresentationMatrix", "RepresentationAction", "RotationBlockPlan",
    "representation_from_eulers", "representation_from_matrix",
    "representation_from_quaternion", "representation_from_vector",
    "PerIrrepLinear", "PerIrrepsBilinear", "LinearO2", "SO2Linear",
    "TensorProduct", "FullTensorProduct", "SymmetricContraction",
    "AlignedSO3Convolution",
    "TensorProductO2", "FullTensorProductO2", "SO2TensorProduct", "SO2FullTensorProduct",
    "TensorDot", "TensorNorm",
    "GridProjection", "SO3GridProjection", "ToSphericalGrid", "FromSphericalGrid",
    "Gate", "ScalarActivation", "SwiGLU", "PairProduct",
    "NormalizedActivation",
    "NormalizedSiLU", "NormalizedSoftplus",
    "NormalizedShiftedSoftplus", "NormalizedGeLU", "NormalizedMish",
    "NormalizedSigmoid", "NormalizedTanh",
    "O3ToO2", "O2ToO3", "O3ToO2Aligned", "O2AlignedToO3",
    "SO3ToSO2", "SO2ToSO3", "SO3ToSO2Aligned", "SO2AlignedToSO3",
    "ToEuc", "FromEuc",
    "GateO2", "NormO2", "SO2RealGate", "SO2RealNorm",
    "EquivariantNorm",
    "RadialBasis",
    "ExponentialBernsteinRadialBasis",
    "PolynomialCutoff", "C3Cutoff", "CosineCutoff", "XPLORCutoff", "InnerClamp", "BridgingSwitch",
    "ScatterSum", "ScatterSoftmax",
    "SplitIrreps", "Separable",
    "IrrepsProduct", "IrrepsFactorize",
]
