r"""表示、张量原语、图数据与任务网络的统一等变计算包。

表示与存储约定见公开文档 irreps/，数据与几何见 data/ 和 processing，
组合与下游任务的选择路径见 guide/。core 提供张量算子，nn 连接命名图域、
条件和读出，convert 显式映射来源参数及输入输出坐标。
"""

__version__ = "0.2.0"

from .irreps import (
    Irrep, Irreps, IrrepBlock, IrrepsLayout, IrrepsOrderPlan, SphericalLayout,
    SphericalGridLayout, SO3FrameLayout,
    IrrepO2, IrrepsO2, SO2Irrep, SO2RealIrreps,
    ChanneledIrreps, channeled_coerce,
    TransposeIrrepsLayout, IrrepsReshape,
)
from .core import (
    SphericalHarmonics,
    RepresentationMatrix, RepresentationAction, RotationBlockPlan,
    RepresentationMatrixO2, RepresentationActionO2, representation_from_matrix_o2,
    PerIrrepLinear, PerIrrepsBilinear, LinearO2, SO2Linear,
    TensorProduct, FullTensorProduct, AlignedSO3Convolution,
    TensorProductO2, FullTensorProductO2, SO2TensorProduct, SO2FullTensorProduct,
    TensorDot, TensorNorm,
    SymmetricContraction,
    ToSphericalGrid, FromSphericalGrid,
    GridProjection, SO3GridProjection,
    FourierBasis, ZRotation,
    O3ToO2, O2ToO3, O3ToO2Aligned, O2AlignedToO3,
    SO3ToSO2, SO2ToSO3, SO3ToSO2Aligned, SO2AlignedToSO3, ToEuc, FromEuc,
    NormalizedActivation,
    NormalizedSiLU, NormalizedSoftplus,
    NormalizedShiftedSoftplus, NormalizedGeLU, NormalizedMish, NormalizedSigmoid,
    NormalizedTanh,
    Gate, ScalarActivation, SwiGLU, PairProduct,
    GateO2, NormO2, SO2RealGate, SO2RealNorm,
    EquivariantNorm,
    RadialBasis,
    ExponentialBernsteinRadialBasis,
    PolynomialCutoff, C3Cutoff, CosineCutoff, XPLORCutoff, InnerClamp, BridgingSwitch,
    ScatterSum, ScatterSoftmax,
    SplitIrreps, Separable,
)
from .nn.readouts.gradient import GradientOutput

__all__ = [
    # 不可约表示
    "Irrep", "Irreps", "IrrepBlock", "IrrepsLayout", "IrrepsOrderPlan", "SphericalLayout",
    "SphericalGridLayout", "SO3FrameLayout",
    "IrrepO2", "IrrepsO2", "SO2Irrep", "SO2RealIrreps",
    "ChanneledIrreps", "channeled_coerce",
    "TransposeIrrepsLayout", "IrrepsReshape",
    # 通用原语
    "SphericalHarmonics",
    "RepresentationMatrix", "RepresentationAction", "RotationBlockPlan",
    "RepresentationMatrixO2", "RepresentationActionO2", "representation_from_matrix_o2",
    "PerIrrepLinear", "PerIrrepsBilinear", "LinearO2", "SO2Linear",
    "TensorProduct", "FullTensorProduct", "SymmetricContraction",
    "AlignedSO3Convolution",
    "TensorProductO2", "FullTensorProductO2", "SO2TensorProduct", "SO2FullTensorProduct",
    "TensorDot", "TensorNorm",
    "GridProjection", "SO3GridProjection", "ToSphericalGrid", "FromSphericalGrid",
    "FourierBasis", "ZRotation",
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
    "GradientOutput",
    "SplitIrreps", "Separable",
]
