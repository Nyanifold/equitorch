"""框架转换函数，以及显式的状态与验证契约。"""

from .base.report import (
    ConversionError,
    ConversionReport,
    StateEntry,
    StateTransform,
    ConstantTransform,
    CacheStateTransform,
)
from .base.verification import (
    VerificationError,
    VerificationReport,
    TensorComparison,
    verify_module_conversion,
    finite_difference_hessian,
    finite_difference_jvp,
)
from .modules.linear import LinearConversionPlan, ScalarBilinearConversionPlan
from .base.layout import FixedBasisRotation
from .modules.contraction import (
    CouplingBasisTransform,
    MaceContractionConversionPlan,
    JointContractionConversionPlan,
    ProjectedContractionConversionPlan,
    convert_symmetric_polynomial,
)
from .modules.tensor_product import ChannelwiseTPConversionPlan, PolynomialTPConversionPlan
from .modules.attention import convert_depth_attention
from .modules.grid import convert_grid_projection, convert_polynomial_grid
from .modules.regularization import convert_regularization
from .modules.scalar_network import convert_scalar_network
from .modules.experts import convert_expert_weights
from .modules.scaling import convert_scaling

__all__ = [
    "CacheStateTransform",
    "ConversionError",
    "ConversionReport",
    "StateEntry",
    "StateTransform",
    "ConstantTransform",
    "VerificationError",
    "VerificationReport",
    "TensorComparison",
    "verify_module_conversion",
    "finite_difference_hessian",
    "finite_difference_jvp",
    "ChannelwiseTPConversionPlan",
    "LinearConversionPlan",
    "ScalarBilinearConversionPlan",
    "FixedBasisRotation",
    "CouplingBasisTransform",
    "MaceContractionConversionPlan",
    "JointContractionConversionPlan",
    "ProjectedContractionConversionPlan",
    "convert_symmetric_polynomial",
    "PolynomialTPConversionPlan",
    "convert_depth_attention",
    "convert_grid_projection",
    "convert_polynomial_grid",
    "convert_regularization",
    "convert_scalar_network",
    "convert_expert_weights",
    "convert_scaling",
]
