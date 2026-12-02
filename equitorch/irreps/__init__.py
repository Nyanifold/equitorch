"""equitorch 的不可约表示数据类型：SO(3)/O(3) 与 SO(2) 表示体系。

规范依据: dev-docs/06-irreps-convention.md (唯一权威规范).
"""

from .o3 import Irrep, Irreps
from .o2 import IrrepO2, IrrepsO2, SO2Irrep, SO2RealIrreps
from .channeled import ChanneledIrreps, channeled_coerce
from .blocks import IrrepBlock, IrrepsLayout
from .spherical import SphericalLayout, SphericalCopy
from .grid import SphericalGridLayout, SO3FrameLayout
from .order import IrrepsOrderPlan
from .layout import TransposeIrrepsLayout, IrrepsReshape
from .tensor_product import TensorProductPlan, ProductCopyPath, cg_couplings
from .o2_tensor_product import (
    TensorProductPlanO2,
    ProductCopyPathO2,
    o2_couplings,
    SO2TensorProductPlan,
    SO2ProductCopyPath,
    so2_couplings,
)
from .contraction import ContractionPlan, ContractionSegment, symmetrize_coupling_basis
from .routing import CopyRoute, IrrepsRoutingPlan

__all__ = [
    "Irrep",
    "Irreps",
    "IrrepBlock",
    "IrrepsLayout",
    "IrrepsOrderPlan",
    "SphericalLayout",
    "SphericalCopy",
    "SphericalGridLayout",
    "SO3FrameLayout",
    "ContractionPlan",
    "ContractionSegment",
    "symmetrize_coupling_basis",
    "CopyRoute",
    "IrrepsRoutingPlan",
    "TensorProductPlan",
    "ProductCopyPath",
    "cg_couplings",
    "TensorProductPlanO2",
    "ProductCopyPathO2",
    "o2_couplings",
    "SO2TensorProductPlan",
    "SO2ProductCopyPath",
    "so2_couplings",
    "IrrepO2",
    "IrrepsO2",
    "SO2Irrep",
    "SO2RealIrreps",
    "ChanneledIrreps",
    "channeled_coerce",
    "TransposeIrrepsLayout",
    "IrrepsReshape",
]
