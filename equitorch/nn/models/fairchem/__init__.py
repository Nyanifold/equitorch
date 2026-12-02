r"""UMA 的条件球面主干、专家投影和独立物理读出。

来源为 [FAIR-Chem UMA 源码](https://github.com/FAIR-Chem/fairchem/tree/125140562d1a4e1ec90e159729515145c7ed0871/src/fairchem/core/models/uma)。
数学操作由共享表示、对齐、SO(2)线性、门/网格、归约及专家模块执行，
本包组合来源的节点/边结构、条件编码、状态策略和输出接口。
"""

from .radial import GaussianSmearing, PolynomialEnvelope, RadialMLP
from .so3 import SO3_Linear
from .activation import make_grid_activation
from .layer_norm import (
    EquivariantDegreeLayerScale,
    get_normalization_layer,
)
from .embedding import ChgSpinEmbedding, EdgeDegreeEmbedding
from .mole import MOLE, MOLE_SO2Linear, MOLEDGL, MOLEGlobals
from .mole_utils import convert_model_to_MOLE_model, replace_linear_with_MOLE
from .so2_layers import SO2_Convolution, SO2_Linear, SO2_m_Conv, SO2_m_Conv_Block
from .escn_md_block import (
    Edgewise,
    GridAtomwise,
    SpectralAtomwise,
    eSCNMD_Block,
)
from .escn_md import GradRegressConfig, eSCNMDBackbone
from .escn_moe import eSCNMDMoeBackbone
from .dataset_head import DatasetExpertHead, DatasetSharedHead
from .dataset_model import DatasetExpertModel
from .heads import MLP_EFS_Head, Linear_Energy_Head, Linear_Force_Head
from .model import FairchemEnergyModel, FairchemGradientModel
from .stress_head import MLP_Stress_Head

__all__ = [
    "DatasetSharedHead",
    "DatasetExpertModel",
    "Linear_Energy_Head",
    "Linear_Force_Head",
    "DatasetExpertHead",
    "eSCNMDMoeBackbone",
    "GaussianSmearing",
    "PolynomialEnvelope",
    "RadialMLP",
    "SO3_Linear",
    "make_grid_activation",
    "EquivariantDegreeLayerScale",
    "get_normalization_layer",
    "EdgeDegreeEmbedding",
    "ChgSpinEmbedding",
    "MOLE",
    "MOLE_SO2Linear",
    "MOLEDGL",
    "MOLEGlobals",
    "convert_model_to_MOLE_model",
    "replace_linear_with_MOLE",
    "SO2_Convolution",
    "SO2_Linear",
    "SO2_m_Conv",
    "SO2_m_Conv_Block",
    "Edgewise",
    "GridAtomwise",
    "SpectralAtomwise",
    "eSCNMD_Block",
    "GradRegressConfig",
    "eSCNMDBackbone",
    "FairchemEnergyModel",
    "FairchemGradientModel",
    "MLP_EFS_Head",
    "MLP_Stress_Head",
]
