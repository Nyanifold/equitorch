r"""图字段、物种编号、标量条件与图行域计划。

本包提供公共键名、模型全局物种表、条件准备和连续行域声明。
空间几何由 equitorch.processing 计算，条件编码和参数路由由 equitorch.nn 组合。
AtomicDataDict 是遵循字段契约的 Python 字典，模块声明实际消费与写入的键。
"""

from .fixtures import load_all, load_mp, load_qm9
from . import keys
from .species import (
    SpeciesTable,
    validate_atomic_numbers,
    validate_type_indices,
    edge_type_pairs,
)
from .conditions import (
    ConditionSpec,
    prepare_conditions,
    LabelRoute,
    prepare_label_route,
)
from .routing import GraphPartition, prepare_graph_partition, prepare_node_partition

__all__ = [
    "GraphPartition",
    "prepare_graph_partition",
    "prepare_node_partition",
    "SpeciesTable",
    "validate_atomic_numbers",
    "validate_type_indices",
    "edge_type_pairs",
    "ConditionSpec",
    "LabelRoute",
    "prepare_label_route",
    "prepare_conditions",
    "keys",
    "load_mp",
    "load_qm9",
    "load_all",
]
