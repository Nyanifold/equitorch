"""标量条件的显式模式与规范化数据准备。"""

from dataclasses import dataclass
from collections.abc import Mapping
import torch


@dataclass(frozen=True)
class LabelRoute:
    r"""声明活跃命名表及逐图行选择。

    $$
    \lambda_b=\operatorname{table\_names}[\operatorname{indices}_b].
    $$

    Args:
        table_names (tuple[str, ...]): 唯一、非空字符串构成的不可变表名元组。
        indices (torch.Tensor): 逐图表行选择 (B,)，接受 int32 或 int64。

    Note:
        构造器验证结构。消费模块验证索引范围、实际表名和活跃性。
        prepare_label_route 返回 int64 索引并按声明顺序排列本批次活跃表。
    """

    table_names: tuple[str, ...]
    indices: torch.Tensor

    def __post_init__(self):
        if (
            not isinstance(self.table_names, tuple)
            or any(
                not isinstance(name, str) or not name or "." in name
                for name in self.table_names
            )
            or len(set(self.table_names)) != len(self.table_names)
            or not isinstance(self.indices, torch.Tensor)
            or self.indices.ndim != 1
            or self.indices.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError(
                "LabelRoute requires immutable unique table names and integer indices (B,)"
            )


torch.export.register_dataclass(LabelRoute, serialized_type_name="equitorch.data.LabelRoute")


def _label_mapping(mapping):
    if (
        not isinstance(mapping, Mapping)
        or not mapping
        or any(not isinstance(name, str) or not name or "." in name for name in mapping)
        or any(
            not isinstance(name, str) or name not in mapping
            for name in mapping.values()
        )
    ):
        raise ValueError(
            "Label mapping must resolve named input labels to declared tables"
        )
    return dict(mapping)


def prepare_label_route(labels, mapping, *, device):
    r"""在数据准备阶段解析别名并保留各参数表。

    数学定义为

    $$
    \begin{gathered}
    \operatorname{table\_names}[\operatorname{indices}_b]=\operatorname{mapping}(\operatorname{labels}_b)
    \end{gathered}
    $$

    Args:
        labels (typing.Iterable[str]): 有限逐图输入标签序列，仅遍历一次。
        mapping (typing.Mapping[str, str]): 模型全局输入名到实际表名的映射，值须存在于键集合。
        device (torch.device | str | int | None): 规范图行索引张量的设备。

    Returns:
        LabelRoute: 为精确求值及自动微分路由选定的表键。
    """
    mapping = _label_mapping(mapping)
    labels = tuple(labels)
    if any(label not in mapping for label in labels):
        raise ValueError("Unknown dataset label")
    selected = tuple(mapping[label] for label in labels)
    active = tuple(name for name in mapping if name in set(selected))
    lookup = {name: index for index, name in enumerate(active)}
    return LabelRoute(
        active,
        torch.tensor(
            [lookup[name] for name in selected], dtype=torch.long, device=device
        ),
    )


@dataclass(frozen=True)
class ConditionSpec:
    r"""声明一个节点或图级不变条件及其编码宽度。

    数学定义为

    $$
    \begin{gathered}
    q^\prime=\operatorname{trunc}(q+o)\quad\text{或}\quad q^\prime=\operatorname{trunc}(q)+o,\qquad0\le q^\prime<K
    \end{gathered}
    $$

    该式用于类别条件，运算顺序由 category_cast 指定。连续条件保持声明的浮点特征宽度。

    Args:
        name: 模型条件键。
        kind: categorical 类别条件或 continuous 连续条件。
        scope: node 或 graph，与当前批次大小独立。
        embedding_dim: 编码后的标量宽度。
        input_dim: 连续输入宽度，类别输入使用标量编号。
        num_classes: 类别表行数。
        offset: 原始类别索引偏移，仅在数据准备时应用。
        use_bias: 两个连续投影矩阵的偏置策略。
        source_key: 原始数据键，None 使用 name，模型前向使用准备后的条件键。
        category_cast: offset_first 先偏移再向整数截断，truncate_first 先截断
            原始类别再偏移，数据准备按显式来源运算策略执行。
    """

    name: str
    kind: str
    scope: str
    embedding_dim: int
    input_dim: int = 1
    num_classes: int | None = None
    offset: int = 0
    use_bias: bool = True
    source_key: str | None = None
    category_cast: str = "offset_first"

    def __post_init__(self):
        if (
            not isinstance(self.name, str)
            or not self.name
            or "." in self.name
            or self.kind not in ("categorical", "continuous")
            or self.scope not in ("node", "graph")
        ):
            raise ValueError(
                "Declare a named categorical/continuous node/graph condition"
            )
        for value in (self.embedding_dim, self.input_dim):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("Condition dimensions must be positive integers")
        if self.kind == "categorical" and (
            self.input_dim != 1
            or isinstance(self.num_classes, bool)
            or not isinstance(self.num_classes, int)
            or self.num_classes < 1
        ):
            raise ValueError(
                "Categorical conditions require scalar ids and positive num_classes"
            )
        if not isinstance(self.offset, int) or isinstance(self.offset, bool):
            raise ValueError("Category offset must be integer")
        if self.category_cast not in ("offset_first", "truncate_first"):
            raise ValueError("Category cast order must be offset_first or truncate_first")
        if not isinstance(self.use_bias, bool):
            raise ValueError("Condition bias policy must be boolean")
        if self.source_key is not None and (
            not isinstance(self.source_key, str) or not self.source_key
        ):
            raise ValueError("Condition source key must be a nonempty string")
        if self.kind == "continuous" and (
            self.num_classes is not None
            or self.offset != 0
            or self.category_cast != "offset_first"
        ):
            raise ValueError(
                "Continuous conditions do not declare category rows/offsets"
            )


def _condition_specs(specs, *, allow_empty):
    specs = tuple(specs)
    if (
        (not specs and not allow_empty)
        or any(not isinstance(spec, ConditionSpec) for spec in specs)
        or len({spec.name for spec in specs}) != len(specs)
    ):
        raise ValueError(
            "Condition specs must be ConditionSpec declarations with unique names"
        )
    return specs


def _row_count(value, name):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, torch.SymInt))
        or value < 0
    ):
        raise ValueError(f"{name} must be an explicit nonnegative integer")
    return value


def prepare_conditions(values: Mapping, specs, *, num_nodes, num_graphs, device, dtype):
    r"""按显式节点或图级作用域准备来源标量字段。

    数学定义为

    $$
    \begin{gathered}
    q^\prime=\begin{cases}\operatorname{trunc}(q+o),&\mathrm{offset\_first},\\\operatorname{trunc}(q)+o,&\mathrm{truncate\_first}.\end{cases}
    \end{gathered}
    $$

    字典接口

    - 必需读取 `values[spec.source_key or spec.name]`，由 specs 枚举全部来源字段。
    - 条件读取 各条件依 scope 使用 num_nodes 或 num_graphs 行。
    - 写入与输出 新条件字典的键为每个 `spec.name`。
    - 返回与副作用 返回新的规范条件字典。
    - 字段命名 此函数负责来源键到模型条件名的转换，模型前向消费规范条件名。

    Args:
        values: 按各规范的 source_key 或 name 索引的原始字段。
        specs (typing.Sequence[ConditionSpec]): 有序条件规范序列。
        num_nodes (int): 声明的节点数 N。
        num_graphs (int): 声明的图数 B。
        device (torch.device | str | int | None): 目标数据设备。
        dtype (torch.dtype): 连续特征精度。

    Returns:
        dict[str, torch.Tensor]: 按模型条件键索引的条件。类别值为从零开始的
            (N,) 或 (B,) 编号，连续值为 (N,input_dim) 或 (B,input_dim)。
    """
    specs = _condition_specs(specs, allow_empty=True)
    num_nodes, num_graphs = (
        _row_count(num_nodes, "num_nodes"),
        _row_count(num_graphs, "num_graphs"),
    )
    if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        raise ValueError("Continuous condition dtype must be floating")
    result = {}
    for spec in specs:
        rows = num_nodes if spec.scope == "node" else num_graphs
        value = torch.as_tensor(values[spec.source_key or spec.name], device=device)
        if spec.kind == "categorical":
            if value.shape not in ((rows,), (rows, 1)):
                raise ValueError(f"Condition {spec.name} requires {rows} category ids")
            value = value.reshape(rows)
            value = (
                value.long() + spec.offset
                if spec.category_cast == "truncate_first"
                else (value + spec.offset).long()
            )
            if not torch.all((value >= 0) & (value < spec.num_classes)):
                raise ValueError(
                    f"Condition {spec.name} category id outside declared table"
                )
        else:
            if spec.input_dim == 1 and value.shape == (rows,):
                value = value.unsqueeze(-1)
            if value.shape != (rows, spec.input_dim):
                raise ValueError(
                    f"Condition {spec.name} requires ({rows},{spec.input_dim})"
                )
            value = value.to(dtype)
        result[spec.name] = value
    return result
