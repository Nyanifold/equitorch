"""带显式图/节点路由的共享标量特征编码。"""

import torch
from torch import nn
from ..data.conditions import LabelRoute, _condition_specs, _label_mapping, _row_count
from ..data.species import edge_type_pairs, validate_atomic_numbers
from ..core._indexing import gather_axis


def atomic_edge_features(
    edge_features, atomic_numbers, edge_index, source_embedding, target_embedding
):
    r"""将有序端点嵌入追加至不变径向边特征。

    数学定义为

    $$
    \begin{gathered}
    a_e=R_e\oplus E_s[Z_{s(e)}]\oplus E_t[Z_{t(e)}]
    \end{gathered}
    $$

    Args:
        edge_features (torch.Tensor): 浮点不变径向特征 (E,F)。
        atomic_numbers (torch.Tensor): 规范正整数原子序数 (N,)。
        edge_index (torch.Tensor): 整数来源与目标节点索引 (2,E)。
        source_embedding (torch.nn.Embedding): 调用方持有的来源原子序数表。
        target_embedding (torch.nn.Embedding): 调用方持有的目标原子序数表。

    Returns:
        torch.Tensor: 按径向、来源、目标顺序拼接的不变特征
            (E,F+C_source+C_target)。参数表所有权保持一致，精度提升遵循 torch.cat，
            支持空边集合。

    Raises:
        ValueError: 行形状、设备或张量类型违反声明。
        RuntimeError: 原子序数或端点超出对应表的索引域。
    """
    if edge_features.ndim != 2 or not edge_features.is_floating_point():
        raise ValueError("Edge scalar features require floating (E,F) storage")
    numbers = validate_atomic_numbers(
        atomic_numbers,
        num_embeddings=min(
            source_embedding.num_embeddings, target_embedding.num_embeddings
        ),
    )
    endpoints = edge_type_pairs(numbers, edge_index, source_embedding.num_embeddings)
    if edge_features.shape[0] != endpoints.shape[1]:
        raise ValueError("Edge scalar features and endpoints require the same E rows")
    if edge_features.device != numbers.device:
        raise ValueError("Edge scalar features and atomic numbers must share a device")
    return torch.cat(
        (
            edge_features,
            source_embedding(endpoints[0]),
            target_embedding(endpoints[1]),
        ),
        dim=1,
    )


class ScalarConditionEmbedding(nn.Module):
    r"""编码不变特征，按声明顺序拼接并投影标量。

    数学定义为

    $$
    \begin{gathered}
    c_i=\operatorname{SiLU}\!\left(W\operatorname{concat}_k E_k(q_{k,i})\right)
    \end{gathered}
    $$

    类别条件使用参数表，连续条件使用两层线性与中间 SiLU 编码。图级条件按 batch 广播到节点。

    字典接口

    - 必需读取 `features[spec.name]`，每个键由构造时的 `specs` 明确列出。
    - 条件读取 图条件通过张量参数 `batch` 广播，图行数由 `num_graphs` 指定。
    - 写入与输出 返回张量 `(N,out_dim)`。
    - 返回与副作用 读取条件字典，输出为张量。
    - 字段命名 条件名称是固定的 `ConditionSpec.name`，原始来源键在 `prepare_conditions` 中处理。

    Args:
        specs (typing.Sequence[equitorch.data.ConditionSpec]): 有序条件规范，类别编号在
            数据准备阶段归一化，模型直接消费规范编号。
        out_dim (int): 输出标量宽度。

    Shape: 形状
        batch 为 (N,)，类别条件为 (N,) 或 (B,)，连续条件为 (N,F) 或 (B,F)，
        输出为 (N,out_dim)。num_graphs 显式给出包含空图的 B，图特征按 batch
        收集，C=1 时保留通道轴。
    """

    def __init__(self, specs, out_dim):
        super().__init__()
        self.specs = _condition_specs(specs, allow_empty=False)
        if isinstance(out_dim, bool) or not isinstance(out_dim, int) or out_dim < 1:
            raise ValueError("Condition output width must be positive integer")
        self.out_dim = out_dim
        self.embedders = nn.ModuleDict()
        for spec in self.specs:
            if spec.kind == "categorical":
                module = nn.Embedding(spec.num_classes, spec.embedding_dim)
            else:
                module = nn.Sequential(
                    nn.Linear(spec.input_dim, spec.embedding_dim, bias=spec.use_bias),
                    nn.SiLU(),
                    nn.Linear(
                        spec.embedding_dim, spec.embedding_dim, bias=spec.use_bias
                    ),
                )
            self.embedders[spec.name] = module
        self.project = nn.Sequential(
            nn.Linear(sum(s.embedding_dim for s in self.specs), out_dim, bias=False),
            nn.SiLU(),
        )

    def forward(self, batch, features, *, num_graphs):
        r"""在声明的行域上编码规范标量条件。

        Args:
            batch (torch.Tensor): 整数节点到图索引 (N,)。
            features (typing.Mapping[str, torch.Tensor]): 以模型键索引的规范条件张量。
            num_graphs (int): 显式图数 B，包含空图，各图条件须恰有 B 行。

        Returns:
            torch.Tensor: 节点标量特征 (N,out_dim)。
        """
        if batch.ndim != 1 or batch.dtype not in (torch.int32, torch.int64):
            raise ValueError("Condition routing requires integer batch (N,)")
        num_graphs = _row_count(num_graphs, "num_graphs")
        torch._assert_async(
            torch.all((batch >= 0) & (batch < num_graphs)),
            "Condition batch id outside declared graph domain",
        )
        pieces = []
        for spec in self.specs:
            value = features[spec.name]
            rows = num_graphs if spec.scope == "graph" else batch.shape[0]
            if spec.kind == "categorical":
                if value.ndim != 1 or value.dtype not in (torch.int32, torch.int64):
                    raise ValueError("Categorical condition storage is integer (rows,)")
            elif (
                value.ndim != 2
                or value.shape[-1] != spec.input_dim
                or not value.is_floating_point()
            ):
                raise ValueError(
                    "Continuous condition storage is floating (rows,input_dim)"
                )
            if value.shape[0] != rows or value.device != batch.device:
                raise ValueError(
                    "Condition rows/device must match the declared graph/node domain"
                )
            if spec.scope == "graph":
                value = gather_axis(value, batch, dim=0)
            pieces.append(self.embedders[spec.name](value))
        return self.project(torch.cat(pieces, dim=-1))


class AliasedScalarEmbedding(nn.Module):
    r"""保存独立标量参数表，别名在前向之外解析。

    数学定义为

    $$
    \begin{gathered}
    c_b=T_{\operatorname{alias}(\lambda_b)}[0]
    \end{gathered}
    $$

    Args:
        embedding_dim (int): 标量输出宽度 C。
        label_mapping (typing.Mapping[str, str]): 模型全局输入标签到表名的映射，
            每个键拥有独立参数行，包括实际未使用的来源坐标。
        trainable (bool): 全局表可训练性。训练按实际来源零安全规则将全部声明行
            连接至第一个输出。

    Shape: 形状
        包含 (B,) 图索引的 LabelRoute 映射为 (B,C) 图标量特征。
        求值只访问活跃表，未使用参数与输出计算图分离。
    """

    def __init__(self, embedding_dim, label_mapping, *, trainable=True):
        super().__init__()
        self.label_mapping = _label_mapping(label_mapping)
        if (
            isinstance(embedding_dim, bool)
            or not isinstance(embedding_dim, int)
            or embedding_dim < 0
        ):
            raise ValueError("Scalar table width must be a nonnegative integer")
        if not isinstance(trainable, bool):
            raise ValueError("Scalar table trainability must be boolean")
        self.embedding_dim, self.trainable = embedding_dim, trainable
        self.tables = nn.ModuleDict(
            {name: nn.Embedding(1, embedding_dim) for name in self.label_mapping}
        )
        self.tables.requires_grad_(trainable)
        self.register_buffer(
            "zero_index", torch.tensor(0, dtype=torch.long), persistent=False
        )

    def forward(self, route: LabelRoute):
        r"""按声明的训练连接规则读取准备后的标量行。

        Args:
            route: 数据准备阶段生成的活跃名称与图行索引。

        Returns:
            torch.Tensor: 编码后的标量特征 (B,C)。
        """
        if (
            not isinstance(route, LabelRoute)
            or route.indices.ndim != 1
            or route.indices.dtype not in (torch.int32, torch.int64)
            or route.indices.device != self.zero_index.device
            or len(set(route.table_names)) != len(route.table_names)
            or any(
                name not in self.label_mapping.values() for name in route.table_names
            )
        ):
            raise ValueError("Scalar label embedding requires a declared LabelRoute")
        if not route.table_names:
            if route.indices.numel():
                raise ValueError("Nonempty graph ids require active label tables")
            return next(iter(self.tables.values())).weight.new_empty(
                0, self.embedding_dim
            )
        targets = torch.arange(len(route.table_names), device=route.indices.device)
        valid = ((route.indices >= 0) & (route.indices < len(route.table_names))).all()
        used = (route.indices.unsqueeze(-1) == targets).any(dim=0).all()
        torch._assert_async(
            valid & used,
            "LabelRoute must select every declared active table with valid indices",
        )
        rows = torch.stack(
            [self.tables[name](self.zero_index) for name in route.table_names]
        )
        result = torch.nn.functional.embedding(route.indices, rows)
        if self.training and self.trainable and route.indices.numel():
            safety = torch.stack(
                [table(self.zero_index) * 0.0 for table in self.tables.values()]
            ).sum(0)
            result = torch.cat((result[:1] + safety, result[1:]), dim=0)
        return result
