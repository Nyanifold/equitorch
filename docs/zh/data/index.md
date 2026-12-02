# 图数据、物种与条件

等变网络同时消费空间量、离散标签和图归属。空间量由表示类型确定变换律，离散标签确定参数表的行，图归属确定归约和条件分派的范围。数据准备应先明确这三类对象，再构造几何与特征。`equitorch.data` 提供键名、物种表、条件规范和图分段；浮点几何与邻居搜索接口位于 `equitorch.processing`。

## 字段与行域 {#fields}

AtomicDataDict 表示遵循约定的 Python 字典。各模型通过其接口声明实际读取、写入和返回的字段。`equitorch.data.keys` 提供公共键名常量，构造器中的 `key_mapping` 决定支持映射的模块使用哪些实际键。

| 字段 | 常用形状 | 变换与用途 |
|---|---|---|
| `pos` | `(N,3)` | 欧氏位置，随旋转、平移和节点置换变换 |
| `atomic_numbers` | `(N,)` | 正整数原子序数，直接查表时作为元素编号 |
| `atom_types` | `(N,)` | 模型全局物种表的零基行号 |
| `edge_index` | `(2,E)` | 第 0 行为 src，第 1 行为 dst |
| `batch` | `(N,)` | 每个节点所属的图 |
| `ptr` | `(B+1,)` | 按图连续排列节点的分段边界 |
| `cell`、`pbc` | `(B,3,3)`、`(B,3)` | 行向量晶胞及周期标志 |
| `unit_shifts` | `(E,3)` | 与有向边绑定的整数晶格平移 |
| `edge_vectors` | `(E,3)` | 包含周期平移的有向欧氏位移 |
| `edge_lengths` | `(E,1)` | 字典中的标量边长约定 |
| `node_features` | 由 irreps 与布局声明 | 节点表示系数 |
| `edge_attrs`、`edge_embedding` | 由模块声明 | 等变边属性与不变径向特征 |

这里 $N$、$E$、$B$ 分别为节点、边和图数。张量函数与字典字段可以采用不同的明确形状，例如 `edge_geometry` 返回 `(E,)` 边长，写入字段的模块负责声明其存储形式。图数由调用方显式提供时，可以保留末尾空图。

节点类型、边索引、图归属和周期整数平移是离散数据。位置、晶胞与连续条件是浮点量，准备过程及模型调用按其契约保留自动微分连接。字典返回原对象、浅副本或独立结果的规则见[字典接口](dictionary_contracts.md)。

## 物种决定参数表 {#species}

原子序数表达化学元素，模型类型表达参数表中的行。模型在构造时确定物种顺序，同一顺序用于整个批次和训练过程。

$$
\tau(Z_k)=k,\qquad 0\le k<T.
$$

`SpeciesTable` 使用元素表支持范围内唯一的正原子序数，按声明顺序建立模型表。`from_names` 接收元素符号，`from_type_map` 接收值连续覆盖 `0,…,T-1` 的原子序数到类型双射。`encode` 在数据准备阶段把 `(N,)` 原子序数转换成同设备的 int64 类型行号，并验证每个元素都在表内。空节点张量可以得到空编码，参数表本身声明至少一个物种。

```python
import torch
from equitorch.data import SpeciesTable, edge_type_pairs

table = SpeciesTable.from_names(["H", "C", "O"])
numbers = torch.tensor([8, 1, 1])
types = table.encode(numbers)                 # [2,0,0]
edges = torch.tensor([[1, 2], [0, 0]])
endpoint_types = edge_type_pairs(types, edges, num_types=3)
assert endpoint_types.shape == (2, 2)
```

`validate_atomic_numbers` 验证正原子序数及嵌入表排他上界。`validate_type_indices` 验证 `[0,T)` 的模型行号，支持声明的整数行形状，返回 int64 张量。它们的设备端范围断言可以进入编译和导出计算图。

`edge_type_pairs` 接受 `(N,)` 或 `(N,1)` 节点类型，要求其与边索引同设备，并按 `edge_index` 两行顺序返回 `(2,E)`。若提供权威 `provided` 端点类型，则仅消费该张量并验证类型范围，输出使用其设备，另两个参数可以为 `None`。端点类型的行顺序与后续二元表索引的定义共同构成参数匹配契约。

## 条件的作用域与编码 {#conditions}

外场强度、温度、电荷类别和数据集标签等条件需要同时声明行域与编码方式。`ConditionSpec` 通过 `scope` 区分节点与图，通过 `kind` 区分类别与连续特征，并用 `name` 标识模型消费的条件键。

| 规范 | 原始形状 | 准备后形状 | 数据类型 |
|---|---|---|---|
| 节点类别 | `(N,)` 或 `(N,1)` | `(N,)` | int64 |
| 图类别 | `(B,)` 或 `(B,1)` | `(B,)` | int64 |
| 节点连续特征 | `(N,K)`，K=1 时也接受 `(N,)` | `(N,K)` | 声明的浮点精度 |
| 图连续特征 | `(B,K)`，K=1 时也接受 `(B,)` | `(B,K)` | 声明的浮点精度 |

连续条件的各分量按空间不变量使用。具有方向的条件应进入声明向量或更高阶 irreps 的嵌入，再与网络特征耦合。图级条件在模型中根据 `batch` 分派到节点，节点级条件直接匹配节点行。

`prepare_conditions` 读取 `values[spec.source_key or spec.name]`，返回以 `spec.name` 为键的新字典。每个规范给出唯一模型键，节点和图数通过独立参数显式提供。`input_dim` 是准备后连续特征宽度，`embedding_dim` 是后续嵌入宽度。空规范及零行域合法，返回张量使用目标设备。

```python
from equitorch.data import ConditionSpec, prepare_conditions

specs = [ConditionSpec(
    name="temperature", kind="continuous", scope="graph",
    input_dim=1, embedding_dim=16, source_key="T",
)]
conditions = prepare_conditions(
    {"T": torch.tensor([300., 450.])}, specs,
    num_nodes=5, num_graphs=2, device="cpu", dtype=torch.float32,
)
assert conditions["temperature"].shape == (2, 1)
```

类别偏移与整数截断有明确顺序。`offset_first` 计算 `trunc(q+offset)`，`truncate_first` 计算 `trunc(q)+offset`，随后验证零基表范围。连续特征通过设备和精度转换保留其张量梯度连接。条件嵌入及别名参数表见[标量条件](../nn/scalar_conditions.md)。

## 命名表与图分段 {#routes-and-partitions}

当多个输入标签共享参数表时，`prepare_label_route` 按声明的名称映射准备 `LabelRoute`。它保存活跃表名的不可变元组，以及逐图选择该元组行的 int64 `indices`。映射执行一次 `mapping[label]`，映射值须出现在键集合。活跃表包含本批次选择的目标，沿映射键的声明顺序排列。直接构造 `LabelRoute` 接受 int32 或 int64 索引，构造器验证结构，消费模块验证范围、实际表名与活跃性。

图专家和分段读出进一步需要节点与边的连续行域。`prepare_graph_partition` 读取已按图排列的 `batch` 和 `edge_index`，要求正整数 $B\ge1$，输入 `batch` 和 `edge_index` 为同设备 int64。它保存每图节点数、边数及归属张量，支持 $N=E=0$ 的全空批次。

$$
n_b=\sum_i\mathbf1_{b(i)=b},\qquad
E_b=\sum_e\mathbf1_{b(s(e))=b}.
$$

`GraphPartition` 的节点和边计数采用不可变元组，归属采用同设备的 int64 张量。节点按图连续，边按所属图连续，两个端点属于同一图。显式空图保留零计数。`validate_nodes` 验证节点域，`validate` 同时验证边数和逐边图归属，具体图内端点连接由输入边索引给出。同图内重连且节点归属、逐图边数及边行归属保持一致时，可复用这一行域计划。归属、计数、行序或设备改变后，应重新准备相应计划。节点独立读出可使用 `prepare_node_partition`，它声明相同节点域和空边域。

```python
from equitorch.data import prepare_graph_partition

batch = torch.tensor([0, 0, 2])
edges = torch.tensor([[0, 1], [1, 0]])
partition = prepare_graph_partition(batch, edges, num_graphs=3)
assert partition.node_sizes == (2, 0, 1)
assert partition.edge_sizes == (2, 0, 0)
partition.validate(batch, edges)
```

这些计划声明离散行域。路由器系数和模型特征在前向中以浮点张量参与计算，其梯度由对应组合模块保留。图与节点条件的编码及参数表选择见[标量条件](../nn/scalar_conditions.md)；离线测试结构加载函数 `load_mp`、`load_qm9`、`load_all` 见[测试数据与样例](testing.md)。

## API {#api}

::: equitorch.data.SpeciesTable

::: equitorch.data.validate_atomic_numbers

::: equitorch.data.validate_type_indices

::: equitorch.data.edge_type_pairs

::: equitorch.data.ConditionSpec

::: equitorch.data.prepare_conditions

::: equitorch.data.LabelRoute

::: equitorch.data.prepare_label_route

::: equitorch.data.GraphPartition

::: equitorch.data.prepare_graph_partition

::: equitorch.data.prepare_node_partition
