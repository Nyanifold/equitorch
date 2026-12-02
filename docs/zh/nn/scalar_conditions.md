# 标量条件、类型路由与性质拟合

电荷、自旋、数据集标签和辅助物性可以作为不变条件进入网络。条件的作用域、类别原点、连续宽度及参数共享应在构造与数据准备阶段声明，随后通过显式图索引或类型索引连接节点、边和输出网络。

## 条件规范与准备后的行域 {#specification}

`ConditionSpec` 声明 name、kind、scope、输入宽度和编码宽度。`source_key` 指定来源字段，`prepare_conditions` 将准备结果按 `name` 存储，模型从规范字段读取。

| kind 与 scope | 准备后形状 |
|---|---|
| categorical、node | `(N,)` 整数零起始类别 |
| categorical、graph | `(B,)` 整数零起始类别 |
| continuous、node | `(N,input_dim)` 浮点特征 |
| continuous、graph | `(B,input_dim)` 浮点特征 |

连续宽度为一时也保留末轴。类别偏移与整数转换在准备阶段完成，`offset_first` 先加 offset 再截断，`truncate_first` 先截断再加 offset。例如值 -1.5、偏移 100 分别得到 98 和 99。完整数据校验与零行域规则见[条件数据接口](../data/index.md#equitorch.data.ConditionSpec)。

## 图与节点条件编码 {#embedding}

`ScalarConditionEmbedding(specs,out_dim)` 要求非空有序规范和唯一名称。类别条件使用 Embedding，连续条件使用 Linear → SiLU → Linear，两层线性偏置由 `spec.use_bias` 声明。每个条件得到 `embedding_dim` 个标量，按规范次序拼接后经无偏置 Linear 和 SiLU 投影

$$
 c_i=\operatorname{SiLU}\!\left[W\operatorname{concat}_kE_k(q_{k,i})\right].
$$

`forward(batch,features,num_graphs=B)` 消费 `(N,)` INT32/INT64 图编号及条件字典 `features[spec.name]`，返回 `(N,out_dim)`。图条件先按 batch 收集，节点条件按同一节点行序读取。每个字段必须具有声明的 N 或 B 行，与 batch 同设备；连续浮点类型须能与编码器参数共同计算。显式 B 包含空图。

编码只读取传入字典并返回张量，外层 `data["conditions"]` 由所属模型传入。多条件的类别表互相独立，最终拼接次序是构造契约的一部分。

```python
import torch
from equitorch.data import ConditionSpec, prepare_conditions
from equitorch.nn import ScalarConditionEmbedding

specs = (
    ConditionSpec("charge", "categorical", "graph", 8, num_classes=201, offset=100),
    ConditionSpec("observable", "continuous", "node", 4, input_dim=2),
)
batch = torch.tensor([0, 0, 1])
features = prepare_conditions(
    {"charge": [-1, 2], "observable": [[.1, .2], [.3, .4], [.5, .6]]},
    specs, num_nodes=3, num_graphs=2, device="cpu", dtype=torch.float32,
)
values = ScalarConditionEmbedding(specs, out_dim=16)(batch, features, num_graphs=2)
assert values.shape == (3, 16)
```

MACE 的联合条件嵌入将该标量表示加到物种嵌入，NequIP 的 NodeTypeEmbed 通过公开 condition_specs 准备附加图类别，按 batch 读取类别表。SeZM 的电荷/自旋组合也公开各自规范。来源类别原点、图数和数据键通过模型输入转换连接，见[转换与验证](../conversion/index.md)。

## 数据集别名与独立参数表 {#labels}

`AliasedScalarEmbedding(C,mapping)` 为 mapping 的每个键建立独立 `(1,C)` Embedding 参数，包括只作为别名输入的未选表。映射值必须为已声明表名，参数表在构造时保留自己的坐标。C 可为非负整数。

`prepare_label_route` 在数据准备阶段进行一次别名映射，生成 `LabelRoute(table_names,indices)`。`table_names` 为实际活跃目标表，`indices (B,)` 把图行路由到这些表。编码前向返回 `(B,C)`，要求名称唯一、属于 mapping 的目标集合，索引有效且每个声明活跃表均被选择。索引须为与模块同设备的 INT32/INT64。

```python
from equitorch.data import prepare_label_route
from equitorch.nn import AliasedScalarEmbedding

mapping = {"a": "a", "subset": "a", "b": "b"}
route = prepare_label_route(["subset", "b"], mapping, device="cpu")
values = AliasedScalarEmbedding(8, mapping)(route)
assert values.shape == (2, 8)
```

训练且 `trainable=True`、非空图域时，前向向第一个输出添加全部声明表的乘零项，以保留来源的参数连接策略。评估只连接实际活跃表。空路由返回 `(0,C)`，无需构造活跃表。mapping 的一次映射语义与具体路由准备规则见[数据接口](../data/index.md)。UMA 用该组合编码数据集标签，原始标签也可由输出头保留用于命名。

## 连续电荷、自旋与类别编码 {#uma-dataset}

UMA 的 `ChgSpinEmbedding` 分别声明 charge 或 spin，以及三种编码方式。输出宽度 C 为偶数，输入按图行 `(B,)` 提供。

| 模式 | 计算 |
|---|---|
| `pos_emb` | 学习频率 W，输出整段 sin 后接整段 cos，正弦参数为 2πWq |
| `lin_emb` | Linear(q)，输入显式转换为 FP32 |
| `rand_emb` | 读取准备后的整数类别表 |

位置编码的 W 初始为标准正态乘 `scale`，`grad` 声明相应参数是否可训练。spin 的位置编码在 q=0 时返回全零，线性编码先把零替换为 -100。零值替换保留该分段的零输入导数，输入张量本身保持原值。线性参数须与 FP32 输入计算兼容。

rand 模式公开图类别 `condition_spec`，charge 的表为 201 行、准备偏移为 100，spin 为 101 行、偏移为零。前向接收规范整数编号，原始浮点条件的转换由数据准备完成。连续模式直接读取原标量，来源物理约束可同时消费原始 charge/spin 字段。

固定整数谐波的 `FourierBasis` 与该学习频率编码分别声明频率及分量排布，共享逐元素 sin/cos 函数。圆上角特征接口见[Fourier 编码](../primitives/grid.md#fourier)。

## 有序端点与类型对特征 {#edges}

`atomic_edge_features` 将径向 `edge_features (E,F)`、正整数原子序数 `(N,)`、有序节点索引 `(2,E)` 及两张 Embedding 表连接为

$$
 a_e=R_e\oplus E_s[Z_{s(e)}]\oplus E_t[Z_{t(e)}].
$$

输出为 `(E,F+C_source+C_target)`，端点表由调用方持有，支持独立宽度和共享参数。索引与原子序数须满足两张表的有效域，径向值与标签位于同一设备，拼接采用实际 dtype 提升。空边保持声明宽度。Equiformer 和 UMA 的相关输入组合消费这一端点特征接口。

模型内部类型编号由 SpeciesTable 在数据准备阶段建立。`edge_type_pairs` 提取 `(2,E)` 的来源/目标类型，或验证已有 provided 类型对，按每一端分别校验类别域。行主序类型对编号由调用方在校验后计算。

Allegro 的 `PerClassSpline` 将类号 `(E,)` 与浮点归一化距离 `(E,1)` 映射为 `(E,C)`。每类有独立 `(C,S)` 权重，基函数使用[余弦差平方窗](../primitives/radials.md#composition)，类/通道/基数和窗口支撑由构造器声明。该组合用于两体类型条件径向嵌入。进一步类型数据契约见[物种与类型](../data/index.md)。

## 全局 FiLM 与隐藏拟合层 {#film}

`ScalarGatedLayer(linear,activation)` 要求线性输出两倍隐藏宽度，将其分成 value 和 gate，计算 $v\odot\phi(g)$。输入输出均为不变标量，线性及其参数由调用方传入。

`ScalarFiLM` 编码一个共享全局条件，`encode` 接受 `(K,)` 或 `(1,K)`，返回一行 code。每个调制目标拥有投影器与两种对数强度

$$
 (a,b)=P_t(c),\qquad
 y=x\odot[1+\exp(s_t)\tanh(a)]+\exp(b_t)\tanh(b).
$$

`target_dims` 明确各目标宽度，projector 对 code 输出两倍目标宽度，`forward(features,code,target)` 保留 `(...,C_target)`。该条件向全部前导轴共享。projectors 注册为 ModuleList，强度张量的注册角色由传入对象决定。Parameter 自动注册，训练标志取其 requires_grad。普通 Tensor 保存为普通属性，不自动进入 state_dict，也不随模块 .to(...) 迁移。

`ScalarFittingNetwork` 组合隐藏层列表、输出层和可选 FiLM。输入 `(...,C_in)` 的前 `descriptor_dim` 列经第零目标调制，后续辅助列在进入首层前保留原值。配置 conditioner 时，调用需提供 condition。每个隐藏层之后使用相应 FiLM 目标，`features` 返回末层隐藏，`forward` 再经 output 投影。

该组合用于 SeZM 的普通或 GLU 拟合网络。FiLM 的 encoder、projectors、强度、目标宽度和调用位置均属于来源参数和行为契约。

## 类型选择的逐节点性质拟合 {#property}

`ScalarPropertyFitting` 将描述符、辅助参数、全局条件和模型类型接到拟合网络，返回 `(properties,hidden)` 张量元组，读取显式参数并保持输入对象。

| 输入 | 形状及作用 |
|---|---|
| descriptor | 浮点 `(N,C_descriptor)` |
| types、batch | 同设备 `(N,)`，接受 INT8/UINT8/INT16/INT32/INT64 并转为 INT64 |
| num_graphs | 显式非负图数 B，含空图 |
| frame | 可选 `(B,K_frame)`，归一化后按 batch 收集 |
| atomic | 可选 `(N,K_atomic)`，归一化后追加 |

对选定的拟合网络，把描述符与归一化辅助量拼成 $\widetilde d_i=d_i\oplus a_i$，同一全局条件 $c$ 还可进入网络的 FiLM。$F$ 给出网络预测值，$H$ 给出隐藏特征，$b_{z_i}$ 是类型偏置，$m_{z_i}$ 是类型保留掩码，$v_i$ 表示是否扣除零描述符基线。匹配到网络的节点按四项组织性质

$$
 \begin{aligned}
 y_i&=m_{z_i}[F(\widetilde d_i,c)-v_iF(0\oplus a_i,c)+b_{z_i}],\\
 h_i&=H(\widetilde d_i,c).
 \end{aligned}
$$

基线保留相同辅助量，衡量描述符相对零输入的贡献。类型掩码作用于最终性质，隐藏特征随所选网络返回。辅助输入准备确定F的实际自变量，网络选择确定适用的F/H，基线和类型规则控制最终输出。

描述符先转换为 `compute_dtype`。声明 frame_mean 时需要 frame，或使用 default_frame 广播为 B 行，按 `(frame-mean)*inv_std` 计算。声明 atomic_mean 且未启用 ignore_atomic 时读取原子参数并采用同样归一化。均值与逆标准差需由调用方按匹配宽度提供。

全局 condition 在 `film_first_network=False` 时按节点广播后追加，设为 True 时省略这组追加列并仅执行第零网络。所有执行路径均将同一 condition 传给 network.features 及真空基线调用，实际 FiLM 调制由该网络的 conditioner 决定。最终标量输入为描述符与各辅助输入的拼接。模型执行需要 bias `(T,C_out)` 和 type_keep `(T,)`，这些表及统计量、条件和默认值保存为独立持久缓冲区。

`shared_types=True` 要求一个网络，False 要求 T 个网络。独立类型路径对全部网络求值，再按 `types==index` 选择输出与隐藏，各网络须有匹配的输入宽度及可相加的输出和隐藏宽度。`film_first_network=True` 全局使用第零网络，其余已注册网络保留参数身份。

若 `vacuum_types` 非 None，构造零描述符并保留相同辅助输入。共享路径总是扣除这条基线，独立类型路径按每类型标志决定，超出所给标志长度的类型默认扣除。

合法类型索引域为 `[-T,T)`。共享或第零网络路径的负类型按 Python 负索引选择偏置与掩码，独立类型路径的负类型不匹配任何网络，其性质与隐藏为零。类型掩码仅作用于最终性质，隐藏特征按网络选择独立返回。

输出性质恢复为 `output_dtype`，隐藏保持实际拟合计算精度。网络输入输出宽度、类型表、条件和辅助统计量须在构造与数据准备阶段匹配，参数和统计缓冲区需满足计算设备与 dtype 要求。共享标量层和初始化规则见[标量网络](scalar_networks.md)。


```python
import torch
from torch import nn
from equitorch.nn import ScalarAffine, ScalarFittingNetwork, ScalarPropertyFitting

network = ScalarFittingNetwork(
    [ScalarAffine(3, 4, activation=nn.SiLU())], nn.Linear(4, 1), descriptor_dim=3,
)
fitting = ScalarPropertyFitting(
    [network], descriptor_dim=3, num_types=2, shared_types=True,
    compute_dtype=torch.float32, output_dtype=torch.float32,
    bias=torch.zeros(2, 1), type_keep=torch.ones(2, dtype=torch.bool),
)
values, hidden = fitting(
    torch.randn(3, 3), torch.tensor([0, 1, 0]), torch.tensor([0, 0, 1]), 2,
)
assert values.shape == (3, 1) and hidden.shape == (3, 4)
```

## API {#api}

::: equitorch.nn.ScalarConditionEmbedding
::: equitorch.nn.AliasedScalarEmbedding
::: equitorch.nn.models.fairchem.embedding.ChgSpinEmbedding
::: equitorch.nn.atomic_edge_features
::: equitorch.nn.models.allegro.spline.PerClassSpline
::: equitorch.nn.ScalarGatedLayer
::: equitorch.nn.ScalarFiLM
::: equitorch.nn.ScalarFittingNetwork
::: equitorch.nn.ScalarPropertyFitting
