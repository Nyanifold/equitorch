# 随机正则与重计算执行

等变特征的随机正则需要声明掩码的群作用和共享范围。图级路径掩码在整图内共享，表示副本掩码在同一 irrep 的全部分量上共享。检查点与执行策略则调度已声明的数学运算，保留其参数、输入连接和随机决策。

## 不变掩码与固定路径等变性 {#symmetry}

对表示分量 $m$，缩放掩码 $a$ 按不变标量作用

$$
 y_{imc}=a_{ic}x_{imc}.
$$

因此同一副本的全部 $m$ 使用相同值，SO(2) 的余弦与正弦对也共享值。O(3) 奇标量特征可保留，随机掩码采用偶标量作用。

固定一次采样后，旋转检查应重用同一掩码。节点、图或特征组置换时，对应掩码同步重排。训练中的独立两次采样属于不同随机路径，数值对照需要显式控制实际掩码。有限网格上的逐点掩码是一种方向相关随机场，其固定样本的旋转性质还取决于该场如何变换。

## 每图路径随机失活 {#graph}

`GraphDropPath(p)` 对每个图采样一次 Bernoulli 变量

$$
 y_i=\frac{M_{b(i)}}{1-p}x_i,\qquad M_b\sim\operatorname{Bernoulli}(1-p),\quad0\le p<1.
$$

输入为浮点 `(N,...)`，输出同形，全部特征、表示、特征组和通道共享该图掩码。`batch (N,)` 须为与输入同设备的 INT64 图编号，`num_graphs=B` 须显式给出非负图数，允许尾部空图。

`sample_mask(x,B)` 返回 `(B,1,...)`，单例轴数量与特征秩对应。训练采样使用 `floor((1-p)+rand)/(1-p)` 的运算顺序。`forward(x,batch,B,mask=...)` 可重放已经缩放的掩码，按图编号广播到样本。

评估模式及 $p=0$ 返回原输入对象，保留随机状态，仍校验样本轴、batch 和图数。构造器拒绝 $p=1$，可在活跃训练配置中显式提供零掩码关闭整条路径。

## 表示副本与特征组掩码 {#representation}

`EquivariantDropout` 在构造时固定表示、采样域、掩码槽和特征组轴。输入为浮点特征，表示须非空，普通表示为 `(N,*focus,D)`，显式通道为 `(N,*focus,D,C)`，其中 `*focus` 必须与 `focus_shape` 完全一致。

SO(3)/O(3) 可使用普通表示对象或字符串。SO(2) 使用带类型的 `SO2RealIrreps`，或包装该对象的 `ChanneledIrreps`。构造器由表示对象选择对应群的门核。

`mask_groups` 为每个规范基础副本指定随机槽，重复索引共享同一次采样。组号可跳过部分槽。`num_masks` 明确总槽数，默认取最大组号加一，必须覆盖全部索引，未使用槽仍保留在采样形状中。

| 配置 | 掩码首轴与特征组轴 |
|---|---|
| `sampling="node"` | 首轴为 N，调用不消费 batch 或 num_graphs |
| `sampling="graph"` | 首轴为 B，须提供同设备 INT64 batch 和显式 num_graphs |
| `share_focus=False` | 特征组轴为 `focus_shape`，各位置独立采样 |
| `share_focus=True` | 每个特征组轴长度为一，广播到声明组形状 |

掩码尾部为 `(num_masks,)`，显式通道输入则为 `(num_masks,C)`。`component_order` 可声明 SO(2) 系数存储置换，掩码仍按规范副本路由。`component_mask_indices` 给出每个存储分量实际读取的掩码槽。

`sample_mask` 对全一张量调用 PyTorch dropout，返回已缩放乘数。训练 $p<1$ 时保留项为 $1/(1-p)$，$p=1$ 时默认采样为零。前向经纯 Gate 或 SO2RealGate 展开到分量，保留输入的梯度连接。

```python
import torch
from equitorch import ChanneledIrreps, Irreps
from equitorch.nn import EquivariantDropout, GraphDropPath

features = torch.randn(6, 9, 4)
drop = EquivariantDropout(
    ChanneledIrreps(Irreps("1x0+1x1+1x2"), 4), probability=0.2,
)
mask = drop.sample_mask(features)  # (6,3,4)，已缩放
output = drop(features, mask=mask)
assert output.shape == features.shape

path = GraphDropPath(0.1)
batch = torch.tensor([0, 0, 0, 1, 1, 1])
path_mask = path.sample_mask(features, 2)  # (2,1,1)
output = path(features, batch, num_graphs=2, mask=path_mask)
```

## 显式掩码与非活跃分支 {#replay}

两种模块的 `mask` 均要求形状与采样计划完全一致、设备和 dtype 与输入相同且不求梯度。活跃训练分支直接使用提供的乘数，调用方负责其数值和缩放约定。显式掩码覆盖默认采样，包括 $p=1$ 的默认零采样。

评估模式和 $p=0$ 在调用进入时验证布局及所需图元数据，然后直接返回输入，忽略传入 mask。`sample_mask` 在这些模式返回全一掩码且不消费随机数。

图采样的槽数取显式 B，节点数为零仍可声明非零图数并按图采样。空节点、空组和随机状态的消费由所选采样域决定。编译与即时执行的随机生成顺序由各执行器决定，逐值对照可注入相同实际掩码。

两类随机模块均无学习参数，布局掩码索引为非持久状态，采样掩码由调用返回值或当前前向使用。可学习残差缩放的参数与广播契约见[标量缩放](scalar_scaling.md)。

## 从球面布局生成共享规则 {#spherical}

`spherical_dropout(layout,C,p,sharing=...)` 将球面阶数与频率元数据转换为掩码路由。

| `sharing` | 共享索引 |
|---|---|
| `all` | 全部副本共用一个槽，通道仍独立 |
| `degree` | 同一来源角动量 l 共用槽 |
| `degree_offset` | 按 l-|m| 共用槽，要求局部 SO(2) 存储 |

完整 `l_major` 布局采用 SO(3) 门，其余布局采用实 SO(2) 门并保留存储置换。`degree` 与 `degree_offset` 分配 $L+1$ 个随机槽，包含可能未使用的槽。工厂按每阶 multiplicity 和统一 M 展开路由，逐副本非均匀截断布局可直接构造 `EquivariantDropout` 并显式给出对应掩码组。

`degree_offset` 对同一来源 l 的不同局部频率可使用不同槽，遵循局部 SO(2) 的共享规则。完整 SO(3) 表示的固定掩码检查需要在该表示的所有 m 上共享相同值。

Equiformer V2 的投影随机失活使用跨表示共享的通道掩码，V3 的投影可按角动量与通道采样。图路径随机失活在残差分支进入相加前使用。注意力权重、归一化分母内指数项、门分支及网格场各有独立的随机操作位置，分别由[注意力](../primitives/scatter.md)、[标量门](../primitives/activations.md)与[网格组合](../primitives/grid.md)声明。

## 检查点与随机决策 {#checkpoint}

`checkpoint_call(function,*args,**kwargs)` 使用非重入检查点，张量和元数据作为显式输入，返回函数原有输出。几何、径向值、矩阵及当前批次需通过调用参数保留相应图连接。

$$
 \operatorname{Checkpoint}(f,x)=f(x),\qquad
 D_x\operatorname{Checkpoint}(f,x)=D_xf(x).
$$

即时执行使用 `preserve_rng_state=True`，按 PyTorch checkpoint 的保存范围重放随机状态，覆盖 CPU 与推断的一种设备类型。其他设备类型、自建 Generator 及 Python/NumPy 随机状态需由调用方管理。编译执行还通过选择性上下文保存不可变、带随机种子标签的算子结果，其余运算优先重计算。实际保存内容可包含随机失活输出或掩码，内存和速度收益取决于具体计算图。

调用方应保证重计算期间的函数、参数、输入和外部可变状态满足一致性要求。配置 checkpoint 的数学关键字参数直接传给所包装函数。局部网格、FFN 或整块的重计算范围由其组合声明，运算次序和随机分支共享仍属于该组合的数学定义。

## 多项式执行策略与缓存 {#execution}

`configure_execution(module,policy=...)` 遍历模块树中的可重建执行器，重建所选后端并清理模块提供的执行缓存，返回配置的执行器数量。

| `policy` | 执行选择 |
|---|---|
| `auto` | 按设备与算子支持域选择执行器，对称缩并的优化 CUDA 前向用于反向和前向 AD 均未激活的调用 |
| `autograd` | 使用普通 PyTorch 多项式执行路径，适用于需要相应高阶导数的计算 |

配置在编译后的张量计算之外执行。数学路径、参数对象和检查点数值由同一模块及计划保留，实际浮点收缩顺序可随执行器改变。设备与精度迁移、deepcopy 会依据当前策略准备执行子模块，其派生缓冲区不作为学习状态写入检查点。

带权张量积的 `EQT_WEIGHTED_TP_GROUPING` 在构造时选择路径分组，默认开启。开启值为 `1/true/on`，关闭值为 `0/false/off`，忽略大小写及两端空白，其他值报错。该环境变量控制对应构造分支，参数坐标和路径语义见[张量积](../primitives/tensor_product.md)。

固定索引及其伴随求和、矩阵与特征的混合导数、融合对齐和逐次数张量程序共同决定连续导数的执行路径，具体数学与形状见[执行与自动微分](execution.md)。

来源转换还需核对概率、槽数、路由、采样域、操作位置及共享关系。相同参数字典无法独立确定随机行为，转换配置与报告见[转换与验证](../conversion/index.md)。

## API {#api}

::: equitorch.nn.GraphDropPath
::: equitorch.nn.EquivariantDropout
::: equitorch.nn.spherical_dropout
::: equitorch.nn.execution.checkpoint_call
::: equitorch.core.configure_execution
