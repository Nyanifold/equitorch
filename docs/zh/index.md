# Equitorch 等变神经网络库

![equitorch](assets/logo-banner.svg)

`equitorch` 以显式表示和数据契约连接原子图、等变运算、网络组合与物理读出。构造计算图时，输入输出的变换律确定允许的耦合，irreps 与通道声明确定张量布局，图与条件计划确定数据行域，参数化方式确定可学习映射。

$$
f_\theta(\rho_{\mathrm{in}}(g)x)=\rho_{\mathrm{out}}(g)f_\theta(x).
$$

其中 $g$ 是所声明对称群的元素，$\rho$ 给出输入和输出表示。

## 从任务进入 {#task-entry}

如果是首次系统学习等变神经网络原理与 `equitorch` 算子体系，建议从[系列教程](tutorials/index.md)开始，按「群等变性基础 $\to$ 非周期图与径向基 $\to$ $SO(3)/O(3)$ 单输入算子 $\to$ 张量积与二阶/自旋读出 $\to$ $O(2)/SO(2)$ 边对齐与 `mmax` 截断 $\to$ 周期体系与应力自动微分」循序渐进掌握全部核心机制与实战代码。

[开发与复用索引](guide.md)从预测量的变换律出发，依次说明表示、数据、局部相互作用、条件化和任务读出之间的依赖关系。它同时连接各类运算的选择依据和 API，适合构造自定义网络或下游任务。

已有输入结构先进入[图数据、物种与条件](data/index.md)，随后通过[图处理](data/processing.md)生成离散相互作用域与可微几何。张量运算的选择依据见[数学定义总览](math/index.md)，字典组合的字段消费与返回策略见[字典接口](data/dictionary_contracts.md)。

## 按软件层定位 {#layers}

| 软件层 | 职责 | 文档入口 |
|---|---|---|
| `equitorch.irreps` | 群表示、multiplicity、通道、存储和耦合计划 | [SO(3)/O(3)](irreps/o3.md)、[O(2) / SO(2)](irreps/o2.md)、[通道](irreps/channeled.md)、[布局](irreps/layout.md) |
| `equitorch.data` | 字段、物种、条件与离散行域 | [数据准备](data/index.md) |
| `equitorch.processing` | 邻居图、周期位移和矩阵 pair 域 | [图处理](data/processing.md) |
| `equitorch.core` | 直接作用于张量的等变原语 | [原语数学定义](math/core.md) |
| `equitorch.nn` | 消息、注意力、前馈、条件与读出组合 | [网络组合](math/shared.md) |
| `equitorch.convert` | 来源结构核对、权重与固定状态迁移、等价性检查 | [转换与验证](conversion/index.md) |

原语、网络组合和模型页分别声明输入输出形状、irreps、多个输入的匹配规则与数学定义。参考网络页给出来源和对应结构，使用共享模块构造同类任务时可由任务索引进入相应操作。

```python
from equitorch.irreps import ChanneledIrreps, Irreps
from equitorch.core import TensorProduct

features = ChanneledIrreps(Irreps("1x0+1x1+1x2"), 16)
product = TensorProduct(features, features, features, mode="uuu")
```

此例的基础维数为 D=1+3+5=9，独立通道 C=16。声明三端通道逐一匹配后，两输入和输出均采用 `(N,9,16)`。更一般的副本连接、外部权重和批次规则见[张量积](primitives/tensor_product.md)。

## 整体文档结构 {#doc-structure}

本文档按「任务入口 → 基础表示与数据 → 底层原语 → 网络组合 → 整网参考 → 迁移验证 → 数学参考」组织各章节：

| 栏目 | 涵盖内容 | 主要入口 |
|---|---|---|
| **系列教程** | 由浅入深的理论 + `equitorch` 实战与可视化教程，覆盖对称性基础、分子图与径向基、$SO(3)/O(3)$ 原语、张量积与自旋/二阶读出、$O(2)/SO(2)$ 边对齐截断及周期体系应力微分 | [系列教程总览](tutorials/index.md)、[第 1 章](tutorials/01_symmetry_and_equivariance.md)、[第 4 章](tutorials/04_tensor_product_and_readouts.md)、[第 5 章](tutorials/05_o2_alignment_and_mmax.md)、[第 6 章](tutorials/06_periodic_systems.md) |
| **开发与复用索引** | 按预测目标变换律、数据域、耦合与读出需求检索对应模块与 API | [开发与复用索引](guide.md) |
| **数据与图域** | 原子图字典结构、物种与全局条件编码、物理常数、可微建图与周期位移、字段读写契约及测试数据集加载 | [图数据、物种与条件](data/index.md)、[图处理与可微几何](data/processing.md)、[字典消费与写入](data/dictionary_contracts.md)、[测试数据与样例](data/testing.md) |
| **不可约表示** | $O(3)/SO(3)$ 与 $O(2)/SO(2)$ 实不可约表示、独立通道包装 `ChanneledIrreps`、内存布局与张量积耦合计划 | [SO(3)/O(3)](irreps/o3.md)、[O(2) / SO(2)](irreps/o2.md)、[独立通道表示](irreps/channeled.md)、[存储布局](irreps/layout.md)、[耦合与执行计划](irreps/coupling.md) |
| **通用原语** | 包含以下底层算子分类：<br>1. **$O(3)/SO(3)$ 运算**：球谐函数、张量积、线性映射、Wigner-$D$ 旋转、激活门控、归一化与直积分解；<br>2. **$O(2)/SO(2)$ 运算与对齐**：$O(2)$ 线性/张量积/门控、$O(3)\leftrightarrow O(2)$ 对齐及对齐球谐卷积；<br>3. **通用与群无关原语**：径向基截断、分组聚合、球面网格与表示拆分 | [球谐函数](primitives/spherical_harmonics.md)、[张量积](primitives/tensor_product.md)、[O(2) 线性、张量积与门控](primitives/o2_ops.md)、[O(2) 群作用与 O(3)↔O(2) 对齐](primitives/o2_alignment.md)、[径向基与截断](primitives/radials.md) |
| **共享网络组合** | 面向图与消息传递的可复用高层组件，包括局部消息与几何、边注意力、扩展线性/门控/归一化/网格网络、标量条件、物理与张量读出、低秩/专家参数化与执行控制 | [消息与局部组合](nn/interactions.md)、[边注意力与多头聚合](nn/attention.md)、[物理读出](nn/physical_readout.md)、[张量读出](nn/tensor_readout.md)、[梯度输出](nn/gradient_output.md) |
| **参考网络** | 各类等变主干与整网实现说明，涵盖势能与图网络（NequIP、Allegro、MACE、GGNN）、球面 Transformer 与 $SO(2)$ 模型（EquiformerV2/V3、eSEN、eSCN、UMA、DPA-4）及量子哈密顿量模型（QHNet、QHNetV2、QHFlow2、DeepH-2、DeePTB-E3） | [NequIP](networks/nequip.md)、[MACE](networks/mace.md)、[EquiformerV2](networks/equiformer_v2.md)、[Fairchem UMA](networks/fairchem.md)、[QHFlow2](networks/qhflow2.md)、[DeePTB-E3](networks/deeptb_e3.md) |
| **转换与验证** | 外部框架到 `equitorch` 的迁移工具、输入字段与基础算子映射、各系列整网转换入口、参数快照与前向/反向/高阶导数等价性验证 | [总览与状态提交](conversion/index.md)、[输入图与来源字段](conversion/input_fields.md)、[参数化与快照](conversion/parameter_state.md)、[数值与高阶验证](conversion/verification.md) |
| **数学定义** | 统一的群论符号约定，以及原语、共享网络组合、参考网络、表示图数据与转换校验的完整数学公式对照 | [总览与符号](math/index.md)、[通用原语](math/core.md)、[共享网络组合](math/shared.md)、[网络与子模块](math/networks.md)、[表示与图数据](math/representations.md)、[转换与校验](math/conversion.md) |
