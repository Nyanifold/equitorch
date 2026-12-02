# 专家权重、系统分段与导出

专家组合先按不变系数混合参数，再将每个系统的有效矩阵作用于对应行域。相同系统内的节点、边或中间通道共享这一矩阵。表示结构由所连接的线性原语保留，系数如何从条件或组成生成则由路由网络声明。

## 系数与参数混合 {#mixing}

`mix_expert_weights` 接受 `(P,*parameter_shape)` 专家张量与 `(B,P)` 系数，计算

$$
 \Theta_b=\sum_{p=1}^Pa_{bp}\Theta_p.
$$

返回 `(B,*parameter_shape)`，保留专家参数及系数的梯度。函数直接使用提供的系数，输入须满足收缩的设备与 dtype 要求，混合阶段显式关闭参数设备类型的 autocast。

`ExpertCoefficientNorm` 对浮点 `(B,P)` logits 提供两种来源公式，B 与 P 须为正。

$$
 \begin{aligned}
 a_{bp}^{softmax}&=\operatorname{softmax}_p(z_b)+0.005,\\
 a_{bp}^{absolute}&=\frac{|z_{bp}|+2/B}{\sum_q(|z_{bq}|+2/B)}.
 \end{aligned}
$$

前者的行和为 $1+0.005P$，后者为 L1 归一化。absolute_l1 的偏移取决于输入系统数 B，包含在批次语义中。构造 mode 分别为 softmax_floor 与 absolute_l1。

## 连续行域及分块交集 {#partition}

`SegmentPartition` 是不可变 Python 行切片计划，记录 `num_systems`、`num_rows` 和 `(system,start,stop)` 元组。系统数须为正，行数可为零。切片在当前输入块内从零连续覆盖全部行，系统编号严格递增，可以省略当前块之外的系统。

`from_sizes(sizes,start=0,rows=None)` 从连续系统行数建立当前块交集。sizes 可为整数序列或一维 INT32/INT64 Tensor，后者在构造时读取为 Python 值。块位于总行域内，rows 默认取 start 之后的全部行。

零长度系统和与块边界接触的零长度交集可保留在计划中。所有切片坐标均相对当前块，系统编号仍指向完整系数表。构造发生在编译张量执行之外，输入行必须已按该系统顺序排列。

```python
from equitorch.nn import SegmentPartition

partition = SegmentPartition.from_sizes((2, 0, 3), start=2, rows=1)
assert partition.num_systems == 3
assert partition.num_rows == 1
assert partition.segments == ((0, 0, 0), (1, 0, 0), (2, 0, 1))
```

图数据中的 GraphPartition 描述节点和边的完整分域，SegmentPartition 描述某次张量行块的执行切片。两者可按相同图计数连接，详见[图分段数据](../data/index.md)。

## 稠密专家线性 {#dense}

`ExpertLinear(P,I,O)` 保存 `(P,O,I)` 权重及可选 `(O,)` 共享偏置，按系统混合矩阵后计算

$$
 y_n=W_{b(n)}x_n+b_0,\qquad W_b=\sum_pa_{bp}W_p.
$$

输入为 `(N,...,I)`，系数为 `(B,P)`，partition 的行数须为 N、系统数须为 B。返回 `(N,...,O)`，中间轴保持独立，各系统切片使用自己的矩阵。

execution=linear 使用带偏置的 F.linear。execution=matmul 使用 `x@W.T`，所有片段拼接后再加共享偏置。两者均保存输出优先矩阵，参数坐标相同，实际融合与 autocast 行为随表达式定义。

专家和偏置均初始化于 $[-1/\sqrt I,1/\sqrt I]$。偏置独立于专家系数，参数可训练性由调用方设置。

```python
import torch
from equitorch.nn import ExpertLinear, SegmentPartition

linear = ExpertLinear(3, 4, 2)
coefficients = torch.softmax(torch.randn(2, 3), dim=-1)
partition = SegmentPartition.from_sizes((2, 1))
y = linear(torch.randn(3, 4), coefficients, partition)
assert y.shape == (3, 2)
```

## SO(2) 专家线性 {#so2}

`ExpertSO2Linear` 为 SO2Linear 的完整逻辑权重保存专家轴，按系统混合后逐段调用同一外部权重原语。两端分别声明频率、基础 multiplicity 和通道，mixing 选择 complex 或 real。

普通输入为 `(N,...,D_in)`，显式通道输入为 `(N,...,D_in,C_in)`，输出采用独立输出布局。首轴按 partition 分段，其他前导轴共享该系统矩阵。核心线性无偏置，专家参数默认为 `(P,weight_numel)`。

初始化为均值零、标准差 $1/\max(1,C_{in})$ 的正态分布。该尺度按所声明的独立通道计算。权重本身保持 SO(2) 的频率结构，旋转作用与复块定义见[线性原语](../primitives/o2_ops.md#linear)。

## 单层与模块树的固定系数导出 {#merge}

`ExpertLinear.merged_linear_layer(coefficients,system=...)` 为选中系数行导出普通层。linear 路线返回 nn.Linear，matmul 路线返回配置为 matmul 的 ScalarAffine。保持选中有效权重、共享偏置、精度、设备、参数训练标志和层的训练模式。

`merge_expert_layers(module,coefficients,system=...)` 深拷贝模块树，将 ExpertLinear 与 ExpertSO2Linear 实例替换为相应普通线性或 SO2Linear。它要求显式选择合法系统行，系数及有效导出权重须有限。构造导出模块在 fork_rng 范围内执行，保留相应 CPU/CUDA 随机状态。

导出后有效矩阵成为新的 Parameter，系数和专家轴的导数属于导出前模型。优化器与参数转换报告按新的坐标建立，来源参数的训练标志保留到合并矩阵。

## 模块及参数共享 {#sharing}

导出使用模块和专家参数的对象身份保存共享关系。一个专家模块被多个路径引用时，共享同一导出模块。同一专家 Parameter 的多个消费者也继续共享合并后的 Parameter。

稠密与 SO(2) 扁平存储引用同一专家坐标时，导出通过固定 reshape 参数化连接不同形状。共享关系依据参数身份，数值相等的独立张量仍为独立坐标。树替换完成后，工具清理其中实际提供的执行缓存钩子。

低秩增量与专家混合可在权重侧按各自坐标连接，因子共享及合并语义见[低秩参数化](low_rank.md)。

## UMA 路由上下文与分块 {#routing}

UMA 的 MOLE、MOLEDGL 与 MOLE_SO2Linear 为来源组合包装共享专家层。MOLEGlobals 持有当前 `(B,P)` 系数、连续行数和块起始偏移；实际输入的首轴可表示节点或边，由所属投影声明。MOLE 使用 F.linear，MOLEDGL 使用 matmul，并限定二维或三维输入及零块偏移。

`capture_mole_routing` 在分块前捕获本次前向的系数连接和不可变行数，`mole_routing_scope` 为某块绑定该路由及 start，退出或发生异常时恢复此前上下文。检查点重计算可据此读取本次前向的绑定。

通用专家层直接接收系数和 SegmentPartition，框架包装接收上下文。数据准备提供完整图节点/边计数，具体模型选择各投影的行域。路由生成、组成采样和模型配置见[Fairchem UMA](../networks/fairchem.md)。

## 条件冻结与模型适用域 {#applicability}

固定一张图的有效系数只固定了该条件下的矩阵。UMA 主干的 merge_experts 在评估模式计算选中图的路由并导出独立副本，附加 ExpertMergeGuard 校验后续输入的实际电荷、自旋、准备类别、数据集和组成条件。

absolute_l1 路由还保留原系统数 B。组成含 self 计数时匹配实际计数，其他组成配置按所声明比例检查。数据集头另有命名空间选择，整模型导出同时保留主干与头的适用域检查。

条件适用域属于模型级语义，通用 merge_expert_layers 只按显式系数导出。来源转换核对专家轴、系数公式、参数共享、偏置和执行表达式，见[转换与验证](../conversion/index.md)。

## API {#api}

::: equitorch.nn.experts.mix_expert_weights
::: equitorch.nn.ExpertCoefficientNorm
::: equitorch.nn.SegmentPartition
::: equitorch.nn.ExpertLinear
::: equitorch.nn.ExpertSO2Linear
::: equitorch.nn.merge_expert_layers
