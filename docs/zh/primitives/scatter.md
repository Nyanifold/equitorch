# 分组聚合与标量注意力

图消息需要从边域归约到接收节点，注意力还需要在同一接收组内竞争。`ScatterSum` 负责线性归约，`ScatterSoftmax` 负责不变标量的组内归一化。表示系数上的归约使用所有分量共享的标量权重，以保持其变换律。

## 分组、轴与广播 {#groups}

两类模块都通过显式 `dim` 选择长度为 $E$ 的归约轴。索引可为 `(E,)` 的组编号，或规范 `[src,dst]` 的 `(2,E)` 矩阵，矩阵接口读取第二行。索引为 INT32 或 INT64，与值位于相同设备。`num_nodes=N` 给出完整组数，省略时由最大组编号加一推导，空索引推导为零。

| 运算 | 输入 | 输出 |
|---|---|---|
| `ScatterSum` | `(...,E,...)` | 对应轴替换为 `N` |
| `ScatterSoftmax` | `(...,E,...)` | 保留输入形状 |

显式 $N$ 可保留没有入边的节点和尾部空组。权重须为张量，可以是零维全局标量、`(E,)`、`(E,1)`，或与输入直接可广播的张量。两种逐边形状会先将边轴对齐到 `dim`。其他形状按 PyTorch 广播规则匹配。

`ScatterSoftmax` 还接受 `ptr`，与索引恰好提供一个。`ptr` 是与值同设备的 INT32 或 INT64 张量，长度为 $N+1$，按连续边段分组，相邻指针可相等以声明空组。调用方应提供从零开始、单调且末值为 $E$ 的合法指针。显式 `num_nodes` 须与段数一致。

## 求和与度数归一化 {#sum}

设 $t(e)$ 为边的组编号，默认 $w_e=1$。`ScatterSum` 计算

$$
 y_i=\sum_{e:t(e)=i}w_ex_e.
$$

可选归一化在分子求和后除以 $d_i^\alpha$（或逐剩余坐标 $d_{ia}^\alpha$）。各配置为

| `normalize` | $d_i$ | $\alpha$ |
|---|---|---|
| `None` | $1$ | — |
| `avg_neighbors` | $\#\{e:t(e)=i\}$ | $1$ |
| `sqrt_degree` | $\#\{e:t(e)=i\}$ | $\frac{1}{2}$ |
| `weighted_avg` | $\sum_{e:t(e)=i}w_{ea}$ | $1$ |
| `weighted_sqrt` | $\sum_{e:t(e)=i}w_{ea}$ | $\frac{1}{2}$ |

其中 $a$ 代表除边轴外的当前剩余坐标，$w_{ea}$ 是 `weights` 按声明广播到值张量之后的权重：全局标量 $w$ 给出 $w\cdot\#\{e:t(e)=i\}$，逐边权重得到每个目标节点一个和，逐边逐通道权重则在每个通道得到独立的和。$d_i$ 先取 `clamp_min(degree_floor)`，默认下界为一。加权归一化要求显式提供权重；`degree_floor=0` 时，正权重和给出通常的加权平均或平方根归一化，非正度数组输出零。空组输出零。

任意 irreps 的系数都可线性求和。若使用权重，保持等变性要求每个不可约表示副本的全部 $m$ 分量使用相同不变标量。通道、特征组和注意力头可以使用不同权重。

```python
import torch
from equitorch import ScatterSum

values = torch.tensor([[1., 2.], [3., 4.], [5., 6.]])
destination = torch.tensor([0, 1, 0])
result = ScatterSum()(values, destination, num_nodes=3)
# result 为 [[6.,8.],[3.,4.],[0.,0.]]
```

## 稳定的组内标量归一化 {#softmax}

`ScatterSoftmax` 的输入 $z_e$ 为不变标量对数权重。可选 `softcap=s` 先计算 $\widetilde z_e=s\tanh(\frac{z_e}{s})$，默认 $\widetilde z_e=z_e$。为简化公式，以下省略独立通道下标。

令 $m_i$ 为组内最大值，$D_e$ 为指数随机失活乘数，定义

$$
 q_e=D_ew_e\exp(\widetilde z_e-m_{t(e)}),\qquad
 h_i=\sum_{f:t(f)=i}q_f+b_i\exp(-m_i).
$$

其中 `denominator_bias` 为原始指数坐标中的非负偏置 $b_i$，广播到轴移到首位后的组形状 `(N,...)`。`maximum="all"` 使用所有项计算最大值，`positive` 只考虑正权重项。缺少候选项的组将最大值设为零。

分母策略在上述最大值平移坐标中定义

$$
 a_e=\frac{q_e}{\rho(h_{t(e)})},\qquad
 \rho(h)=
 \begin{cases}
 h+\epsilon,&\text{add},\\
 \max(h,\epsilon),&\text{clamp},\\
 h,&\text{none}.
 \end{cases}
$$

默认使用 `epsilon=1e-10, epsilon_mode="clamp"`。零分母返回零。内部可进一步平移指数以避免非负偏置溢出，同时按相同比例变换偏置和 epsilon，保持上述定义。`weights` 与偏置的非负性属于调用域要求，模块直接使用提供的数值。

`detach_max=True` 停止最大值的梯度。正 epsilon 的值依赖所用平移坐标，此时停止梯度属于自动微分契约。`detach_max=False` 让最大值参与微分。来源对照需使用相同设置。

`exp_dropout=p` 在训练模式对加权指数项应用随机失活，保留项乘 $\frac{1}{1-p}$，同一项同时参与分子和分母。`p=1` 时指数项全部归零。训练时提供 `dropout_mask` 可重放广播到输入形状的保留掩码，评估模式使用全部指数项。`compute_dtype` 指定计算精度，`restore_input_dtype` 决定是否恢复输入精度。

全掩码和全删除组输出零。极端有限 logits 下，零权项的指数分支避免 `0*inf`，其超出浮点表示范围的边界导数采用有限截断。显式固定掩码可用于比较即时执行与编译后的导数。

## 注意力、深度残差与冻结组合 {#attention}

基于上述原语构建的边注意力 `EnvelopeAttentionWeights`、有特征组/无特征组多头值聚合 `AttentionValueAggregation` 与 `MultiHeadAttentionAggregation`、深度残差 `DepthAttentionResidual` 及来源冻结门控 `SourceFreezeGate` 见[边注意力与多头聚合](../nn/attention.md)。

## 底层标量归约内核 {#scalar-reductions}

底层 `segment_sum` 将 `(E,...)` 按索引累加为 `(N,...)`，保留空轴与非连续输入的梯度连接。`segment_extrema` 对不变标量通道执行 `amax` 或 `amin`，空组值显式指定，默认分别为负无穷或正无穷。对表示系数逐分量求极值一般不满足旋转等变性，因此使用该操作的标量扩展需声明偶标量或 SO(3) 标量。

## API {#api}

::: equitorch.ScatterSum
::: equitorch.ScatterSoftmax
::: equitorch.core.segment
