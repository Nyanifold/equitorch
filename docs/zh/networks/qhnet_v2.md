# QHNetV2 的全局节点与局部 pair 状态

QHNetV2 以全局 SO(3) 节点特征和绑定到有向原子对坐标架的 SO(2) 特征预测 Hamiltonian。每层依次更新节点消息、最近邻方向的节点多体特征和持久 pair 状态，最终把 pair 恢复到全局系数再做轨道读出。

结构来源为论文 [Efficient Prediction of SO(3)-Equivariant Hamiltonian Matrices via SO(2) Local Frames](https://proceedings.mlr.press/v306/yu26y.html)，局部操作及网络连接采用图 1、图 2 与正文式 (9)–(16)。本包将文献未完整规定的副本耦合、零模长和并列最近邻规则落实为下述构造配置。

## 两类表示及完整回升 {#representations}

hidden_irreps 为无宇称 SO(3) 节点表示，需包含平凡标量。pair_irreps 为 SO(2) 频率表示。两者均使用 C=1，全部宽度作为 multiplicity，字段分别为 `(N,D_node)` 和 `(P,D_pair)`。同频线性混合该频率的全部副本。

若节点各阶 multiplicity 为 $h_l$，完整限制后的局部宽度为

$$
 \mu_m^{node}=\sum_{l\ge m}h_l.
$$

持久 pair 的宽度 $q_m$ 独立声明，须正且非增。完整回升表示按

$$
 g_l=q_l-q_{l+1},\qquad q_{M+1}=0,
 \qquad \mathcal I_{pair}^{global}=\bigoplus_lg_lV_l
$$

构造，最高 pair 频率不能超过节点最高阶。节点和回升后的 pair 表示都需覆盖轨道直积所需标签，OperatorBlockReadout 在构造时核对。

默认节点 `64x0+32x1+16x2` 的维数为 240，局部表示为 `112x0+48x1+16x2`。默认 pair `128x0+64x1+32x2` 的维数为 320，回升为 `64x0+32x1+32x2`。两支有各自独立的线性权重和存储宽度。

论文 QH9 表 6 的节点宽度为 256、128、64、32、16，对应局部宽度 496、240、112、48、16。持久 pair 宽度为 1024、256、64、32、16，其完整回升宽度为 768、192、32、16、16。表中另列 hidden ffn mirreps。本构造器将 pair 两端线性的输出、门控特征与输出线性的频率宽度统一为 pair_irreps，门控标量 MLP 的隐藏宽度取 q_0。

## 消息图、矩阵 pair 与几何 {#inputs}

prepare 调用 `prepare_edge_domain`，读取 pos `(N,3)`、atomic_numbers `(N,)`，可消费 batch、cell、pbc、已有图索引和晶格平移。元素必须出现在构造器的 orbitals 表中。

| 准备字段 | 形状与含义 |
|---|---|
| batch | `(N,)`，节点图编号 |
| edge_index、unit_shifts | `(2,E)`、`(E,3)`，消息边与整数值晶格平移 |
| pair_index、pair_shifts | `(2,P)`、`(P,3)`，矩阵 pair 域及平移 |
| pair_reverse | `(P,)`，交换端点并取负平移的反向位置 |

索引为 `[source,target]`，方向为 $v=r_{target}-r_{source}+\mathrm{shift}\,cell$。默认消息域由 cutoff 控制，pair 域为每个非周期分子的全部有向非对角原子对。显式给出 pair_index 时按该域生成反向计划。prepare 使用 complete_pairs=True，要求非周期消息几何，各域的索引与移位校验见[图准备](../data/processing.md#matrix-pairs)。

prepare 返回浅副本，位置和晶胞张量保持 AD 连接。forward 在缺少 pair_reverse 时自动准备，存在时按已准备接口消费。局部架要求有限非零方向，重合原子及几何更新后的离散拓扑由数据准备方处理。

node_frame 和 pair_frame 均复用 LocalFrameMap，由 EdgeFrame 的 exact 策略构造 +Z 对齐架，以 FP64 计算几何和 Wigner-D 后转换到特征精度。全部频率保留，正/逆矩阵成对复用。节点表示与 pair 回升表示的角标签序列相同时，pair 的表示矩阵在两支共享，副本路由各自执行。细节见[边坐标架](../nn/edge_frames.md)。

## 类型与径向初始化 {#initialization}

原子序数查表生成节点零阶嵌入，其余节点分量初始为零。每个 pair 拼接目标、源原子类型嵌入，与距离 Bernstein 编码分别线性映射后相乘，再经标量 MLP 生成 pair 的 m=0 初始值。所有正频率初始为零。

距离采用 ExponentialBernsteinRadialBasis 的固定 alpha=1 配置。位置与 cutoff 的单位一致，论文 QH9 表使用 Bohr。构造器的缺省表示为小规模执行配置。

## 节点方向消息 {#messages}

记 $F_e=PD(R_e)$ 为全局到局部的映射。发送节点先经过 GlobalGatedLinear，在局部架执行 SO2Linear 和 SO2GatedMLP

$$
 u_e=\operatorname{SO2Gate}\!\left[L_{SO2}F_e\operatorname{before}(x_{source(e)})\right].
$$

端点按每个对应 SO(3) 副本对全部 m 求内积，包含零阶，形成 `(E,num_copies)` 不变量。它们与径向输入分别线性映射、逐点相乘，经 ScalarFeedForward 生成每个局部副本的实标量调制系数。SO2RealGate 将系数共享到对应余弦/正弦分量。

调制后的局部消息旋回，按 target 求和，经过另一个 GlobalGatedLinear，再更新节点

$$
 x_i'=\operatorname{IrrepsRMSNorm}
 \!\left[x_i+\operatorname{after}\sum_{e:target(e)=i}F_e^{-1}(g_e\odot u_e)\right].
$$

节点 RMS 的统计、平凡标量门及局部门接口见[归一化](../primitives/normalization.md)与[共享相互作用](../nn/interactions.md#local-gates)。

## 最近邻局部多体更新 {#many-body}

对每条入边，把接收节点的 x' 限制到该边坐标，执行 SO2Polynomial 和 SO2GatedMLP，再旋回形成候选增量。距离在 detached 张量上决定最近邻掩码，选择满足

$$
 |d_e-d_{min,i}|\le nearest\_rtol\,|d_{min,i}|
$$

的全部并列方向，绝对容差为零。候选值按该掩码作加权平均后加到节点。无入边节点的局部多体增量为零。距离选择的离散变化与固定拓扑内的几何导数分别遵循实际计算图。

SO2Polynomial 使用同一输入的 correlation 个因子，执行 correlation-1 次完整张量积，保留中间全部可达频率与副本路径，最终 SO2Linear 混合到目标频率。correlation=1 时直接执行最终线性层。每次乘积包含输入副本的全部配对。零频乘正频保留一条乘法分支，同正频耦合保留和频、零频 dot 与 cross 路径。实现和形状见[SO(2) 多体组合](../nn/interactions.md#so2-polynomial)。

不同频率的非均匀宽度和全副本配对共同决定中间规模。论文的副本配对细节通过该明确参数化表达，correlation 是本构造器的公开参数。

## pair 残差与模长归一化 {#pairs}

更新后的两个端点都旋入相同 pair 坐标，使用独立 SO2Linear 形成和，再经门及输出线性产生增量

$$
 p'=\operatorname{MagnitudeNorm}
 \!\left[p+L_{out}\operatorname{SO2Gate}(L_tF_{pair}x_t+L_sF_{pair}x_s)\right].
$$

两端矩阵相当于端点拼接后的一个 SO(2) 线性映射，偏置由目标端一侧持有。pair 状态跨层保存在同一坐标架，最终由其完整回升表示旋回全局。

SO2MagnitudeNorm 属于该网络的组合层。零频使用带符号标量 LayerNorm。对每个 m>0，沿该频率的 multiplicity 归一化平滑模长

$$
 \rho_a=\sqrt{x_{cos,a}^2+x_{sin,a}^2+\epsilon_{norm}^2},
 \qquad y_{\alpha,a}=x_{\alpha,a}\frac{\operatorname{LayerNorm}(\rho)_a}{\rho_a}.
$$

默认 epsilon_norm=1e-6，标量方差 epsilon_var=1e-5，各频率有独立仿射参数。归一化模长可以为负，乘回原向量时相应改变方向符号。零向量回写为零，实际平滑及导数遵循该公式。模块接收普通 SO2RealIrreps 的扁平特征。

## 轨道输出与局部 roll {#outputs}

OperatorBlockReadout 通过双路 `OrbitalExpansion` 独立投影最终节点与全局 pair，在耦合 irreps 空间直接完成元素轨道掩码后恢复轨道块，并执行反向块对称化。

| 返回键 | 形状与含义 |
|---|---|
| onsite_blocks | `(N,O,O)`，实对称原子块 |
| offsite_blocks | `(P,O,O)`，target 行轨道、source 列轨道 |
| orbital_mask | `(N,O)`，元素有效槽位 |
| pair_index、pair_shifts | 与输入 pair 域对应的索引和晶格平移 |

O 为元素轨道表的公共填充宽度，反向块满足转置关系。forward 返回新的物理结果字典，节点与 pair 特征在局部张量中传递。具体读出契约见[轨道矩阵](../nn/tensor_readout.md#orbitals)。

edge_roll `(E,)` 和 pair_roll `(P,)` 可以分别指定局部绕轴角。一次前向中每个持久 pair 的初始化、层更新和回升使用相同 pair 架。SO(2) 等变操作及完整回升使恢复后的物理输出满足局部规范一致性与全局 SO(3) 等变性。

```python
import torch
from equitorch.nn.models.qhnet_v2 import QHNetV2

model = QHNetV2(layers=1)
data = model.prepare({
    "pos": torch.tensor([[0.,0.,0.], [.9,.2,.3], [-.2,1.,.4]]),
    "atomic_numbers": torch.tensor([8,1,1]),
})
result = model(data)
assert result["onsite_blocks"].shape == (3,5,5)
assert result["offsite_blocks"].shape == (6,5,5)
```

## API {#api}

::: equitorch.nn.models.qhnet_v2.QHNetV2
::: equitorch.nn.models.qhnet_v2.blocks.QHNetV2Block
::: equitorch.nn.models.qhnet_v2.SO2MagnitudeNorm
