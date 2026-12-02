# DeepH-2 的局部注意力与轨道—自旋读出

DeepH2 从原子类型与距离建立节点、边特征，在边坐标中执行 SO(2) 混合与标量多头注意力，再恢复全局 SO(3) 状态。节点读出 onsite 块，持久边读出 offsite 块，反向周期 pair 决定矩阵的 Hermitian 约束。

结构来源为论文 [DeepH-2: Enhancing deep-learning electronic structure via an equivariant local-coordinate transformer](https://arxiv.org/abs/2401.17015v1)，采用正文 III B/III C 和图 2 的 equivariant local-coordinate transformer（ELCT）连接。局部门控、统计轴、标量 logits 和隐藏宽度在本实现中按下述配置定义。

## 节点、边与局部表示 {#representations}

hidden_irreps 是含平凡标量的无宇称 SO(3) 表示，multiplicity 可以逐阶不同。节点与边使用同一表示和规范扁平布局，形状分别为 `(N,D)`、`(E,D)`。状态跨层保存在全局坐标中，每个 ELCT 层临时旋到其边局部架执行消息和边更新。

局部表示由完整限制得到，其频率 multiplicity 为 $q_m=\sum_{l\ge m}\mu_l$，维数仍为 D。SO2Linear 在相同频率的全部副本之间混合，SO2GatedMLP 从零频特征生成标量更新和正频实门。共享原语见[局部相互作用](../nn/interactions.md#local-gates)。

hidden_irreps=None 从 `4x0+2x1+1x2` 开始，按轨道输出需要补齐 l≥3。无自旋读出最高需要两端轨道的角动量和，自旋读出还耦合整数阶1。显式隐藏表示须覆盖完整目标耦合标签，读出构造器核对可达性。

## 准备图域与周期镜像 {#inputs}

原始输入读取 pos `(N,3)`、int64 atomic_numbers `(N,)`，并可提供 batch、cell、pbc、预计算 edge_index 和 unit_shifts。prepare 调用共享 `prepare_edge_domain`，补充下列固定键。

| 字段 | 形状与规则 |
|---|---|
| batch | `(N,)` 图编号 |
| edge_index、unit_shifts | `(2,E)`、`(E,3)`，消息与持久边域 |
| pair_index、pair_shifts | 与消息边和晶格平移逐项相等 |
| pair_reverse | `(E,)`，反向周期边的位置 |

索引为 `[source,target]`，位移为

$$
 v_e=r_{target(e)}-r_{source(e)}+s_e\,cell_{b(e)}.
$$

每个 `(source,target,shift)` 具有 `(target,source,-shift)`。同一原子的非零晶格镜像是独立 offsite 项，零移位 onsite 位于节点域。元素需被 orbitals 表覆盖，方向需有限非零。位置与 cutoff 使用相同长度单位。

prepare 返回浅副本并校验持久边与 pair 的一致性。forward 在缺少 pair_reverse 时自动准备，否则消费完整准备结果。几何按当前 pos/cell 重算，离散拓扑随结构变化由准备方更新。共享校验及周期图入口见[图域准备](../data/processing.md#matrix-pairs)。

LocalFrameMap 使用 EdgeFrame 的 exact 策略，构造把边对齐 +Z 的架，保留全部频率。几何和 Wigner-D 以 FP64 计算后转回输入精度，正/逆表示矩阵在初始化及全部层之间复用。edge_roll `(E,)` 可指定各边独立的绕轴角，局部 SO(2) 操作与逆旋转共同保持物理输出的规范一致性。

## 几何初始化 {#initialization}

原子序数查表得到零阶类型嵌入。每条边拼接目标、源类型嵌入与 ExponentialBernsteinRadialBasis 距离编码，两个独立 ScalarFeedForward 分别产生边嵌入和节点邻居嵌入。

它们的输出宽度均为局部零频总 multiplicity。将这些值放入局部 m=0、其余频率置零，再逆旋转为全局边特征。节点邻居嵌入也逆旋转后按 target 求和，加入节点原始类型嵌入。由此初始化同时包含类型与方向几何信息。

## 共享节点中间量与边更新 {#elct}

每层对全局节点和边分别做 IrrepsRMSNorm。记 F_e 为全局到边局部的完整映射，u_e 为两端节点的局部门控中间特征，v_e 为归一化边的局部系数

$$
 \begin{aligned}
 u_e&=G_n[L_sF_eN_n(x_s)+L_tF_eN_n(x_t)],\\
 v_e&=F_eN_e(h_e).
 \end{aligned}
$$

u_e 同时进入节点消息和边分支。边增量在局部经过两个线性层及实门

$$
 \Delta h_e=F_e^{-1}L_{last}G_e[L_{first}v_e+L_nu_e],
 \qquad h'_e=h_e+\Delta h_e.
$$

更新后的边仍是全局 SO(3) 特征。节点/边统计和参数分别独立，预归一化在各自残差之前执行。

## 按邻居归一的多头节点消息 {#attention}

局部消息使用

$$
 m_e=G_m[u_e+L_mv_e].
$$

其全部零频系数生成 H 个 logits，每个头按相同接收节点的入边做 ScatterSoftmax。值映射使用 `ChanneledIrreps(local_irreps,H)`，得到 `(E,D,H)`。各头都具有完整局部表示，heads 声明这个附加输出轴。

$$
 \alpha_{eh}=\frac{\exp(\ell_{eh})}
 {\sum_{e':target(e')=target(e)}\exp(\ell_{e'h})},
 \qquad \widetilde m_e=\sum_h\alpha_{eh}V(m_e)_h.
$$

标量权重在每头的全部表示分量上共享，局部加权值先对头求和，再逆旋转并按 target 聚合

$$
 x'_i=x_i+\sum_{e:target(e)=i}F_e^{-1}\widetilde m_e.
$$

softmax 的稳定运算与分组规则见[聚合](../primitives/scatter.md)。头输出组合直接采用求和，后续特征恢复为 `(N,D)`。

## 全局前馈与最终统计 {#ffn}

消息残差之后，节点与边分别执行另一组前置 RMS 和全局前馈

$$
 x''=x'+\operatorname{FFN}_n[N'_n(x')],\qquad
 h''=h'+\operatorname{FFN}_e[N'_e(h')].
$$

每个 FFN 由 GlobalGatedLinear 和 PerIrrepLinear 顺序组成，标量非线性及不变门共享到对应高阶分量。堆叠 layers 次后，节点和边分别做最终 IrrepsRMSNorm，再进入独立轨道投影。

## 无自旋与自旋算子空间 {#spin}

spinful=False 使用实数两轨道因子展开。spinful=True 进一步使用整数阶算子同构

$$
 \tfrac12\otimes(\tfrac12)^*\cong0\oplus1
$$

将两端轨道表示与该整数阶因子耦合。实部和虚部由两套独立逐表示线性产生，经三因子 Factorize 恢复四个系数，按未归一化 Pauli 基构造

$$
 H_{ab}=A^0_{ab}I+A^x_{ab}\sigma_x+A^y_{ab}\sigma_y+A^z_{ab}\sigma_z.
$$

系数向量内部顺序为 y/z/x，对应 sigma_y、sigma_z、sigma_x。输出槽位按 `(orbital,spin)` 排列，每轨道连续 ↑、↓。主动空间旋转及对应自旋 U 下

$$
 H'=(D_{orb}(R)\otimes U)H(D_{orb}(R)\otimes U)^\dagger.
$$

算子共轭作用使 U 与 −U 具有相同输出变换，整数阶内部表示即可表达该读出。联合旋转与 Hermitian 条件构成本输出头的对称性契约，时间反演及反射作用由任务单独声明。具体系数及元素槽位见[自旋读出](../nn/tensor_readout.md#spin)。

## 返回字典与矩阵对称化 {#outputs}

| 返回键 | 无自旋形状 | 自旋形状 |
|---|---|---|
| onsite_blocks | `(N,O,O)` | `(N,2O,2O)` |
| offsite_blocks | `(E,O,O)` | `(E,2O,2O)` |
| orbital_mask | `(N,O)` | `(N,2O)` |
| pair_index、pair_shifts | `(2,E)`、`(E,3)` | 同一边域 |

O 为元素表的公共轨道填充宽度，行轨道属于 target、列轨道属于 source。读出先在耦合 irreps 空间对无自旋/有自旋两路施加元素掩码并展开轨道块，再将 onsite 与其共轭转置平均、offsite 与反向 pair 的共轭转置平均。不同晶格镜像各自保存为一个块。

无自旋输出与实系数 dtype 相同，自旋系数 FP32/FP64 分别生成 complex64/complex128。forward 返回只包含物理输出的新字典，隐藏状态在局部张量间传递。

```python
import torch
from equitorch.nn.models.deeph2 import DeepH2

model = DeepH2(layers=1, heads=2)
data = model.prepare({
    "pos": torch.tensor([[0.,0.,0.], [1.,.2,.3]]),
    "atomic_numbers": torch.tensor([8,1]),
})
result = model(data)
assert result["onsite_blocks"].shape == (2,5,5)
assert result["offsite_blocks"].shape == (2,5,5)

spin_model = DeepH2(layers=1, heads=2, spinful=True)
spin_result = spin_model(data)
assert spin_result["onsite_blocks"].shape == (2,10,10)
assert spin_result["onsite_blocks"].is_complex()
```

## API {#api}

::: equitorch.nn.models.deeph2.DeepH2
::: equitorch.nn.models.deeph2.blocks.ELCTBlock
