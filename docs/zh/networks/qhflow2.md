# QHFlow2 的矩阵条件与 Hamiltonian 预测

QHFlow2 将当前 Hamiltonian、时间和可选初始矩阵编码为旋转不变条件，以谱域门控 eSEN 更新节点，再组合 QHNet 的 self/pair 特征和轨道展开预测矩阵块。固定轨道模板为 def2-svp 的 `3x0+2x1+1x2`，填充维数 14，内部最高阶与最高局部频率均为 4。

来源为 [QHFlow2 原始实现](https://github.com/seongsukim-ml/QHFlow2/blob/67af4bfe499459039cd2a9b4b3cd7ff3dbc04bd5/src/models/QHFlow2_equivariant.py)，对应 QHFlow2_order_fixed 与 QHFlow2_O3。其节点主干来自 QH9SphericalBackbone，轨道头来自 QHFlow_so2_v5_1 系列组合。

## 条件网络与流状态 {#prediction}

forward(data,H) 接收每个原子的当前对角矩阵状态 H `(N,14,14)`，输出对角与完整分子 pair 的非对角矩阵预测。节点条件还包括 t、类型和配置启用的 diagonal_init_ham、diagonal_overlap。

来源 pl_module 把底层块预测与训练配置中的初始 Hamiltonian 残差、非对角尺度组合，得到采样所用的目标预测。对推进中的对角状态，其流更新为

$$
 v_t=\frac{\widehat H_\theta-H_t}{1-t},\qquad
 H_{t+\Delta t}=H_t+\Delta t\,v_t.
$$

非对角块采用最后一步目标预测。该外层目标定义、时间步与尺度由训练及采样组合声明，底层条件网络的公开输出见本页返回契约。

## 输入与两个端点语义 {#inputs}

| 字段 | 形状与消费 |
|---|---|
| pos | `(N,3)`，非周期分子位置 |
| atomic_numbers | `(N,)`，原子序数直接索引 100 行嵌入表 |
| t | `(N,)` 或 `(B,)`，时间特征 |
| diagonal_init_ham | use_block_H=True 时读取 `(N,14,14)` |
| diagonal_overlap | use_block_S=True 时读取 `(N,14,14)` |
| batch、ptr | `(N,)`、`(B+1,)`，连续非空分子段 |
| H，独立参数 | `(N,14,14)`，当前轨道矩阵条件 |

固定轨道空间由三个标量壳层、两个向量壳层和一个二阶壳层组成。记壳层副本优先坐标中的旋转矩阵为 $D_{orb}(R)=D^0(R)\oplus D^0(R)\oplus D^0(R)\oplus D^1(R)\oplus D^1(R)\oplus D^2(R)$。当前 H、启用的初始 H 和 S 使用相同双轨道轴约定

$$
 H\longmapsto D_{orb}(R)H D_{orb}(R)^{\mathsf T}.
$$

位置按笛卡尔向量旋转，时间 t 为不变量。下面的矩阵条件编码利用这一双轴作用提取标量，最终矩阵块沿同一轨道基返回。

完整原生图接口包含 edge_index、pair_index、pair_reverse 与 pair_message_index。prepare 调用共享分子图准备，再按反向端点在消息边中匹配每个 pair。返回浅副本并保留位置及条件张量的 AD 连接。轨道块输出不使用稠密矩阵组装计划。

矩阵 pair 采用 `[source,target]`，其方向为

$$
 v^{pair}=r_{pair[1]}-r_{pair[0]}.
$$

消息主干按第二端点聚合，几何使用

$$
 v^{message}=r_{edge[0]}-r_{edge[1]}.
$$

主干在同一边坐标中拼接两端特征。prepare 建立 pair_message_index，使每个 `[s,t]` 矩阵 pair 收集消息边 `[t,s]` 的逐边读出。此时消息位移与相应 pair 位移一致，矩阵行轨道属于 t、列轨道属于 s。

消息图缺省在 CPU 以 max_radius 和 max_num_neighbors 调用 torch_cluster，完整 pair 由共享 QHNet 准备函数生成。消息图必须覆盖全部分子 pair 且至少有一条边，prepare 对路由逐项校验。自动构图时，半径与邻居上限需能覆盖分子中的全部非对角原子对。显式图入口使用调用方给出的列序。

max_radius 同时用于 QHNet 头的 Bernstein 距离编码，esen_max_radius 控制主干及边读出的距离包络。位置与这些尺度使用相同单位，来源 QH9 样本采用 Å。准备与固定轨道索引见[QHNet 图域](../data/processing.md#qhnet-matrix-plan)。

## 矩阵不变量与时间编码 {#conditions}

MatrixCondition 先将壳层优先的两个轨道轴转成规范 `(m,copy)`，用 IrrepsProduct 耦合双轴。由于输入遵循上述轨道作用，耦合到总角动量零的分量只乘 $D^0(R)=1$，因此形成旋转不变量。

IrrepsRoute 选择全部 14 条零阶路径，它们来自同阶壳层对，数量为 $3^2+2^2+1^2$。实际条件定义为

$$
 z_c(H)=\sum_{a=1}^{14}W_{ca}\,q_a(H)+\sum_{l=0}^{2}b_{cl}.
$$

W 为实际 nn.Linear 矩阵，b 保存三个独立路径的偏置坐标。W 和 b 均以 `[0,1/14]` 的尺度初始化，前向直接使用这些实际参数。H、初始 H 与 S 分别使用独立 MatrixCondition。

时间编码用 $K=C/2$ 个几何间隔频率

$$
 \omega_k=\exp\!\left[-\frac{k\log 2000}{\max(1,K-1)}\right],\qquad
 e(t)=[\sin(2000t\omega),\cos(2000t\omega)].
$$

模型要求 hidden_size=C 为至少二的偶数。频率、时间转换和相位运算采用 FP32。t 的首轴长度为 N 时按逐原子时间使用，其他合法 B 长度通过 batch 分派到节点。时间的标量变换律与条件矩阵的双轴变换分别保持。

## 初始节点与谱域主干 {#backbone}

将元素嵌入、时间和各矩阵条件的 C 宽度向量相加，再加入它们拼接后的 mix_matrix 输出。系统项由每图固定零 charge/spin 编码，经 mix_csd 与 SiLU 后按 batch 展开。初始节点只在 l=0 非零，随后 EdgeDegreeEmbedding 将局部 m=0 距离系数逆旋转、按接收节点归约并加入节点。

主干节点使用 `(N,25,C)`，对应每阶 0..4 一个基础副本。边径向输入拼接 512 个 Gaussian 基及两端各 128 个类型标量，宽度为 768。节点类型宽度 C 与边标量宽度独立。

每个残差块使用

$$
 \begin{aligned}
 \widetilde x_k&=\operatorname{Norm}_1(x_k)+E_{system}^{(l=0)},\\
 u_k&=x_k+\operatorname{Edgewise}(\widetilde x_k),\\
 x_{k+1}&=u_k+\operatorname{SpectralFFN}(\operatorname{Norm}_2(u_k)).
 \end{aligned}
$$

Edgewise 组合两端读取、SO(3)→SO(2) 对齐、径向加权局部线性、实门、第二局部线性、包络、逆旋转及接收端归约。SpectralFFN 由两层逐阶线性和全局零阶生成的门构成，节点状态在全局系数基中传递。

EdgeFrame 使用 euler 策略，将主干消息位移对齐局部 +Z。每次前向每条边采样一个均匀 roll，训练和求值均采用此规则。全频局部操作和逆旋转保持物理输出的局部规范一致性。公式、矩阵格式和精度见[边坐标架](../nn/edge_frames.md)。

## 逐边读出与 QHNet 头 {#heads}

QHFlowBackbone 对最终节点调用 num_ham_gnn_layers 个独立 PairReadout，每个返回 `(E,25,C)`，各结果求和后归一化。PairReadout 使用输入球面归一化、局部双卷积和门，再旋回、归一化并执行谱域 FFN。

其第一径向输入还乘以两端 l=0 特征乘积经 fc1 生成的标量条件。fc2 持有来源协议的另一组参数坐标，实际前向路径由 PairReadout.forward 明确给出。

QHNet SelfNetLayer 与 PairNetLayer 在最终节点上形成对角及 pair 状态。两者内含 previous 残差，QHFlow2 外层还将该层结果加入已有状态，因此每支实际累加为

$$
 f_0=\Delta_0(x),\qquad f_k=2f_{k-1}+\Delta_k(x)\quad(k>0).
$$

非对角状态再与路由得到的逐边读出做内部权重 uuu 耦合，路径满足自然宇称对应的偶数角和筛选。FeatureLinear 将两支投影到瓶颈 C_b，分别得到 `(N,25*C_b)` 和 `(P,25*C_b)`。

读出由共享的 `OperatorBlockReadout(..., internal_weights=False, symmetrize="mean")` 驱动，内部两路 `OrbitalExpansion` 的外部矩阵及零阶偏置由最终节点的零阶特征产生，非对角头读取目标、源标量的拼接。它恢复 14×14 轨道块并与本身或反向 pair 的转置取平均。共享 self/pair 与展开的完整数学定义见[QHNet](qhnet.md#pairs)及[轨道展开](../nn/tensor_readout.md#expansion)。

## SO(3)、反演平均与输出 {#outputs}

SO(3) 配置返回下列新字典。

| 返回键 | 形状 |
|---|---|
| hamiltonian_diagonal_blocks | `(N,14,14)` |
| hamiltonian_non_diagonal_blocks | `(P,14,14)` |
| pair_index、pair_vectors | `(2,P)`、`(P,3)` |
| node_attr、node_attr_init | `(N,25*C)`、`(N,C)` |
| fii、fij | `(N,25*C_b)`、`(P,25*C_b)` |

node_attr 是归一化主干节点，node_attr_init 是其最终零阶切片，fii/fij 是瓶颈轨道头特征。特征均为规范分量优先布局，矩阵轴为壳层副本优先。填充块的元素有效槽位由数据或下游完整矩阵装配使用。

输出矩阵块遵循输入节声明的双轨道作用。原子置换共同重排节点、矩阵条件、pair 及各图索引，整体平移保持矩阵输出。

o3=True 以相同参数执行两元素群平均。轨道宇称为 $P=\operatorname{diag}(+1^3,-1^6,+1^5)$，定义

$$
 F_{O(3)}(r,H)=\tfrac12\left[F(r,H)+P F(-r,PHP)P\right].
$$

第二分支中的所有启用矩阵条件均施加双轴反演。该配置返回平均后的两个矩阵块、原 pair_index 和 pair_vectors。

```python
import torch
from equitorch.nn.models.qhflow2 import QHFlow2

model = QHFlow2(hidden_size=2, bottle_hidden_size=1,
                num_gnn_layers=1, num_ham_gnn_layers=1,
                use_block_H=True, use_block_S=True)
data = {
    "pos": torch.tensor([[0.,0.,0.], [.9,.2,.3], [-.2,1.,.4]]),
    "atomic_numbers": torch.tensor([8,1,1]),
    "t": torch.full((3,), .3),
    "diagonal_init_ham": torch.eye(14).repeat(3,1,1),
    "diagonal_overlap": torch.eye(14).repeat(3,1,1),
}
prepared = model.prepare(data)
output = model(prepared, torch.zeros(3,14,14))
assert output["hamiltonian_diagonal_blocks"].shape == (3,14,14)
assert output["hamiltonian_non_diagonal_blocks"].shape == (6,14,14)
```

## 来源映射与数值状态 {#conversion}

from_reference 根据实际来源配置构造模型，迁移训练模式、冻结策略及混合精度状态，再执行 convert_weights。ConversionSession 先核对结构和全部可执行映射，覆盖检查成功后提交。矩阵标量路径、线性、SO(2) 权重、QHNet TP 与轨道展开分别使用共享计划。

实际保存的 CG 常数、Gaussian 中心及指数系数属于数值状态。QHFlow2 为 TP 固定 CG 使用持久缓冲区，转换迁移来源序列化值。矩阵头和辅助参数的独立坐标一并进入报告。

convert_atomic_data 保留来源消息端点，把 full_edge_index 翻转为规范矩阵 pair，再建立 pair_message_index。convert_output 将规范中间特征恢复为来源各阶 `(copy,m)` 布局，并将 pair_index/pair_vectors 写为 full_edge_index/full_edge_distance_vec。

实际来源依赖、构造工厂、矩阵条件参数尺度及联合连续端点的正常调用见[轨道矩阵转换](../conversion/orbital_models.md)。

verify_conversion 把位置、时间、H 与启用的条件矩阵作为联合输入，对全部公开浮点输出做前向及参数梯度目标检查。输入梯度/HVP、参数梯度、混合导数与指定数量的参数 HVP 按报告声明范围验证。误差使用最大样本表示 L2，矩阵采用双轨道轴 Frobenius 范数。验证机制见[转换与验证](../conversion/index.md)。

来源运行时使用独立 fairchem-core 2.6 依赖，其路径由 EQT_QHFLOW2_FAIRCHEM_PATH 提供给来源验收脚本。QHNet 范数门在零模长处的一阶分支有定义，该点的二阶 AD 可产生 NaN。高阶验证的输入域按该实际边界声明。

## API {#api}

::: equitorch.nn.models.qhflow2.QHFlow2
::: equitorch.nn.models.qhflow2.QHFlowBackbone
::: equitorch.nn.models.qhflow2.MatrixCondition
::: equitorch.nn.models.qhflow2.blocks.time_embedding
::: equitorch.nn.models.qhflow2.blocks.PairReadout
