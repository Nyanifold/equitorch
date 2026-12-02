# 从任务构造等变计算

构造等变网络时，首先确定输入、预测对象和对称群，再选择满足这些契约的运算。图拓扑决定哪些对象相互作用，表示类型决定哪些分量可以耦合，参数化方式决定同一数学映射如何学习。本索引按这一依赖关系连接数据、原语、网络组合和下游读出。

## 预测对象决定输出契约 {#prediction}

标量预测使用平凡表示。原子贡献求和形成广延总能量，求平均对应归一化目标。读出按所预测量声明归约、标定和[物理单位](data/constants.md#units)。由能量导出力时，位置到几何、特征和读出的整条计算链保留自动微分。应力进一步依赖晶胞、周期平移、应变定义和体积归一化。对应模块与字段入口见[物理读出](nn/physical_readout.md)和[梯度输出](nn/gradient_output.md)。

向量和一般张量输出由目标表示决定。先选择输出 irreps，再使用逐表示线性和固定基变换恢复需要的物理分量。二阶对称张量可通过标量与四极矩表示重建，相关契约见[张量读出](nn/tensor_readout.md)。双轨道轴矩阵由纯代数单块基座 [OrbitalExpansion](nn/tensor_readout.md#expansion) 统一承担（在 $SO(3)/O(3)$ 下正交支持静态/动态权重、无自旋 Rank-2 / 有自旋 Rank-3 Pauli 展开与耦合 irreps 空间掩码），再由图级外壳 [OperatorBlockReadout](nn/tensor_readout.md#orbitals) 组合节点与有向 pair 两路展开、多元素轨道表与 Hermitian 约束；从群对称性看，全局轨道块在 $O(3)$ 下按 $V_i \otimes V_j$（自然宇称 $p=(-1)^l$）分解，含自旋时耦合 $0e \oplus 1e$（Pauli 基）会产生非自然宇称块，而边上的对角/pair 特征若先在局部键轴下构造，则需借助保留反射宇称的 $O(2)$ 表示再旋回 $O(3)$ 展开。[OperatorBlockReadout](nn/tensor_readout.md#orbitals) 将这些约束连接到[表示分解](primitives/irreps_product.md)及矩阵 pair 数据准备。

条件、隐藏通道和输出分量具有不同作用。目标为三个独立标量时，其表示为三个标量副本；目标为三维向量时，其分量共同携带 l=1 表示。这一决定应在选择任何线性层或非线性之前完成。

## 把表示落实为存储 {#representation}

`Irreps` 描述 degree、宇称及 multiplicity。`ChanneledIrreps` 进一步声明独立通道 C。普通布局是 `(...,dim_irreps)`，带通道布局是 `(...,dim_irreps,C)`，通道宽度由构造器独立确定。具体算子的 Shape 契约进一步限定行域，例如 SO(3) `TensorProduct` 第一输入始终为 `(N,D1,C)`，两输入共享 N，`SymmetricContraction` 使用显式通道轴。表示的副本数、特征组与通道的定义见[表示与布局](irreps/layout.md)。

全局空间运算使用 SO(3) 或 O(3) 表示。边对齐后的局部运算主要使用 SO(2) 频率及余弦、正弦分量；若局部运算同时需要保持过边轴的平面反射对称性或与 O(3) 宇称严格衔接，则采用 O(2) 实不可约表示（区分 `0e`/`0o` 与带 $J$-twist 符号的频率块，详见[O(2) / SO(2)](irreps/o2.md)）。需要将两类表示连接时，用共享旋转与限制接口（`O3ToO2` / `O2ToO3` 及其 SO(2) 视图，见[O(2) 群作用与 O(3)↔O(2) 对齐](primitives/o2_alignment.md)）声明投影范围。读入其它存储顺序时，`IrrepsOrderPlan` 和 `TransposeIrrepsLayout` 提供固定排序与副本/分量转置。欧氏向量与 l=1 系数之间使用 `FromEuc`、`ToEuc`。

多个输入的匹配由算子声明。逐副本内积要求相应输入携带同一表示，张量积要求每条路径满足表示耦合规则。通道模式、实际副本路径和外部权重轴由构造器声明。前导轴广播按具体算子契约使用，`TensorDot` 和 SO(2)/O(2) TP 分别声明相应支持。详见[线性映射](primitives/linears.md)、[张量积](primitives/tensor_product.md)、[O(2) 线性、张量积与门控](primitives/o2_ops.md)及[表示分解](primitives/irreps_product.md)。

## 从原始结构到相互作用域 {#data-and-geometry}

输入结构先建立模型全局物种顺序、图归属和标量条件，再准备边及其周期镜像。物种表决定参数表的行，条件规范决定逐图或逐节点的特征作用域。对应准备操作见[图数据、物种与条件](data/index.md)。

邻居搜索产生离散拓扑，`edge_displacements` 由当前位置、晶胞和整数平移计算浮点位移。径向基和截断使用该位移的模长，球谐或边坐标架使用其方向。由同一几何对象派生的所有输入共享有向边顺序和周期偏移。边域与完整矩阵 pair 域分别声明。若只返回轨道块，消息图之外准备 pair 和反向路由即可。若需要稠密整矩阵，再据有效轨道槽生成组装索引。用法见[图处理](data/processing.md#matrix-pairs)与[整矩阵组装](data/processing.md#qhnet-matrix-plan)。

节点、边、pair 和图输出的数量分别控制相应行域。图数显式给定时可以保存尾部空图。若运算按连续图段组织参数路由，使用 `GraphPartition` 验证计数和归属。几何更新可以沿固定拓扑重新计算，拓扑变化后重新准备相应离散计划。

## 组织局部相互作用 {#interactions}

全局消息可以把发送节点特征与边球谐耦合，距离与物种条件产生路径权重，随后按接收节点归约。`TensorProduct` 定义与图无关的带权双线性映射，[TensorProductMessage](primitives/tensor_product.md) 组合节点读取、张量积与聚合，适合方向条件化的双线性消息。选择路径时先确定哪些 irreps、multiplicity 和通道需要耦合，再确定共享或逐样本权重。

边张量状态可以跨层保留，并与同一中心的聚合环境反复耦合。[Allegro](networks/allegro.md#tensor-track) 用逐通道 uuu 张量积连接这两条输入，从各层偶标量形成累积读出。独立边状态、中心环境和最终原子能量由相应行域及归约位置连接。

局部 SO(2) 消息把同样的过程移到边坐标架。`EdgeFrame` 生成几何，`SO3ToSO2Aligned` 将全局特征限制到声明频率，局部线性、门和张量积更新系数，再用 `SO2AlignedToSO3` 旋回；若需同时保持平面反射（O(2)）等变性，可换用 `O3ToO2Aligned` / `O2AlignedToO3` 搭配 `LinearO2`、`GateO2`、`TensorProductO2` 等 [O(2) 原语](primitives/o2_ops.md)。持久 pair 特征需要在跨层一致的局部架中更新，`LocalFrameMap` 对非空、无宇称的 SO(3) 表示提供全频局部作用。完整恢复或截断回升由保留频率与逆向缩放共同决定。持久 pair 状态适合跨层保留局部关系。坐标基、roll 和矩阵格式见[边坐标架](nn/edge_frames.md)。

同一环境的高阶组合可使用逐独立通道的对称幂。`ContractionPlan` 声明次数、耦合基及输出副本的权重分段，[SymmetricContraction](primitives/irreps_product.md) 执行同一输入的对称缩并，权重提供器负责类型或连续条件选择。连续多次 SO(2) 乘积由 [SO2Polynomial](nn/interactions.md#so2-polynomial) 组合表达。中间频率是否完整保留、最终投影与路径归一化影响具体数学映射，应与实现页中的定义对应。

局部注意力从不变标量生成逐头权重，再广播至对应值通道和全部表示分量。[EquiformerV2](networks/equiformer_v2.md#attention) 将双 SO(2) 卷积、邻居 softmax 与全局前馈连接为预归一化残差，布局计划分别声明 degree、副本、头和独立通道。

包络可分别进入注意力分母和最终值缩放，端点也可由独立径向门调制后拼接或相加。[EquiformerV3](networks/equiformer_v3.md#merging) 将这些选择连接到球面乘积和独立标量分支，数据准备声明端点行序，激活生产者声明隐藏通道及额外标量宽度。

给定球谐 u1u 路径还可用 [AlignedSO3Convolution](primitives/aligned_convolution.md) 在局部 SO(2) 线性形式下执行，权重映射和可逆条件由同一声明确定。

## 非线性、统计与注意力 {#nonlinear-and-attention}

标量非线性作用于声明为不变的通道，门值再缩放等变分量。全局 O(3) 门使用偶标量，SO(3) 门使用标量表示。模长门先构造不变量，球面网格非线性则通过投影、逐点标量运算和回投影组织。选择网格时，采样、带宽、归一化及误差属于运算定义，见[非线性](primitives/activations.md)和[网格](primitives/grid.md)。

归一化先确定统计范围，再确定仿射参数。按副本、通道、degree 或全部球面分量统计得到不同映射，连续输入的低模长和零模长处还需声明导数约定。逐对应副本、对应通道的内积使用 `TensorDot`，归一化平方缩并使用 `TensorNorm`。交叉副本或交叉通道 Gram 特征还需按目标匹配关系组织输入。

注意力需要不变的打分和按接收端组织的归一化。`ScatterSoftmax` 负责分组归一化，标量权重用于缩放各表示的相应副本或通道。局部注意力与特征组竞争还应明确归一化发生在邻居、头或特征组哪个轴。局部消息和特征组的连接模板见[共享相互作用](nn/interactions.md)。残差、随机正则和前馈组合的轴契约见[标量网络](nn/scalar_networks.md)及[随机正则](nn/regularization.md)。

## 条件化与参数复用 {#parameterization}

条件可以进入标量嵌入、径向网络、仿射调制和读出。`ConditionSpec` 与 `ScalarConditionEmbedding` 将原始条件作用域连接到网络所需的标量宽度，图条件通过 batch 分派到节点。命名表选择使用 `LabelRoute`，保持数据标签和实际参数表之间的对应关系，详见[标量条件](nn/scalar_conditions.md)。

[ExpertLinear](nn/experts.md#dense) 和 ExpertSO2Linear 把同一表示映射的多组矩阵按标量系数组合。系数的图、节点或边作用域应与参数分段和数据行域匹配。低秩参数化在共享线性的参数侧表达增量，秩、缩放和共享范围独立于节点数量。显式合并会改变参数坐标，因此优化器与转换报告按合并后的参数组织。对应接口见[低秩参数](nn/low_rank.md)。

## 从隐藏特征到任务输出 {#readouts}

逐节点描述符可由独立拟合网络产生原子贡献，再按图归约。总能量、归一化能量、原子贡献和物理力的键名应在组合接口中分别声明。去噪条件将向量嵌入、噪声掩码和物理读出连接起来，掩码的节点域及输出单位随任务定义。

等变向量、对称张量及轨道矩阵读出共享表示投影与分解操作，差别来自目标表示、双轴或多轴因子、元素有效槽位和最终对称约束。选择读出时从目标量的变换律返回到所需隐藏 irreps，便可确定通道投影、张量积及固定重建的入口；对于哈密顿量等对反射宇称敏感的物理量，还需按 $O(3)$（或边对齐后按 $O(2)$）而非仅 $SO(3)/SO(2)$ 核对隐藏表示的奇偶分量是否完备。

## 验证与执行边界 {#verification}

模块构造期建立表示、路径、存储和统计计划。数据准备期解析物种、类别、图分段和离散拓扑。前向使用这些声明处理连续张量。跨模型转换同时迁移学习参数、固定数值状态和实际数据约定，来源及参数映射在[转换与验证](conversion/index.md)中说明。

复用球面网络模块时，可以先转换独立角阶/频率矩阵，再沿局部注意力、全局前馈和物理读出连接来源模型。[球面模型转换](conversion/spherical_models.md)把这些步骤与图对象、参数边界和导数回调结合，使用相同的表示与状态会话完成逐层核对。

由来源配置构造共享主干和具名头时，[多头物理模型转换](conversion/esen_models.md)进一步连接径向/局部组件、输入图准备及输出schema，按各头实际观测选择导数目标。

条件化专家和数据集读出可沿[条件主干转换](conversion/uma_models.md)选择实时或快照状态、准备路由分段并声明输出行域，再接入相应物理量及来源参数目标。

轨道矩阵模型可沿[轨道参数与连续条件转换](conversion/orbital_models.md)连接张量积权重生产者、固定轨道模板、上三角紧束缚轨道对（[DeePTB-E3](networks/deeptb_e3.md)）、完整pair域和时间/矩阵端点，以同一来源参数计划核对物理块输出。

若任务把局部等变描述符接入不变条件拟合，[描述符与性质转换](conversion/conditioned_models.md)先声明本地/镜像/力域，再把标量统计、FiLM及保守或去噪读出接到同一状态会话。连续条件和几何的可微边界随实际调用分别确定。

验证从输入、输出和损失协向量的变换律开始，再检查旋转、平移、置换及局部规范行为。误差按表示维度的二范数记录，并保存最大样本误差及对应参考范数。输入梯度、参数梯度、混合导数和 Hessian 方向作用分别声明检查范围。编译检查使用正常构造与前向入口，数据类型、设备和参数更新规则随对应模块契约执行。

选择执行方式时，固定索引的伴随归约、表示矩阵与特征的混合导数、多项式基的参数坐标需要一并考虑。[执行与自动微分](nn/execution.md)从这些共同运算解释后端适用域、精度和导数路径，[随机正则与重计算](nn/regularization.md)则说明掩码重放及检查点状态。

## 按运算定位文档 {#operation-index}

| 决策 | 入口 | 接续内容 |
|---|---|---|
| 输入和输出携带何种表示 | [SO(3)/O(3)](irreps/o3.md)、[O(2) / SO(2)](irreps/o2.md) | [通道声明](irreps/channeled.md)、[布局](irreps/layout.md) |
| 结构、物种、条件如何进入模型 | [数据](data/index.md) | [几何与图域](data/processing.md)、[字典键](data/dictionary_contracts.md) |
| 使用哪种方向和角特征 | [边坐标架](nn/edge_frames.md) | [球谐](primitives/spherical_harmonics.md)、[旋转](primitives/rotation.md) |
| 输入副本与通道如何匹配 | [线性](primitives/linears.md)、[逐角阶通道线性](primitives/linears.md#degree-channel) | [张量积](primitives/tensor_product.md)、[分解](primitives/irreps_product.md) |
| 如何控制幅度和非线性 | [归一化](primitives/normalization.md) | [门控](primitives/activations.md)、[网格](primitives/grid.md) |
| 消息与注意力如何归约 | [聚合](primitives/scatter.md) | [标量网络](nn/scalar_networks.md)、[条件](nn/scalar_conditions.md) |
| 隐藏表示如何形成物理输出 | [物理读出](nn/physical_readout.md) | [张量读出](nn/tensor_readout.md)、[导数](nn/gradient_output.md) |
| 参数如何条件化与迁移 | [低秩参数](nn/low_rank.md) | [转换与验证](conversion/index.md) |
| 执行方式如何连接输入和参数导数 | [执行与自动微分](nn/execution.md) | [随机状态与重计算](nn/regularization.md)、[几何导数](nn/edge_frames.md) |
