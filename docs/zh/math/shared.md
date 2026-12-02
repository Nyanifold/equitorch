# 共享网络组合

<details open markdown="1">
<summary>页内索引</summary>

[TOC]

</details>

符号与公共约定见[数学定义总览](index.md)。函数名对应具体实现的子模块，构造参数决定其实际激活、归一化及路径选择。

## equitorch.nn.attention

### AttentionValueAggregation

$$
\begin{gathered}
y_{i m h c}=g_{i h}\sum_{e:t(e)=i}\alpha_{e h}v_{e m h c}
\end{gathered}
$$

此式将边值按接收节点聚合，再乘节点域的注意力头门：i为接收节点，e为边，t(e)为接收端，h为头，c为头内通道，m为表示系数。alpha为不变注意力权重，g为不变输出门，两者在该头的全部表示分量上共享。显式特征组轴f在式中省略，各组分别使用同一规则。

[AttentionValueAggregation API](../nn/attention.md#equitorch.nn.AttentionValueAggregation)

### DepthAttentionResidual

$$
\begin{gathered}
\alpha_{ik}=\operatorname{softmax}_k(q_i^{\mathsf T}\operatorname{Norm}(s(x_i^{(k)}))),\qquad y_i=\sum_k\alpha_{ik}x_i^{(k)}
\end{gathered}
$$

k枚举可供选择的历史来源，i为节点，x_i^(k)为第k个来源在该节点的同表示特征。s提取不变标量，Norm归一化标量键，q_i是当前状态生成或直接学习的查询。softmax只沿历史来源k归一化，得到的alpha再缩放整份等变状态。

[DepthAttentionResidual API](../nn/attention.md#equitorch.nn.DepthAttentionResidual)

### EnvelopeAttentionWeights

$$
\begin{gathered}
w_e=\max(c_e,0)^2\max(s_e,0),\qquad
\alpha_{e f h}=\frac{w_e e^{z_{e f h}}}{\operatorname{softplus}(b_{f h})+\epsilon e^{m_{t(e),fh}}+\sum_{e^\prime:t(e^\prime)=t(e)}w_{e^\prime}e^{z_{e^\prime f h}}}
\end{gathered}
$$

$e$ 为边，$f$ 为特征组，$h$ 为注意力头。$c_e$ 是包络，$s_e$ 是可选来源权重，两者组成非负权重 $w_e$。$z_{efh}$ 是标量打分，$b_{fh}$ 是经 softplus 变成正偏置的原始参数。$m_{t(e),fh}$ 是相应接收组的最大有效打分，无有效项时取零。$\epsilon$ 为按最大值平移后的分母稳定常数。分母沿同一接收端 $t(e)$ 的边 $e'$ 求和，得到输出权重 $\alpha_{efh}$。

[EnvelopeAttentionWeights API](../nn/attention.md#equitorch.nn.EnvelopeAttentionWeights)

### FocusCompetition

$$
\begin{gathered}
\alpha_f=(1-\eta)\operatorname{softmax}_f\!\left(\frac{1}{T}\operatorname{logits}(\operatorname{Norm}(s_f))\right)+\frac{\eta}{F},\qquad y_f=\alpha_f x_f
\end{gathered}
$$

f枚举同一位置的F个特征组，x_f为整组特征，s_f为用于竞争的不变标量，Norm和logits分别表示标量归一化与打分映射。T是正温度，eta将按组softmax得到的权重与均匀权重 $\frac{1}{F}$ 混合。alpha_f在该组全部表示分量及通道上共享。

[FocusCompetition API](../nn/interactions.md#equitorch.nn.FocusCompetition)

### FocusEdgeAttention

$$
\begin{gathered}
z_{e f h}=\frac{q_{t(e),f,h}^{\mathsf T}k_{s(e),f,h}}{\sqrt{d_h}}+\operatorname{radial\_logits}(r_e)_{fh},\qquad y_i=L_{\rm out}\!\left(g_i\odot\sum_{e:t(e)=i}\alpha_e L_v(v_e)\right)
\end{gathered}
$$

e、f、h分别为边、特征组和头。发送端s(e)提供键k，接收端t(e)提供查询q，d_h是每头查询/键的宽度，r_e在此表示径向特征。z是点积与径向打分之和，alpha由带包络的接收组归一化产生。L_v和L_out为值及输出投影，g为节点头门。alpha和g都在该头的表示分量上共享，所得y_i位于接收节点域。

[FocusEdgeAttention API](../nn/interactions.md#equitorch.nn.FocusEdgeAttention)

### SourceFreezeGate

$$
\begin{gathered}
g_e=\prod_{f:s(f)=s(e)}[k_f b(r_f)+(1-k_f)]
\end{gathered}
$$

e为输出边，乘积中的f也枚举边，求积范围是与e具有同一发送节点s(e)的全部出边，f在这里不是特征组。r_f是距离，b是取值于[0,1]的桥接开关函数，k_f是保留掩码。k_f=0使该边贡献乘法单位元1。同一来源节点的所有出边得到相同g_e，开关零平台须满足声明的距离导数条件。

[SourceFreezeGate API](../nn/attention.md#equitorch.nn.SourceFreezeGate)

## equitorch.nn.conditioning

### AliasedScalarEmbedding

$$
\begin{gathered}
c_b=T_{\operatorname{alias}(\lambda_b)}[0]
\end{gathered}
$$

b为图编号，lambda_b是该图的来源标签，alias将标签解析到实际参数表名。T_name[0]表示读取该表唯一的一行标量向量，所得c_b为图级条件编码。别名选择属于离散数据路由。

[AliasedScalarEmbedding API](../nn/scalar_conditions.md#equitorch.nn.AliasedScalarEmbedding)

### ScalarConditionEmbedding

$$
\begin{gathered}
c_i=\operatorname{SiLU}\!\left(W\operatorname{concat}_k E_k(q_{k,i})\right)
\end{gathered}
$$

类别条件使用参数表，连续条件使用两层 SiLU 编码，图级条件按 batch 广播到节点。

i为节点，k按声明次序枚举条件，q_k,i为准备后的条件值，E_k是对应的类别查表或连续标量编码器。concat沿特征轴拼接各条件编码，W作联合投影，再经SiLU得到节点条件c_i。图级条件先按节点所属图收集到节点域。

[ScalarConditionEmbedding API](../nn/scalar_conditions.md#equitorch.nn.ScalarConditionEmbedding)

### atomic_edge_features

$$
\begin{gathered}
a_e=R_e\oplus E_s[Z_{s(e)}]\oplus E_t[Z_{t(e)}]
\end{gathered}
$$

e为边，s(e)、t(e)为两端节点，Z在这里表示模型类型表的离散索引，E_s、E_t是分别用于发送端和接收端的嵌入表。R_e是径向特征向量而非旋转矩阵，oplus表示沿标量特征轴拼接，a_e为最终逐边不变条件。

[atomic_edge_features API](../nn/scalar_conditions.md#equitorch.nn.atomic_edge_features)

## equitorch.nn.contraction

### ContractionWeights

$$
\begin{gathered}
w_{\alpha c}(z)=W_{z,\alpha c},\qquad w_{\alpha c}(a)=\sum_z a_z W_{z,\alpha c}
\end{gathered}
$$

z为模型全局元素或类型表行号，alpha表示缩并计划中的逻辑基路径坐标，c为独立通道。第一式直接查表，第二式用标量系数a_z线性混合各表行。这里a不是表示副本编号，也不要求系数非负或和为一。输出权重按同一ContractionPlan的次数、输出副本与路径分段组织。

[ContractionWeights API](../nn/interactions.md#equitorch.nn.contraction.ContractionWeights)

## equitorch.nn.readouts.denoising

### DenoisingFitting

$$
\begin{gathered}
E=\operatorname{energy}(d),\quad \mathbf f_{\rm clean}=\operatorname{clean}(h),\quad\mathbf f_{\rm selected}=(1-M)\mathbf f_{\rm clean}+M\operatorname{denoising}(h)
\end{gathered}
$$

d为逐节点不变描述符，h为等变隐特征，energy、clean和denoising分别表示能量标量头、干净向量头及去噪向量头。M为逐节点布尔噪声掩码，在两个向量预测之间选择，所有向量分量共享同一M。此处E及各向量为拟合模块的归一化输出，物理统计量恢复与图级能量归约由后续读出完成。

[DenoisingFitting API](../networks/dpa4.md#equitorch.nn.DenoisingFitting)

### ForceEmbedding

$$
\begin{gathered}
h_i=M_i\,L\!\left(s\|\mathbf F_i\|\,Y\!\left(\frac{\mathbf F_i}{\max(\|\mathbf F_i\|,\epsilon)}\right)\right)
\end{gathered}
$$

Cartesian 符号及球谐基按构造声明转换，M 为可选力掩码。

i为节点，F_i是输入笛卡尔力向量，Y把其方向映到声明的球谐表示，L在各允许角阶中线性映射通道。s控制力幅度尺度，epsilon避免方向单位化除零，M_i为可选节点力掩码，乘到该节点全部输出表示分量。球谐系数到来源笛卡尔约定的符号和基变换由构造参数确定。

[ForceEmbedding API](../networks/dpa4.md#equitorch.nn.ForceEmbedding)

### SphericalVectorHead

$$
\begin{gathered}
\mathbf v_i=s\,C_{\mathrm{Cartesian}}\,P_{l=1}L(h_i)
\end{gathered}
$$

h_i为节点隐特征，L先作逐角阶通道投影，P_l=1只选择一阶表示的三个分量。C_Cartesian将声明实基的一阶系数映到物理xyz分量，s为输出尺度，所得v_i是每个节点的笛卡尔向量。

[SphericalVectorHead API](../networks/dpa4.md#equitorch.nn.SphericalVectorHead)

## equitorch.nn.models.dpa4

### SeZMDescriptor

$$
\begin{gathered}
h^{(0)}=\operatorname{embedding}(Z,\mathbf r,c),\quad h^{(k+1)}=\operatorname{interaction}_k(h^{(k)}),\quad d=\operatorname{invariant}(h^{(K)})
\end{gathered}
$$

Z表示模型类型索引，r概括图的坐标与边几何，c为不变条件，h^(k)是经过第k个交互阶段的节点等变表示，K为交互阶段数。embedding建立初始节点状态，interaction_k连接局部消息与前馈更新，invariant概括末端残差前馈后读取零阶标量得到逐节点描述符d的过程。

[SeZMDescriptor API](../networks/dpa4.md#equitorch.nn.SeZMDescriptor)

### SeZMModel

$$
\begin{gathered}
(d,h)=\operatorname{descriptor}(\mathcal G),\quad E=\operatorname{fitting}(d,Z,c),\quad(\mathbf F,\mathcal V)=\operatorname{readout}(E,\mathcal G)
\end{gathered}
$$

G为包含类型、几何、边及条件的图数据，descriptor同时给出不变描述符d与节点隐表示h，fitting依据描述符、类型Z及条件c预测能量。E在readout之前还需遵循模型声明的原子统计量和图归约。保守分支的F与V分别为力和位力，去噪模式采用独立向量拟合及相应物理读出。

[SeZMModel API](../networks/dpa4.md#equitorch.nn.SeZMModel)

## equitorch.nn.execution

### checkpoint_call

$$
\begin{gathered}
\operatorname{Checkpoint}(f,x)=f(x),\qquad D_x\operatorname{Checkpoint}(f,x)=D_xf(x)
\end{gathered}
$$

f为需要重计算的函数，x概括其全部显式张量及元数据输入，D_x表示关于输入的导数映射。等式说明检查点改变中间值的保存和重算方式，不改变所声明的函数及导数。涉及随机操作时须按接口约定重放同一随机决策。

[checkpoint_call API](../nn/regularization.md#equitorch.nn.execution.checkpoint_call)

## equitorch.nn.experts

### ExpertCoefficientNorm

$$
\begin{gathered}
a_{bp}=\begin{cases}\operatorname{softmax}_p(z_b)+0.005,&\mathrm{softmax\_floor},\\ \dfrac{|z_{bp}|+\frac{2}{B}}{\sum_q(|z_{bq}|+\frac{2}{B})},&\mathrm{absolute\_l1}.\end{cases}
\end{gathered}
$$

B 为传入 logits 的系统数，P 为专家数。

b为系统编号，p及分母中的q为专家编号，z_bp为专家logit，a_bp为生成的混合系数。B是本次logits的系统行数，P是专家数，因此absolute_l1中的 $\frac{2}{B}$ 由系统数决定。softmax_floor在softmax后逐项加0.005，其行和为1+0.005P，区别于行和为一的absolute_l1。

[ExpertCoefficientNorm API](../nn/experts.md#equitorch.nn.ExpertCoefficientNorm)

### ExpertLinear

$$
\begin{gathered}
W_b=\sum_p a_{bp}W_p,\qquad y_n=W_{b(n)}x_n+b_0
\end{gathered}
$$

p枚举专家，b为系统，a_bp为该系统的标量混合系数，W_p为各专家矩阵，W_b为混合后的有效矩阵。n为输入行，b(n)由连续行段计划指定。b_0是与专家系数独立的共享输出偏置，不是系统编号。

[ExpertLinear API](../nn/experts.md#equitorch.nn.ExpertLinear)

### ExpertSO2Linear

$$
\begin{gathered}
W_b^{(m)}=\sum_p a_{bp}W_p^{(m)},\qquad y_n=\operatorname{SO2Linear}(x_n;W_{b(n)})
\end{gathered}
$$

m为SO(2)绝对频率，p为专家，b为系统，W_p^(m)是该专家在频率m的实或复线性权重。a_bp在表示分量上保持不变，先混合出W_b，再按行所属系统b(n)调用同一SO2Linear。正频余弦/正弦的复块结构由原语保留。

[ExpertSO2Linear API](../nn/experts.md#equitorch.nn.ExpertSO2Linear)

### SegmentPartition

$$
\begin{gathered}
\mathcal S=\{(b,s_b,t_b)\},\qquad [s_b,t_b)\subseteq[0,N),\quad\bigcup_b[s_b,t_b)=[0,N)
\end{gathered}
$$

每个三元组记录系统b及其在当前输入首轴上的半开行区间[s_b,t_b)，N为当前块的总行数。各段按声明顺序无重叠地覆盖全部行，空系统可对应空区间。s_b、t_b在此为行边界，不是图边的发送端和接收端函数。

[SegmentPartition API](../nn/experts.md#equitorch.nn.SegmentPartition)

### merge_expert_layers

$$
\begin{gathered}
W_{\rm merged}^{(k)}=\sum_pa_{b,p}W_p^{(k)}
\end{gathered}
$$

b是本次导出选定的系统，p枚举专家，k枚举模型中的专家层，a_b,p为该系统固定的一行混合系数。每层将同坐标的专家矩阵加权为一份普通有效矩阵，以在模型副本中实现该系统的求值。共享偏置等非专家状态按原层保留。

[merge_expert_layers API](../nn/experts.md#equitorch.nn.merge_expert_layers)

## equitorch.nn.feature_normalization

### IrrepsRMSNorm

$$
\begin{gathered}
v=\sum_{a,m,c}w_{amc}\widetilde x_{amc}^2,\qquad y_{amc}=\gamma_{ac}\frac{\widetilde x_{amc}}{\sqrt{v+\epsilon}}+\mathbf1_{l_a=0,\ p_a\ne-1}\beta_{ac}
\end{gathered}
$$

a为基础表示副本，m为其分量，c为独立通道。x波浪仅对合法平凡标量按配置中心化，w_amc是已包含统计尺度的固定二阶矩权重。v为每个前导位置的不变加权平方和，gamma_ac在该副本全部m上共享，beta仅加到O(3)偶标量或SO(3)标量。显式w要在每个副本和通道的m分量间一致，才能保证v不随旋转改变。

[IrrepsRMSNorm API](../nn/normalization.md#equitorch.nn.IrrepsRMSNorm)

### NormalizationPolicy

$$
\begin{gathered}
y=\operatorname{cast}_{\rm out}\!\left(\gamma\odot\operatorname{Norm}_{\epsilon,\rm compute}(x)+\beta\right)
\end{gathered}
$$

$\operatorname{Norm}_{\epsilon,\rm compute}$ 在所声明的计算精度及统计轴上用稳定常数 $\epsilon$ 归一化输入 $x$。$\gamma,\beta$ 为可选缩放与偏置，$\operatorname{cast}_{\rm out}$ 表示仿射后按策略选择输出精度，结果记为 $y$。

[NormalizationPolicy API](../nn/normalization.md#equitorch.nn.NormalizationPolicy)

### ScalarNorm

$$
\begin{gathered}
y_c=\frac{\gamma_c\,x_c}{\sqrt{\frac{1}{C}\sum_{c^\prime}x_{c^\prime}^2+\epsilon}}
\end{gathered}
$$

c、c′枚举同一位置的C个不变标量通道，通道平方的平均值给出RMS的二阶矩。epsilon位于平方根内部，gamma_c是逐通道缩放。本式不减均值，也没有平移偏置，其他前导轴分别计算统计量。

[ScalarNorm API](../nn/normalization.md#equitorch.nn.ScalarNorm)

### SphericalNorm

$$
\begin{gathered}
\widetilde x^{(l)}=x^{(l)}-\mathbf1_{l=0}\mu,\quad v=\sum_{l,m,c}a_{lm}(\widetilde x^{(l)}_{mc})^2,\quad y^{(l)}=\gamma_l\widetilde x^{(l)}(v+\epsilon)^{-\frac{1}{2}}+\mathbf1_{l=0}\beta
\end{gathered}
$$

$l$ 为来源角阶，$m$ 为其保留分量，$c$ 为通道。$\mu$ 是按配置计算的零阶均值，$a_{lm}$ 是已纳入通道平均及统计范围归约尺度的有效权重，默认通道平均包含 $\frac{1}{C}$，其中 $C$ 为通道数。$v$ 是所选范围内的二阶矩，$\epsilon$ 为稳定常数，$\gamma_l$ 可逐通道取值，$\beta$ 只用于零阶。标量 LayerNorm 分支有独立统计。截断布局的统计按局部 SO(2) 作用解释，完整 SO(3) 需要保留各阶全部分量。

[SphericalNorm API](../nn/normalization.md#equitorch.nn.SphericalNorm)

## equitorch.nn.ffn

### EquivariantFeedForward

$$
\begin{gathered}
y=L_{\rm out}\!\left(\mathcal A(L_{\rm in}(x))\right)
\end{gathered}
$$

L_in和L_out是前后两次逐表示通道映射，A为声明的等变激活或函数空间非线性组合。输入x和输出y位于同一采样域，表示分量的变换由各子模块保持。该式给出前馈分支本身，外部残差相加由交互块组织。

[EquivariantFeedForward API](../nn/interactions.md#equitorch.nn.EquivariantFeedForward)

### FocusSphericalGate

$$
\begin{gathered}
y^{(0)}_{fc}=\phi(x^{(0)}_{fc}),\qquad y^{(l)}_{mfc}=x^{(l)}_{mfc}\sigma(W_{lfc}x^{(0)}_f+b_{lfc})
\end{gathered}
$$

外部门分支存在时，标量输出为原始标量乘以外部分支的激活值，门也由该分支生成。

f为独立特征组，c为通道，l为角动量，m为该阶保留分量。x_f^(0)是该组的不变标量向量。W_lfc是一行从标量通道生成门的权重，b_lfc为其偏置，sigma门在同一组、阶和通道的全部m上共享，phi只激活零阶。独立门源存在时，用其零阶切片生成门，并按正文所述改变标量乘积分支。

[FocusSphericalGate API](../networks/dpa4.md#equitorch.nn.FocusSphericalGate)

## equitorch.nn.readouts.fitting

### ScalarFiLM

$$
\begin{gathered}
(a,b)=\operatorname{projector}_{t}(c),\qquad y=x\odot[1+e^{s_t}\tanh(a)]+e^{b_t}\tanh(b)
\end{gathered}
$$

c 是条件编码，t 指定 FiLM 目标，s_t、b_t 是目标各自的对数强度。

c为共享条件编码，t是被调制目标的编号而非时间变量，projector_t将条件分成通道缩放信号a和平移信号b。s_t、b_t是该目标两种强度的对数参数，分别经指数保证强度为正。b_t不同于条件投影得到的b。调制逐标量通道作用，输出y保持目标x的形状。

[ScalarFiLM API](../nn/scalar_conditions.md#equitorch.nn.ScalarFiLM)

### ScalarFittingNetwork

$$
\begin{gathered}
h_0=\operatorname{film}_0(d,c)\oplus a,\qquad h_{k+1}=\operatorname{film}_{k+1}(\operatorname{layer}_k(h_k),c),\qquad y=\operatorname{output}(h_K)
\end{gathered}
$$

d为输入描述符部分，a为紧随其后的辅助标量列，c为共享条件，oplus表示特征拼接。k枚举隐藏单元，h_k为其标量状态，film_k在对应入口或隐藏层施加条件调制，未配置时是恒等映射。经过K个隐藏单元后，output将h_K投影到所需性质通道。

[ScalarFittingNetwork API](../nn/scalar_conditions.md#equitorch.nn.ScalarFittingNetwork)

### ScalarGatedLayer

$$
\begin{gathered}
(v,g)=Wx+b,\qquad y=v\odot\phi(g)
\end{gathered}
$$

标量线性映射Wx+b一次生成等宽的值分支v和门分支g，phi是仅用于g的声明激活。odot表示相同输出通道间的逐元素乘法，因两分支均为不变标量，乘积仍可作为不变拟合特征。

[ScalarGatedLayer API](../nn/scalar_conditions.md#equitorch.nn.ScalarGatedLayer)

### ScalarPropertyFitting

$$
\begin{gathered}
\widetilde d_i=d_i\oplus a_i,\\
\widetilde d_i^{0}=0\oplus a_i,\\
y_i=m_{z_i}[F_{z_i}(\widetilde d_i,c)-v_{z_i}F_{z_i}(\widetilde d_i^0,c)+b_{z_i}],\\
h_i=H_{z_i}(\widetilde d_i,c)
\end{gathered}
$$

a_i 收集帧、原子和条件辅助输入，帧/原子输入按声明统计量归一化。F/H 分别为输出及隐藏特征，v 控制真空描述符基线扣除，m 为类型保留掩码。该层返回逐节点标量与隐藏特征。

i为节点，z_i为模型类型，F_z和H_z分别表示该类型路由到的性质输出与隐藏特征，b_z为原子偏移，m_z为输出保留掩码。d波浪^0只把描述符d_i清零，仍保留辅助输入a_i及条件c，以构造由开关v_z控制的真空基线。y_i是逐节点性质，h_i是另外返回的隐藏特征，隐藏特征不因输出掩码自动清零。

[ScalarPropertyFitting API](../nn/scalar_conditions.md#equitorch.nn.ScalarPropertyFitting)

## equitorch.nn.gating

### GlobalGatedLinear

$$
\begin{gathered}
(s,g,v)=\operatorname{Linear}(x),\qquad y=\phi(s)\oplus[\sigma(g)\odot v]
\end{gathered}
$$

Linear是对输入SO(3)表示的逐阶线性投影，其输出分别组织成实际标量s、额外不变标量门g及高阶值v。phi激活标量分支，sigma(g)在各高阶副本的全部表示分量上共享，oplus将标量输出与门控高阶输出按声明表示重新组合。

[GlobalGatedLinear API](../nn/gating.md#equitorch.nn.gating.GlobalGatedLinear)

### IrrepsGatedActivation

$$
\begin{gathered}
y=\bigoplus_{a:l_a=0}\phi_a(x_a)\ \oplus\ \bigoplus_{a:l_a>0}\phi_g(g_a)x_a
\end{gathered}
$$

a枚举基础表示副本，l_a为其角动量，x_a为该副本的值，g_a为每个高阶副本配备的独立不变门。phi_a处理零阶标量，phi_g处理门。O(3)奇标量使用的phi_a还须与输出声明的宇称相容。oplus表示按输出irreps重组，不能用它省略输入中实际门槽的布局要求。

[IrrepsGatedActivation API](../nn/gating.md#equitorch.nn.IrrepsGatedActivation)

### SphericalGate

$$
\begin{gathered}
y^{(0)}=\phi_0(x^{(0)}),\qquad y^{(l)}_{mc}=x^{(l)}_{mc}\phi_g(g_{lc})\quad(l>0)
\end{gathered}
$$

上标l为来源角动量，m枚举该阶保留分量，c为独立通道。g_lc是提供给l>0的独立标量门源。phi_0只激活全局零阶，phi_g(g_lc)在相同l、c的全部保留m上共享。完整系数按SO(3)解释，截断系数按局部SO(2)合同解释。

[SphericalGate API](../nn/gating.md#equitorch.nn.SphericalGate)

### SO2GatedMLP

$$
\begin{gathered}
y^{(0)}=\operatorname{MLP}_0(x^{(0)}),\qquad y^{(m)}=\sigma(\operatorname{MLP}_{g,m}(x^{(0)}))\,x^{(m)}
\end{gathered}
$$

m为SO(2)绝对频率，x^(0)包含局部零频不变量，x^(m)为正频的余弦/正弦表示副本。MLP_0更新标量，MLP_g,m从同一零频标量生成不变门，并通过sigma后同时缩放一对正频分量。零频不变量只针对所声明局部轴的SO(2)作用，不自动是全局旋转不变量。

[SO2GatedMLP API](../nn/interactions.md#equitorch.nn.gating.SO2GatedMLP)

### IrrepsNormGate

$$
\begin{gathered}
n_{ac}=\sqrt{\sum_m x_{amc}^2},\quad g=\operatorname{fc}(x^{(0)}\oplus n^{(l>0)}),\quad y=g^{(0)}\oplus(g^{(l>0)}\odot x^{(l>0)})
\end{gathered}
$$

a为基础副本，m为表示分量，c为通道，n_ac是沿该副本全部m计算的模长。fc把原始平凡标量x^(0)与高阶模长拼接成不变量，输出一部分直接更新标量，另一部分逐副本缩放原高阶值。同一副本的全部m共享门，零模长处的导数按实际ReLU和开方分支约定处理。

[IrrepsNormGate API](../networks/qhnet.md#equitorch.nn.gating.IrrepsNormGate)

## equitorch.nn.geometry

### EdgeFrame

$$
\begin{gathered}
\widehat{\mathbf e}_{\parallel}=\frac{\mathbf r}{\|\mathbf r\|},\qquad \mathcal D=\bigoplus_l D^l(R(\mathbf r))
\end{gathered}
$$

R 由声明的随机、掩码或平滑坐标架策略生成，绕轴自由度与实际系数基遵循该策略。

r为边位移，e_parallel帽是理想的单位轴方向，R(r)是由声明策略选择的全局至局部坐标架。D^l为该架在l阶实表示中的作用，D花体将各声明角阶的表示块组织到特征变换中，副本和通道共享其块矩阵。平滑范数、掩码与绕轴规范自由度属于坐标架策略，理想方向式不能替代这些实际分支的定义。

[EdgeFrame API](../nn/edge_frames.md#equitorch.nn.EdgeFrame)

### random_edge_frame

$$
\begin{gathered}
RR^{\mathsf T}=I,\quad\det R=1,\qquad R\widehat{\mathbf a}=\widehat{\mathbf y}
\end{gathered}
$$

a 为掩码后的单位方向，关闭 rotation_mask 时等于原始单位方向。
坐标架绕轴方向按声明随机策略选取。

R为物理笛卡尔坐标中的3×3主动正旋转，正交性与detR=1保证它属于SO(3)。a帽为掩码策略处理后的单位方向，y帽为该策略指定的局部目标轴。绕a的剩余转角通过随机策略选择，与表示中的磁量子数m无关。

[random_edge_frame API](../nn/edge_frames.md#equitorch.nn.geometry.random_edge_frame)

### smooth_edge_quaternion

$$
\begin{gathered}
q_+=\operatorname{norm}(1+z,y,-x,0),\quad q_-=\operatorname{norm}(-x,0,1-z,y),\\q=\operatorname{nlerp}(q_-,q_+,w(\frac{1}{2}(z+1)))
\end{gathered}
$$

(x,y,z) 是采用 epsilon 平滑范数的边方向，w 为 C∞ 开关，random_roll=True 时再左乘局部 Z 轴随机转动四元数。

x、y、z为经epsilon平滑范数处理的边方向分量，q_+和q_-按(w,x,y,z)顺序表示两个图册中的候选四元数。norm表示该策略的四元数归一化，nlerp表示归一化线性插值，w是作用于 $\frac{1}{2}(z+1)$ 的平滑开关函数。该混合确定边局部架，额外random_roll再沿局部Z轴加入随机规范转角。

[smooth_edge_quaternion API](../nn/edge_frames.md#equitorch.nn.geometry.smooth_edge_quaternion)

## equitorch.nn.readouts.gradient

### ForceStressOutput

$$
\begin{gathered}
\mathbf F_i=-\frac{\partial E}{\partial\mathbf r_i},\qquad\mathcal V=-\frac{\partial E}{\partial\epsilon},\qquad\sigma=-\frac{\mathcal V}{V}
\end{gathered}
$$

E为模型的标量能量和，r_i为节点位置，epsilon在此是施加到位置与晶胞上的应变张量，而非数值稳定常数。F为位置负梯度，V花体为应变负梯度位力，V为正物理晶胞体积|det(cell)|，因此sigma采用负位力除体积的符号约定。位置/应变式对应相应导数分支，预计算边向量的来源输出使用其单独声明的edge_forces约定。

[ForceStressOutput API](../nn/physical_readout.md#equitorch.nn.readouts.gradient.ForceStressOutput)

### GradientOutput

$$
\begin{gathered}
g_k=-\frac{\partial\sum s}{\partial x_k}
\end{gathered}
$$

s是字典中预先计算的可微目标张量，求和覆盖其全部元素。k标识待求导字段，x_k可以具有任意声明形状。g_k为该字段的负梯度并与其同形，字段须在产生目标时已连接自动微分图，不能由读出时才设置requires_grad追溯补图。

[GradientOutput API](../nn/gradient_output.md#equitorch.GradientOutput)

## equitorch.nn.linears

### DegreeChannelLinear

$$
\begin{gathered}
y^{(l)}_{mfo}=\sum_iW^{(l)}_{foi}x^{(l)}_{mfi}+\mathbf1_{l=0}b_{fo}
\end{gathered}
$$

l、m为来源角阶及其保留分量，f为特征组，i和o在这里分别是输入和输出通道编号，不是节点编号。W^(l)_foi可逐组独立或按配置在组间共享，同阶全部m及基础副本使用同一通道矩阵。偏置b_fo只作用于l=0。坐标架槽如被合入通道轴，其展开与还原由调用布局声明。

[DegreeChannelLinear API](../nn/linears.md#equitorch.nn.linears.DegreeChannelLinear)

### SphericalChannelLinear

$$
y^{(l)}_{mo}=\sum_i W^{(l)}_{oi}x^{(l)}_{mi}+\mathbf1_{l=0}b_o.
$$

$x,y$ 是完整单副本球面输入和输出。$l,m$ 是角阶与分量，$i,o$ 枚举输入、输出通道。$W^{(l)}$ 是该阶共享矩阵，$b_o$ 是可选零阶偏置，指标函数 $\mathbf1_{l=0}$ 控制其写入位置。

[SphericalChannelLinear API](../nn/linears.md#equitorch.nn.linears.SphericalChannelLinear)

## equitorch.nn.graph_model

### GraphModel

$$
\begin{gathered}
\operatorname{output}=\operatorname{model}(\{(k,\mathcal D[k]):k\in\mathcal K_{\rm input}\cap\operatorname{keys}(\mathcal D)\})
\end{gathered}
$$

$\mathcal D$ 是输入字段字典，$k$ 是字段名，$\mathcal K_{\rm input}$ 是白名单，$\operatorname{keys}(\mathcal D)$ 是实际存在的键。先取两者的交集构造工作字典，再交给内部模型。

[GraphModel API](../networks/nequip.md#equitorch.nn.graph_model.GraphModel)

### SequentialGraphNetwork

$$
\begin{gathered}
\mathcal D_K=f_K\circ\cdots\circ f_1(\mathcal D_0)
\end{gathered}
$$

D_0为初始图字典，f_1至f_K为按注册顺序执行的图模块，K是模块数。复合从最右侧f_1开始，每个模块返回的工作字典成为下一模块输入，新增字段、覆盖行为和表示由相应子模块约定。

[SequentialGraphNetwork API](../networks/nequip.md#equitorch.nn.graph_model.SequentialGraphNetwork)

## equitorch.nn.grid

### FocusFrameProjection

$$
\begin{gathered}
f_{g f c}=\sum_jA_{gj}x_{jfc},\qquad x_{jfc}^{\prime}=\sum_gB_{jg}f_{gfc}
\end{gathered}
$$

特征组、通道及坐标架索引按布局声明展开和还原，矩阵 A/B 为共享网格合成/分析。

j为按布局展开后的系数与坐标架坐标，g为网格采样坐标，f为独立特征组，c为通道。左侧f_gfc中的字母f同时是采样场名称，不表示再对特征组求和。A和B分别为固定合成、分析矩阵，只对j或g收缩，特征组及通道始终独立保留。网格轴可包含函数副本，坐标架槽在投影前后按布局展开及还原。

[FocusFrameProjection API](../nn/grid.md#equitorch.nn.grid.FocusFrameProjection)

### GatedSphericalGridActivation

$$
\begin{gathered}
u=B[(Ax_A)\odot(Ax_B)],\qquad y=\operatorname{Gate}(u,\sigma(g))+\operatorname{Lift}_0[\operatorname{SiLU}(s_A)\odot s_B]
\end{gathered}
$$

输入值通道分为 x_A、x_B，独立标量分为 s_A、s_B、g，标量增量仅加到 l=0。

A、B分别为合成和分析矩阵，x_A、x_B是值输入沿通道均分的两半，u是两采样场逐点相乘后回投影的系数。独立标量输入分为s_A、s_B及门源g，前两者形成SwiGLU标量增量，sigma(g)以不变门调制u。Lift_0只把标量增量写入l=0，其余阶保持该网格乘积的门控输出。

[GatedSphericalGridActivation API](../nn/grid.md#equitorch.nn.grid.GatedSphericalGridActivation)

### SphericalGridActivation

$$
\begin{gathered}
y=B\,\phi(Ax)
\end{gathered}
$$

x为球面系数，A把它合成为采样场，phi是各网格点共享的标量通道函数，B将处理后的场分析回保留系数。输入输出通道可由phi改变，图或特征组等前导轴独立处理。若启用独立标量分支，还需按scalar_mode对零阶段替换或相加。有限网格的非多项式phi一般带有求积与混叠误差。

[SphericalGridActivation API](../nn/grid.md#equitorch.nn.SphericalGridActivation)

## equitorch.nn.grid_network

### PolynomialGridNetwork

$$
\begin{gathered}
p=s(x_A)\oplus s(x_B),\\
u,v=\operatorname{branches}(x_A,x_B),\\
z=L_{\rm out}B[(Au)\odot(Av)],\\
y=\mathcal R\!\left(\operatorname{Gate}(z,\sigma(W_gp))+\operatorname{Lift}_0\phi(p)\right)
\end{gathered}
$$

self 模式将输入分成 x_A、x_B 两半，cross 模式采用 query/context。product 直接使用两分支，mlp/self 的两个投影均消费拼接输入。branch 以 softmax 对网格乘积分支求和。R 表示声明的坐标架缩并与残差缩放。

s提取各操作数的l=0、k=0标量，p为两份标量的拼接，branches生成需要相乘的系数u、v。A与B是固定合成和分析，L_out为乘积后的通道投影，W_g p产生不变门，phi(p)给出加入零阶段的标量分支。R花体表示可选坐标架缩并及输出残差尺度。特征组F和独立通道C不属于求积坐标。

[PolynomialGridNetwork API](../nn/grid.md#equitorch.nn.PolynomialGridNetwork)

## equitorch.nn.readouts.hamiltonian

### OrbitalExpansion

$$
\begin{gathered}
z^{L,\alpha}_M=\left(\sum_c W^{L}_{\alpha c} x^{L,c}_M + \mathbf{1}_{L=0,\,p\ne -1} b_\alpha\right) M^{\mathrm{irrep}}_{L,\alpha},\\
H_{\mu\nu}=\sum_{L,M,\alpha}C^{LM\alpha}_{\mu\nu}z^{L,\alpha}_M \quad(\text{无自旋}),\qquad
T_{\mu\nu q}=\sum_{L,M,\alpha}C^{LM\alpha}_{\mu\nu q}(z_{\mathrm{re}}^{L,\alpha}{}_M + i\,z_{\mathrm{im}}^{L,\alpha}{}_M),\quad
H_{\mu s,\nu s'}=\sum_{q=0}^3 T_{\mu\nu q}(\sigma_q)_{ss'} \quad(\text{有自旋})
\end{gathered}
$$

$L$ 为耦合后的角动量，$M$ 为其磁分量，$c$ 为同阶输入特征坐标，$\alpha$ 为输出轨道耦合副本；$W$（静态内部权重或外部动态权重）与真标量偏置（$SO(3)$ 为 `0`、$O(3)$ 为 `0e`）先在耦合空间生成系数，并直接乘以按壳层对派生的耦合掩码 $M^{\mathrm{irrep}}_{L,\alpha} = M_L(s_L(\alpha)) \wedge M_R(s_R(\alpha))$。无自旋为二因子 $(\mathcal O_L, \mathcal O_R)$ 逆 CG 展开；有自旋为三因子 $(\mathcal O_L, \mathcal O_R, \mathcal S)$ 实/虚双支展开（$SO(3)$ 取 `1x0+1x1`，$O(3)$ 取 `1x0e+1x1e`）并按 Pauli 基 $(I, \sigma_y, \sigma_z, \sigma_x)$ 收缩。

[OrbitalExpansion API](../nn/tensor_readout.md#equitorch.nn.readouts.hamiltonian.OrbitalExpansion)

## equitorch.nn.readouts.operator_readout

### OperatorBlockReadout

$$
\begin{gathered}
\widetilde H_{ii}=\operatorname{Expand}_{\mathrm{onsite}}(h_i;\, M^{\mathrm{irrep}}_{Z_i,Z_i}),\qquad
\widetilde H_{e}=\operatorname{Expand}_{\mathrm{offsite}}(p_e;\, M^{\mathrm{irrep}}_{Z_{\mathrm{dst}(e)},Z_{\mathrm{src}(e)}}),\\
H_{ii}=s\,(\widetilde H_{ii}+\widetilde H_{ii}^\dagger),\qquad
H_{e}=s\,(\widetilde H_{e}+\widetilde H_{\mathrm{rev}(e)}^\dagger)
\end{gathered}
$$

组合节点（`onsite`）与有向 pair（`offsite`）两路 `OrbitalExpansion`，多元素字典 `orbitals` 按规范 `(l, p)` 取最大 multiplicity 构造公共轨道槽与壳层掩码并在耦合 irreps 空间执行屏蔽，亦支持单一公共 `Irreps` 无掩码模式；最后按 `symmetrize`（`"mean"` 取 $s=\tfrac12$、`"sum"` 取 $s=1$、`None` 不对称化）施加图级 Hermitian 约束。

[OperatorBlockReadout API](../nn/tensor_readout.md#equitorch.nn.OperatorBlockReadout)

## equitorch.nn.initial_embedding

### ChargeSpinCondition

$$
\begin{gathered}
c_b=\operatorname{mixing}\!\left(E_q(q_b)\oplus E_s(s_b)\right)
\end{gathered}
$$

b为图编号，q_b与s_b分别是数据准备后从零编号的电荷类别和自旋类别，不直接是连续物理电荷/自旋值。E_q、E_s为两张嵌入表，oplus拼接其标量向量，mixing再生成图级条件c_b。广播到节点由后续组合负责。

[ChargeSpinCondition API](../networks/dpa4.md#equitorch.nn.ChargeSpinCondition)

### EnvironmentSeed

边位移为 $\boldsymbol v_e\in\mathbb R^3$，包络为 $c_e$，平滑距离为 $r_e=\sqrt{\|\boldsymbol v_e\|^2+\epsilon^2}$。径向特征和两端模型类型产生不变滤波器 $f_e\in\mathbb R^S$，S 为 `embed_dim`。由一个标量和三个向量分量组成的环境为 $u_e\in\mathbb R^4$。$s_e$ 是来源标量权重，$\eta_i$ 是传入的 inverse_degree。

$$
 u_e=c_e\begin{pmatrix}\frac{1}{r_e}\\\frac{\boldsymbol v_e}{r_e^2}\end{pmatrix},\qquad
 A_i=\eta_i\sum_{e:t(e)=i}s_e\,u_e f_e^{\mathsf T}\in\mathbb R^{4\times S}.
$$

$e$ 为边，$i$ 为接收节点。$u_e$ 合并一个径向标量和三个方向分量，$f_e$ 是径向滤波器，$s_e$ 是来源权重，$\eta_i$ 是节点归一化系数。外积 $u_e f_e^{\mathsf T}$ 沿入边累加得到环境矩阵 $A_i$。

令 a 为 `axis_dim`，$0<a<S$，从滤波器轴保留前 $a$ 列，计算 $G_i\in\mathbb R^{S\times a}$ 及输出调制特征

$$
 G_i=A_i^{\mathsf T}A_i[:,0:a],\qquad
 h_i=\operatorname{projection}(\operatorname{vec}G_i).
$$

旋转只在环境的向量三分量上作用，即 $A_i'=\operatorname{diag}(1,R)A_i$。该左乘矩阵正交，因此在 $G_i$ 的内积中抵消。滤波器列的截取保留这一不变性，输出可作为 SeZM 的标量 FiLM 调制特征，接口见[初始化组合](../networks/dpa4.md#geometry)。

G_i的两个指标均属于滤波器列：若j遍历S列、k遍历前a列，则G_i,jk是A_i对应两列在一个标量加三个向量分量上的内积。vec按声明顺序把S×a矩阵展平，projection据此生成节点不变调制通道。a在这里是axis_dim，不是原子编号或表示副本。

[EnvironmentSeed API](../networks/dpa4.md#equitorch.nn.EnvironmentSeed)

### GeometricSeed

$$
\begin{gathered}
h^{(l)}_{i m c}=d_i^{-1}\sum_{e:t(e)=i}w_e R_{e l c}Y^l_m(\widehat{\mathbf r}_e),\quad l>0,\qquad h_i^{(0)}=0
\end{gathered}
$$

i为节点，e为指向该节点的边，l和m为输出角阶及分量，c为独立通道。R_elc在这里是径向系数，不是旋转矩阵。Y概括调用方提供的方向提升系数，实际接口读取zonal，其球谐归一化或逆Wigner列尺度由输入生成方确定。w_e为可选不变来源权重，d_i^(-1)概括传入inverse_degree，零阶被显式置零以只补充方向特征。

[GeometricSeed API](../networks/dpa4.md#equitorch.nn.GeometricSeed)

### lift_zonal

令 $a$ 为各局部副本的零频系数，$Z_0$ 将其填入局部 `m_block` 的零频槽，$P^{\mathsf T}$ 将保留系数补零至完整空间。传入的逆向算子记为 $A_{\rm supplied}$，则

$$
\begin{gathered}
x_{\rm global}=A_{\rm supplied}P^{\mathsf T}Z_0a
\end{gathered}
$$

算子直接使用当前提供的矩阵。逆向缩放或边包络可以已包含在该矩阵中，`full` 格式也允许完整特征空间矩阵。其布局、尺度和导数由矩阵生成方与[对齐接口](../primitives/o2_alignment.md#aligned)共同确定。

a收集每个来源基础副本、每个通道的局部零频振幅，Z_0是填充这些零频槽的固定嵌入，不是原子序数。P^T补齐被省略的表示分量，A_supplied把局部系数作用回完整全局空间。独立通道共享同一几何矩阵。该式是给定逆向矩阵下的提升，不能据此恢复被截断而未输入的非零频信息。

[lift_zonal API](../primitives/o2_alignment.md#equitorch.nn.lift_zonal)

## equitorch.nn.interaction

### SphericalInteraction

$$
\begin{gathered}
h_0=x+\operatorname{message}(x),\qquad h_{k+1}=h_k+\operatorname{ffn}_k(h_k)
\end{gathered}
$$

此式为无 depth-attention 配置。启用深度注意力时，每个单元先用 DepthAttentionResidual 汇总声明的历史集合，再执行对应 message/ffn，历史状态按 unit 或 block 策略更新。

x为进入交互块的节点状态，message为消息更新分支，h_0是第一次残差相加后的状态。k枚举后续前馈单元，ffn_k在与h_k相同的表示空间产生增量。所写逐次相加形式对应关闭深度注意力的配置。深度注意力开启后，历史来源的权重和更新范围另由unit或block策略声明。

[SphericalInteraction API](../networks/dpa4.md#equitorch.nn.SphericalInteraction)

## equitorch.nn.local_frames

### LocalFrameMap

$$
\begin{gathered}
x_{\rm local}=P D(R)x,\qquad x_{\rm global}=D(R)^{-1}P^{\mathsf T}x_{\rm local}
\end{gathered}
$$

R由边方向建立精确对齐到局部+Z的坐标架，D(R)为完整SO(3)表示作用，P将全局角阶主序系数改为局部SO(2)频率块序。该接口保留全部频率，因此P是布局置换而非丢弃频率的截断投影，P^T为逆置换。逆方向先恢复系数次序，再用D(R)^(-1)回到全局，副本及通道共享几何作用。

[LocalFrameMap API](../nn/edge_frames.md#equitorch.nn.LocalFrameMap)

## equitorch.nn.low_rank

### LowRankWeight

$$
\begin{gathered}
W_{\rm eff}=W_{\rm base}+sBA,\qquad A\in\mathbb R^{r\times I},\quad B\in\mathbb R^{O\times r}
\end{gathered}
$$

I、O为矩阵输入和展开后的输出宽度，r为低秩因子宽度，A为r×I的输入基，B为O×r的输出系数。s是缩并后的固定乘数，W_base为独立基础矩阵，W_eff为实际交给原线性层的有效矩阵。显式组轴可并入O并共享A，batch_shape则声明各自独立的因子批次。

[LowRankWeight API](../nn/low_rank.md#equitorch.nn.LowRankWeight)

### merge_low_rank

$$
\begin{gathered}
W_{\rm merged}\leftarrow W_0+sBA
\end{gathered}
$$

W_0为当前基础矩阵，A、B为注册的低秩因子，s为该增量的声明尺度。箭头表示把当前有效值W_0+sBA落实为合并权重，合并前后的前向映射在相同有效参数值下对应，原有偏置不属于此增量。

[merge_low_rank API](../nn/low_rank.md#equitorch.nn.merge_low_rank)

### parametrize_low_rank

$$
\begin{gathered}
W=W_0+sBA
\end{gathered}
$$

W_0是被参数化层的原始矩阵，A、B为新增的输入基与输出系数，s为增量乘数。等式描述参数访问时得到的有效权重W。原线性算子继续消费W，基础矩阵与低秩因子保留各自的参数坐标。

[parametrize_low_rank API](../nn/low_rank.md#equitorch.nn.parametrize_low_rank)

## equitorch.nn.message_passing

### TensorProductMessage

$$
\begin{gathered}
m_e=\operatorname{TP}_{u1u}(x_{s(e)},Y_e;w_e),\qquad y_i=\operatorname{ScatterSum}_{t(e)=i}(m_e)
\end{gathered}
$$

TP 路径、副本连接及聚合归一化均由构造声明，边属性保持单独的共享通道。

e为边，s(e)和t(e)分别是发送端与接收端，x为节点特征，Y_e为单通道边表示，w_e为按副本路径及通道排列的不变权重。TP_u1u将边表示在节点通道间共享，m_e仍在边域，随后ScatterSum把它归约到接收节点y_i。包络或source缩放及度归一化按聚合构造声明，不由CG耦合规则决定。

[TensorProductMessage API](../nn/interactions.md#equitorch.nn.TensorProductMessage)

## equitorch.nn.mlp

### ScalarMLPFunction

$$
\begin{gathered}
h_0=x,\quad h_{k+1}=\phi_k(h_k(s_kW_k)+b_k),\qquad y=h_K
\end{gathered}
$$

k枚举标量线性层，h_k为该层输入，W_k按输入宽度×输出宽度保存以便右乘，s_k为该层声明的方差缩放，b_k为输出偏置。phi_k是配置的逐标量激活，末层通常为恒等函数，K为线性层总数。该式描述实际缩放参数化，不保证任意输入数据都达到初始化时使用的目标方差。

[ScalarMLPFunction API](../nn/scalar_networks.md#equitorch.nn.mlp.ScalarMLPFunction)

## equitorch.nn.normalization

### IrrepsScaleShift

$$
\begin{gathered}
y_{iam}=\frac{1}{s_{z_i,a}}\left(x_{iam}-\mathbf1_{l_a=0,\ p_a\ne-1}b_{z_i,a}\right)
\end{gathered}
$$

i为节点，z_i为其模型类型，a为基础表示副本，m为该副本分量。s_z_i,a是该类型该副本的非零标量尺度，在全部m上共享。b_z_i,a仅从平凡标量中减去，避免为非平凡表示引入固定方向。这里计算逆向归一化 $\frac{1}{s}(x-b)$。恢复物理尺度使用 $sx+b$。

[IrrepsScaleShift API](../nn/scalar_scaling.md#equitorch.nn.IrrepsScaleShift)

## equitorch.nn.readouts.physical_readout

### ConservativeEdgeReadout

规范边向量为 $\mathbf v_e=\mathbf r_{t(e)}-\mathbf r_{s(e)}+\mathrm{shift}_e$。位置力的保守解释要求能量的全部位置依赖经这些向量进入，周期偏移在位置导数中固定。令 $k_e$ 为布尔 `keep` 的数值，实际组装使用掩码后梯度

$$
\begin{gathered}
g_e=\frac{\partial\sum E}{\partial\mathbf v_e},\quad
\widetilde g_e=k_eg_e,\quad
\mathbf F_i=\sum_{e:s(e)=i}\widetilde g_e-\sum_{e:t(e)=i}\widetilde g_e,\quad
\mathcal V=-\sum_e\widetilde g_e\otimes\mathbf v_e
\end{gathered}
$$

原子位力由两端各分配一半获得，提供坐标修正时额外加 $\mathbf F_i\otimes\Delta\mathbf r_i$。散射端点须与向量的位置依赖对应。被丢弃边的能量梯度为零是保持报告能量保守力的一项充分条件，同步能量掩码可满足该条件。一般筛选的物理范围见[保守边读出](../nn/physical_readout.md#conservative-edges)。

g_e是能量对规范边向量的协向量，g波浪为按keep筛选后的梯度。F_i的两项分别累加发送端正贡献与接收端负贡献。外积g波浪⊗v的前一指标来自梯度分量、后一指标来自向量分量，V花体为负外积求和的位力而不是已经除体积的应力。按图使用时求和分别落在该图声明的散射节点与边域内。

[ConservativeEdgeReadout API](../nn/physical_readout.md#equitorch.nn.readouts.physical_readout.ConservativeEdgeReadout)

### DenoisingReadout

令 $\bar z_i=\max(z_i,0)$ 为安全类型索引，$a_i=\mathbf1_{z_i\ge0}\operatorname{int32}(\mathrm{type\_keep}_{\bar z_i})$ 为有效原子掩码，保留表取布尔或0/1值。以 $e_i$ 为输入归一化能量，$M_i$ 为布尔噪声掩码，定义

$$
\begin{aligned}
 \widetilde e_i&=a_ie_i,&
 E_b&=\sum_{i:b(i)=b}\left[\widetilde e_i(a_i\sigma_{\bar z_i})+a_i\mu_{\bar z_i}\right],\\
 \widetilde{\mathbf f}_{i,\rm clean}&=a_i\mathbf f_{i,\rm clean},&
 \widetilde{\mathbf f}_{i,\rm denoise}&=a_i\mathbf f_{i,\rm denoise},\\
 \widetilde{\mathbf f}_i&=(1-M_i)\widetilde{\mathbf f}_{i,\rm clean}
     +M_i\widetilde{\mathbf f}_{i,\rm denoise},&
 \mathbf F_i^{\rm phys}&=s_F\widetilde{\mathbf f}_{i,\rm clean}.
\end{aligned}
$$

非负类型须处于表域内。图归约精度、固定输出键及目标归一化见[物理读出](../nn/physical_readout.md#denoising)。

sigma_z和mu_z在这里分别是逐类型能量标准差及原子能量偏移，不是应力或表示分量。b(i)指定节点所属图，E_b为对应图的总能量。M_i只在两套归一化拟合向量之间选择训练输出，s_F是把干净拟合向量恢复为物理力的标量尺度。因此公开物理力F_phys始终取干净分支，而不是由噪声掩码选出的混合向量。

[DenoisingReadout API](../nn/physical_readout.md#equitorch.nn.readouts.physical_readout.DenoisingReadout)

### ScreenedPairEnergy

$$
\begin{gathered}
e_i=\frac{1}{2}\sum_{e\in\mathcal E_{\rm keep}:t(e)=i}k_{\rm C}\frac{1}{r_e}Z_{s(e)}Z_i\sum_n a_n\exp[-\frac{b_nr_e}{a(Z_{s(e)},Z_i)}]
\end{gathered}
$$

这是接收节点 $i$ 的核势能量 $e_i$，每条有向边贡献该对能量的一半。$\mathcal E_{\rm keep}$ 只含 `keep` 为真且两端原始类型均小于 `real_type_count` 的边。$Z_{s(e)},Z_i$ 为查表核电荷，$r_e$ 是取下界后的边长，$k_{\rm C}$ 为库仑常数，$a(Z_{s(e)},Z_i)$ 为屏蔽长度，$a_n,b_n$ 为第 $n$ 个固定屏蔽项的幅度与衰减系数。

[ScreenedPairEnergy API](../nn/physical_readout.md#equitorch.nn.readouts.physical_readout.ScreenedPairEnergy)

## equitorch.nn.polynomial

### BilinearGatedProduct

$$
\begin{gathered}
y=\phi(s)\oplus\operatorname{TP}_{\mathcal P}(x_A,x_B;\phi(g))
\end{gathered}
$$

x_A、x_B为同一输入中分出的两份基础表示值，s为实际标量特征，g为每条选中耦合路径提供的标量门。P花体是受副本配对和角阶规则约束的张量积路径集合，phi在该组合中为SiLU，分别作用于s及路径权重g。oplus将独立标量输出与受门调制的耦合结果按输出表示合并。

[BilinearGatedProduct API](../nn/interactions.md#equitorch.nn.BilinearGatedProduct)

### SO2Polynomial

$$
\begin{gathered}
h_1=x,\quad h_k=\operatorname{SO2FullTP}(h_{k-1},x),\qquad y=\operatorname{SO2Linear}(h_\nu)
\end{gathered}
$$

k为连续乘积的次数，h_1=x，SO2FullTP把已有乘积h_(k-1)与同一原始输入x再耦合一次，nu为最终次数。中间正频标签遵守SO(2)和差规则，最后SO2Linear在保留输出频率的副本间学习组合。中间频率是否裁剪会改变实际多项式映射。

[SO2Polynomial API](../nn/interactions.md#equitorch.nn.polynomial.SO2Polynomial)

### SymmetricPolynomial

$$
\begin{gathered}
y_{k m c}=\sum_{\nu,\alpha}w_{k\nu\alpha c}\sum_{a_1\cdots a_\nu}U^{k m,\nu\alpha}_{a_1\cdots a_\nu}\prod_{q=1}^{\nu}x_{a_q c}
\end{gathered}
$$

k同时标记输出不可约表示及其基础副本，m为输出分量，c为独立通道，nu为输入乘积次数，alpha为该次数的固定耦合基路径。a_1至a_nu各自枚举完整输入的基础副本及表示分量，同一通道的输入重复相乘，U是固定基张量，w是对应的可训练或外部逻辑权重。次数集合、零次常数项及冗余路径取决于所选ContractionPlan和基模式。

[SymmetricPolynomial API](../nn/interactions.md#equitorch.nn.SymmetricPolynomial)

## equitorch.nn.radial

### GaussianSmearing

$$
\begin{gathered}
B_n(r)=\exp[a(r-\mu_n)^2],\qquad a<0
\end{gathered}
$$

n枚举固定高斯中心mu_n，r为输入标量距离，B_n为对应基函数通道。负系数a等于负的二倍宽度平方倒数，宽度由相邻均匀中心的间距及basis_width_scalar确定。该模块先展平输入距离，因此输出采样行数为r.numel()，区别于保留全部输入轴的通用RadialBasis。

[GaussianSmearing API](../primitives/radials.md#equitorch.nn.GaussianSmearing)

### RadialFeatures

$$
\begin{gathered}
R_n(r)=B_n(r)f_{\rm cutoff}(r)
\end{gathered}
$$

n为基函数通道，B_n(r)是声明的径向展开，f_cutoff(r)是同一距离位置上的标量包络，R_n为两者乘积。包络在基函数轴上共享，输入的其他轴保持逐位置独立，支持域和边界导数由所选基与截断共同决定。

[RadialFeatures API](../primitives/radials.md#equitorch.nn.RadialFeatures)

## equitorch.nn.regularization

### EquivariantDropout

$$
\begin{gathered}
y_{i a m c}=\frac{M_{i,q(a),c}}{1-p}x_{i a m c},\qquad M\sim\operatorname{Bernoulli}(1-p)\quad(p<1)
\end{gathered}
$$

该式适用于活跃训练时的默认采样。训练且 p=1 时，默认采样乘数为零，显式传入的已缩放 mask 可覆盖默认采样。评估模式和 p=0 时返回输入。一个表示副本的全部 m 共享掩码，SO(2) 余弦/正弦共享掩码，图级及特征组共享按配置广播。

i为采样位置，a为基础表示副本，m为其分量，c为通道，q(a)把副本映到掩码共享组。M是保留概率1-p的Bernoulli变量，$\frac{1}{1-p}$ 为训练时的期望保持缩放，同一副本所有m必须使用同一随机乘数。显式组、图或通道共享由掩码布局决定，评估和p=1边界按正文单独处理。

[EquivariantDropout API](../nn/regularization.md#equitorch.nn.EquivariantDropout)

### GraphDropPath

$$
\begin{gathered}
y_i=\frac{M_{b(i)}}{1-p}x_i,\qquad M_b\sim\operatorname{Bernoulli}(1-p),\quad0\le p<1
\end{gathered}
$$

训练时按图采样，求值时为恒等映射。

i为节点或输入首轴行，b(i)为其所属图，M_b是每图一次采样的路径保留变量，p为整条残差分支的丢弃概率。该标量在同一图的所有节点、表示分量、特征组及通道上共享，$\frac{1}{1-p}$ 保持训练采样期望。求值时返回原输入，残差与主分支的相加由调用方组织。

[GraphDropPath API](../nn/regularization.md#equitorch.nn.GraphDropPath)

### spherical_dropout

$$
\begin{gathered}
y_{i l a m c}=\frac{M_{i,q(l,a,|m|),c}x_{ilamc}}{1-p},\quad M\sim\operatorname{Bernoulli}(1-p)\quad(p<1)
\end{gathered}
$$

一个表示副本的全部分量共享掩码，其他广播轴、求值行为和 p=1 按 EquivariantDropout 的契约处理。

l、a、m分别为来源角阶、基础副本和有符号分量，i为采样位置，c为通道。q(l,a,|m|)给出当前球面布局对应的掩码共享组。完整SO(3)副本共享全部m，局部SO(2)副本至少共享同一绝对频率的正负m对，具体q由构造声明生成。M为未缩放的Bernoulli保留变量，显式重放掩码则按接口使用已缩放乘数。

[spherical_dropout API](../nn/regularization.md#equitorch.nn.spherical_dropout)

## equitorch.nn.routing

### IrrepsRoute

$$
\begin{gathered}
y_{jmc}=\sum_{i:(i,j)\in\mathcal R}s_{ij}x_{imc}
\end{gathered}
$$

路由只连接相同 irrep 的副本，未覆盖的输出坐标为零。

i、j在这里是来源和目标的基础副本编号，不是图节点。m为同一不可约表示的分量，c为独立通道。R花体为固定同标签路由集合，s_ij为在全部m、c上共享的实系数，多条路由到达同一目标时相加。未被任何路由覆盖的目标坐标为零。

[IrrepsRoute API](../irreps/layout.md#equitorch.nn.IrrepsRoute)

## equitorch.nn.scalar_network

### DeepLinearProduct

$$
\begin{gathered}
y=s\,x(W_1W_2\cdots W_K)
\end{gathered}
$$

x按行向量右乘由K个矩阵组成的链，W_k的相邻内维须匹配，各层均无偏置和激活。s为各原层权重尺度与输出尺度的乘积，先计算组合矩阵再作用于样本，但各W_k仍保留独立参数。

[DeepLinearProduct API](../nn/scalar_networks.md#equitorch.nn.DeepLinearProduct)

### ScalarAffine

$$
\begin{gathered}
y=\tau\,\phi(Wx+b)+\mathcal R(x)
\end{gathered}
$$

未启用 timestep 时 tau=1，residual 为 none、add、double 时，R 分别为零、x、拼接的 (x,x)。

x与y为不变标量向量，W、b为普通仿射参数，phi为标量激活，tau为可选逐输出通道的学习乘数，并非外部时间坐标。R(x)是对计算精度输入取零、原值或复制拼接的残差路径，其形状须与激活分支匹配。

[ScalarAffine API](../nn/scalar_networks.md#equitorch.nn.ScalarAffine)

### ScalarFeedForward

$$
\begin{gathered}
y=W_2\operatorname{Dropout}\!\left(\phi(W_1x+b_1)\right)+b_2
\end{gathered}
$$

W_1、b_1把不变标量x投影到隐藏宽度，phi作逐元素激活，W_2、b_2再映射到输出宽度。Dropout作用在隐藏激活之后、输出投影之前，随机行为按训练模式声明。公式本身未包含外部残差相加。

[ScalarFeedForward API](../nn/scalar_networks.md#equitorch.nn.ScalarFeedForward)

### ScalarGatedProduct

$$
\begin{gathered}
y=W_2\operatorname{Dropout}\!\left((W_Lx)\odot\sigma(W_gc+b_g)\odot(W_Rx)\right)
\end{gathered}
$$

x为网格点等标量样本的值特征，c为沿这些样本共享的不变条件向量，此处c不是通道编号。W_Lx和W_Rx给出两个值分支，W_gc+b_g产生Sigmoid条件门，三者逐通道相乘后随机失活，再由W_2投影。值分支保持二次乘积结构，条件仅通过门进入。

[ScalarGatedProduct API](../nn/scalar_networks.md#equitorch.nn.ScalarGatedProduct)

### ScalarLayerNorm

$$
\begin{gathered}
\mu=\langle x\rangle,\quad v=\langle(x-\mu)^2\rangle,\quad y=\gamma\odot\frac{x-\mu}{\sqrt{v+\epsilon}}+\beta
\end{gathered}
$$

尖括号表示沿normalized_shape声明的末尾标量轴取均值，mu和v分别为该池的均值与平均平方偏差。gamma、beta按归一化坐标作逐元素仿射，epsilon稳定平方根分母，前导样本轴和未纳入的特征组轴分别计算。所有被逐分量处理的坐标在本接口中均为不变标量。

[ScalarLayerNorm API](../nn/normalization.md#equitorch.nn.ScalarLayerNorm)

### ScaledScalarLinear

$$
\begin{gathered}
y=s_o\,\phi(x\widetilde W+b),\qquad \widetilde W=s_wW\ \text{或}\ \frac{W}{s_w}
\end{gathered}
$$

是否激活及权重缩放的运算方向由构造参数指定。

x按行向量右乘保存为输入宽度×输出宽度的矩阵W波浪，b为输出偏置，phi为可选激活。s_w决定矩阵前的乘法或除法参数化，s_o为激活后的输出乘数，两种尺度的位置不能互换到偏置或非线性内部。

[ScaledScalarLinear API](../nn/scalar_networks.md#equitorch.nn.ScaledScalarLinear)

### ShiftedSoftplus

$$
\begin{gathered}
y=\log(1+e^x)-\log2
\end{gathered}
$$

x为任意不变标量坐标，log为自然对数，减去log2使输出在x=0时为零。该平移不等于减去某一输入分布下的均值，也不额外规定输出方差。

[ShiftedSoftplus API](../nn/scalar_networks.md#equitorch.nn.scalar_network.ShiftedSoftplus)

### VarianceScalarMLP

$$
\begin{gathered}
h_{k+1}=\begin{cases}\sqrt{v_{k+1}}\,\widehat\phi_k\!\left(\dfrac{h_kW_k}{\sqrt{d_kv_k}}\right),&\text{activated},\\h_kW_k\sqrt{\dfrac{v_{k+1}}{d_kv_k}},&\text{linear}.\end{cases}
\end{gathered}
$$

d_k 是输入宽度，v_k 是声明的输入方差，隐藏层 v=1，末层采用 variance_out。激活按采样二阶矩归一化。上式分母对应正输入宽度的分支，空矩阵分支将线性项定义为保留计算图连接的零，随后继续应用声明的激活与输出缩放。若激活满足 $\phi(0)\ne0$，完整层可产生非零常量。

k为层编号，h_k为输入标量状态，d_k为该层输入宽度，v_k和v_(k+1)是声明的输入与目标输出方差尺度。W_k是该层矩阵，phi帽按标准正态二阶矩归一化。activated与linear分别对应保留或省略激活的配置。隐藏层通常取目标尺度1，末层使用variance_out，这些是参数化与初始化约定而非对任意实际数据方差的恒等保证。

[VarianceScalarMLP API](../nn/scalar_networks.md#equitorch.nn.VarianceScalarMLP)

### batched_scalar_mlps

$$
\begin{gathered}
Y_{b,\ell,:}=\operatorname{MLP}_{\ell}(X_{b,:})
\end{gathered}
$$

b枚举输入样本，ell枚举并行的标量MLP，冒号表示该MLP的完整输出通道。每个网络读取同一X_b并保留自己的参数，结果沿网络编号ell堆成Y。ell不是角动量l，b也不要求是原子图编号。

[batched_scalar_mlps API](../nn/scalar_networks.md#equitorch.nn.batched_scalar_mlps)

## equitorch.nn.scalar_snapshot

### ScalarMLPSnapshot

$$
\begin{gathered}
h_1=\operatorname{SiLU}(\operatorname{LN}_1(W_1x+b_1)),\quad h_2=\operatorname{SiLU}(\operatorname{LN}_2(W_2h_1+b_2)),\quad y=W_3h_2+b_3
\end{gathered}
$$

W_1、W_2、W_3与对应偏置构成三次标量仿射，h_1、h_2为两个隐藏状态，LN_1、LN_2分别表示隐藏通道上的LayerNorm。两次LayerNorm之后接SiLU，最后一层直接给出y。各LN自己的缩放和偏置包含在LN符号内。

[ScalarMLPSnapshot API](../nn/scalar_networks.md#equitorch.nn.ScalarMLPSnapshot)

## equitorch.nn.scalars

### GroupedScalarLinear

$$
\begin{gathered}
y_{f,o}=\sum_i W_{f,o,i}x_{f,i}+b_{f,o}
\end{gathered}
$$

f为独立特征组，i为输入通道，o为输出通道，W_f及b_f为该组自己的参数。求和只沿输入通道i执行，组与组之间不混合，所有前导采样轴共享相应组矩阵。

[GroupedScalarLinear API](../nn/scalar_networks.md#equitorch.nn.scalars.GroupedScalarLinear)

### LinearPairProduct

$$
\begin{gathered}
(u,v)=Wx+b,\qquad y=u\odot v
\end{gathered}
$$

普通标量投影Wx+b生成两份等宽输出u、v，y在对应通道逐元素相乘，宽度为投影总宽度的一半。两个值分支均来自同一输入，但拥有各自的线性输出坐标，乘积可表达不变标量的二次组合。

[LinearPairProduct API](../nn/gating.md#equitorch.nn.LinearPairProduct)

### LinearSwiGLU

$$
\begin{gathered}
(u,v)=Wx+b,\qquad y=s\,\operatorname{SiLU}(u)\odot v
\end{gathered}
$$

Wx+b的两半分别为u和v，SiLU(u)=u·sigmoid(u)，s为施加在这一激活分支上的固定尺度。y按对应输出通道将缩放后的激活与v相乘，结果为一半投影宽度的不变标量特征。

[LinearSwiGLU API](../nn/gating.md#equitorch.nn.LinearSwiGLU)

### SmoothLeakyReLU

$$
\begin{gathered}
f(x)=s\left[\frac{1}{2}\left(1+\alpha\right)x+\frac{1}{2}\left(1-\alpha\right)x(2\sigma(x)-1)\right]
\end{gathered}
$$

alpha控制负方向的渐近斜率，sigma为Sigmoid，s为整体输出尺度。中括号内函数在大正输入趋于x、大负输入趋于alpha*x，并用平滑过渡替代LeakyReLU在原点的折点。

[SmoothLeakyReLU API](../nn/scalar_networks.md#equitorch.nn.scalars.SmoothLeakyReLU)

### TanhLimitedSiLU

$$
\begin{gathered}
f(x)=\begin{cases}x\sigma(x),&x<t,\\ \tanh[a(x-t)]+b,&x\ge t.\end{cases}
\end{gathered}
$$

默认 $a=f_{\rm SiLU}^{\prime}(t)$、$b=f_{\rm SiLU}(t)$，显式 slope、offset 使用传入值。

t为分段接点，左支为SiLU，右支用斜率参数a缩放tanh的输入并以b作输出偏移。默认a与b分别匹配SiLU在t处的一阶导数和值，因此接点连续且一阶可导，二阶导数不必相等。显式传入a、b时，连续性取决于是否仍满足这两个匹配条件。

[TanhLimitedSiLU API](../nn/scalar_networks.md#equitorch.nn.scalars.TanhLimitedSiLU)

## equitorch.nn.readouts.scaling

### AtomwiseAffine

$$
\begin{gathered}
y_i=s_{z_i}x_i+b_{z_i}
\end{gathered}
$$

i为原子，z_i为模型类型索引，s_z_i及b_z_i为按类型读取的缩放和偏移。该式对每个原子的标量输出x_i恢复或校准尺度，同一类型的原子共享参数。如果输出有多个标量通道，则按接口在通道上广播。

[AtomwiseAffine API](../nn/scalar_scaling.md#equitorch.nn.AtomwiseAffine)

### ScalarScaleShift

$$
\begin{gathered}
y=s\odot x+b\quad\text{或}\quad y=(x-b)\oslash s
\end{gathered}
$$

scale 与 shift 独立按共享或索引参数表读取，运算由 operation 指定。

s和b分别是共享或按显式索引表读取的标量尺度、平移，odot与oslash表示对应特征坐标的乘法和除法。operation选择仿射恢复sx+b或逆向归一化 $\frac{1}{s}(x-b)$，逆向使用的尺度须非零。尺度与平移可以采用各自独立的索引共享方式。

[ScalarScaleShift API](../nn/scalar_scaling.md#equitorch.nn.ScalarScaleShift)

### scale_shift

$$
\begin{gathered}
y=sx+b\quad\text{(affine)},\qquad y=\frac{1}{s}(x-b)\quad\text{(normalize)}
\end{gathered}
$$

x为不变标量张量，s、b为可广播到x的尺度与偏移。affine和normalize分别给出正向标定及其逆向求值。该函数直接作用于传入系数，不持有参数表，除法模式要求实际尺度非零。

[scale_shift API](../nn/scalar_scaling.md#equitorch.nn.scale_shift)

## equitorch.nn.so2

### FocusSO2Linear

$$
\begin{gathered}
\widetilde y^{(m)}_f=W_f^{(m)}\widetilde x^{(m)}_f+\mathbf1_{m=0}b_f
\end{gathered}
$$

f为独立特征组，m为SO(2)绝对频率。正频的x波浪由余弦与正弦组成复表示，零频则为实标量。W_f^(m)混合该频率的来源副本及通道，各组参数独立，b_f只可加到声明的零频输出副本。正频的复块形式保证与绕局部轴的旋转对易。

[FocusSO2Linear API](../nn/linears.md#equitorch.nn.FocusSO2Linear)

### RadialDegreeMixing

$$
\begin{gathered}
y^{(m,l_o)}_{ec}=\sum_{l_i}K^{(m)}_{e,c,l_o,l_i}x^{(m,l_i)}_{ec},\quad K_e=\operatorname{projection}(r_e)
\end{gathered}
$$

低秩配置中 K 的通道依赖进一步由 channel_basis 合成，实 SO(2) 两个分量共享同一阶混合。

e为边，c为独立值通道，m为绝对频率，l_i、l_o枚举对同一频率有贡献的输入与输出角阶。K_e是从不变径向特征r_e生成的逐边实矩阵，求和沿来源角阶进行，值通道c保持逐通道计算。一个正频的余弦、正弦分量共享K，低秩channel_basis只改变核的生成参数化。

[RadialDegreeMixing API](../networks/dpa4.md#equitorch.nn.RadialDegreeMixing)

## equitorch.nn.spherical_harmonics

### SphericalHarmonicEmbedding

$$
\begin{gathered}
h^{(l)}_m(\mathbf r)=Y^l_m(\widehat{\mathbf r})\quad\text{或}\quad\|\mathbf r\|^lY^l_m(\widehat{\mathbf r})
\end{gathered}
$$

r为声明顺序的三维笛卡尔输入，r帽为单位方向，l和m分别为角动量及磁分量，Y为选定归一化与实基的球谐函数。两个表达式分别概括方向球谐与关闭单位化的齐次多项式球谐。稀疏输出阶数及重复副本由路由声明，输入宇称决定O(3)输出标签。

[SphericalHarmonicEmbedding API](../nn/interactions.md#equitorch.nn.SphericalHarmonicEmbedding)

## equitorch.nn.spherical_message

### SphericalMessagePassing

$$
\begin{gathered}
u=L_{\rm in}x,\qquad m_e=B_e\mathcal F(A_eu_{s(e)},A_eu_{t(e)};r_e),\\
a=\operatorname{Aggregate}(m,u,r),\qquad y_i=L_{\rm out}\bigl(a_i+\mathcal P_{\rm msg}(a_i,u_i)\bigr)
\end{gathered}
$$

$x$ 是节点特征，$u=L_{\rm in}x$ 是投影后的节点状态，$s(e),t(e)$ 为边的发送端和接收端。$A_e,B_e$ 分别做边对齐与回升，$r_e$ 是径向特征，$\mathcal F$ 概括局部堆栈，只有启用 `node_product` 时才需要接收端作为局部上下文。$m_e$ 是旋回后的边消息，$a_i$ 是节点 $i$ 的聚合结果。注意力聚合可读取 $u,r$ 以及包络和来源权重，$\mathcal P_{\rm msg}$ 是可选的聚合后节点条件增量，$L_{\rm out}$ 输出 $y_i$。

[SphericalMessagePassing API](../nn/interactions.md#equitorch.nn.SphericalMessagePassing)

## equitorch.nn.readouts.tensor_readout

### SymmetricTensorReadout

$$
\begin{gathered}
T_{ij}=\frac{s}{\sqrt3}\delta_{ij}+\sum_{m=-2}^2 C^{(2m)}_{ij}q_m
\end{gathered}
$$

输入按 l=0/1/2 排列，l=1 系数被结构性屏蔽，笛卡尔轴及 native/cyclic 系数基由构造参数确定。

i、j在此是笛卡尔张量轴而非节点编号，delta_ij为单位矩阵，s为零阶标量，q_m为二阶表示的五个系数，m=-2至2。固定C^(2m)_ij将q重建为无迹对称部分，s/sqrt3提供归一化的各向同性部分，因此得到对称二阶张量T。笛卡尔基及输入l=1的结构性屏蔽按构造声明处理。

[SymmetricTensorReadout API](../nn/tensor_readout.md#equitorch.nn.readouts.tensor_readout.SymmetricTensorReadout)
