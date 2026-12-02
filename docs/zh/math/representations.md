# 表示、布局与图数据

<details open markdown="1">
<summary>页内索引</summary>

[TOC]

</details>

本页按源码模块提供公式索引。类别条件与图行域的含义由[数据准备](../data/index.md)建立，表示的阅读路径为[群作用与标签](../irreps/o3.md#representations)、[SO(2)表示](../irreps/o2.md)、[基础副本与通道](../irreps/channeled.md)、[存储布局](../irreps/layout.md)，再进入[耦合路径](../irreps/coupling.md)。各条目在这些对象上规定具体计算。

公共符号见[数学定义总览](index.md)。以下在每种计算首次使用时补充其局部输入、索引和基的含义，构造参数再确定实际分支。

## equitorch.data.conditions

### ConditionSpec

类别条件将原始值 $q$ 转为准备后的整数表行 $q'$。$o$ 是 schema 的 offset，$K$ 是 num_classes，trunc 表示向零截断。偏移与整数化的顺序属于来源数据契约，能够改变所选表行，具体准备规则见[条件编码](../data/index.md#conditions)。

$$
\begin{gathered}
q^\prime=\operatorname{trunc}(q+o)\quad\text{或}\quad q^\prime=\operatorname{trunc}(q)+o,\qquad0\le q^\prime<K
\end{gathered}
$$

该式用于类别条件，运算顺序由 category_cast 指定，连续条件保持声明的浮点特征宽度。

[ConditionSpec API](../data/index.md#equitorch.data.ConditionSpec)

### LabelRoute

$$
\begin{gathered}
\lambda_b=\operatorname{table\_names}[\operatorname{indices}_b]
\end{gathered}
$$

b 为图索引，indices_b 是该图已解析的参数表编号，λ_b 是该编号指向的实际表名。路由只保存逐图标签到表的离散连接，不复制或合并参数表。

[LabelRoute API](../data/index.md#equitorch.data.LabelRoute)

### prepare_conditions

$$
\begin{gathered}
q^\prime=\begin{cases}\operatorname{trunc}(q+o),&\mathrm{offset\_first},\\\operatorname{trunc}(q)+o,&\mathrm{truncate\_first}.\end{cases}
\end{gathered}
$$

该式落实 category_cast 对类别值 q 的实际准备次序，o 为配置偏移。求值后还须检查整数表行范围。节点或图作用域与连续条件的浮点宽度由各 ConditionSpec 另行声明。

[prepare_conditions API](../data/index.md#equitorch.data.prepare_conditions)

### prepare_label_route

$$
\begin{gathered}
\operatorname{table\_names}[\operatorname{indices}_b]=\operatorname{mapping}(\operatorname{labels}_b)
\end{gathered}
$$

labels_b 是第 b 个图的原始标签，mapping 把它解析为实际参数表名，再由 indices_b 编码该表在 table_names 中的位置。多个原始别名可以指向同一表，逐图标签序列与本批次活跃参数表顺序因此是两个不同坐标域。

[prepare_label_route API](../data/index.md#equitorch.data.prepare_label_route)

## equitorch.data.routing

### GraphPartition

$$
\begin{gathered}
n_b=\sum_i\mathbf1_{b(i)=b},\qquad e_b=\sum_e\mathbf1_{b(s(e))=b},\qquad s_b=\sum_{q<b}n_q
\end{gathered}
$$

b(i) 为节点图归属，s(e) 为边的 source 端点，n_b、e_b 分别统计各图节点与边数，s_b 是连续节点段的累计起点。该计划把图归属连接到分段执行所需的连续行区间，不改变节点或边的物理值。

[GraphPartition API](../data/index.md#equitorch.data.GraphPartition)

## equitorch.data.species

### SpeciesTable

$$
\begin{gathered}
\tau(Z_k)=k,\qquad \tau^{-1}(k)=Z_k,\quad 0\le k<T
\end{gathered}
$$

Z_k 是模型声明的第 k 种元素的原子序数，τ 把原子序数编码为模型类型行，τ⁻¹ 恢复元素。T 为全局物种数，顺序决定嵌入、标定等参数表的行，不能随单帧出现的元素重新编号。

[SpeciesTable API](../data/index.md#equitorch.data.SpeciesTable)

### validate_atomic_numbers

$$
\begin{gathered}
Z\in\mathbb Z_{>0}^{N},\qquad Z_i<K\ \text{(声明表上界时)}
\end{gathered}
$$

Z 是 N 个节点的原子序数向量，要求每项为正整数。可选 K 是外部查表域的排他上界。该检查约束的是元素编号范围，不等同于验证该元素已被某个 SpeciesTable 收录。

[validate_atomic_numbers API](../data/index.md#equitorch.data.validate_atomic_numbers)

### validate_type_indices

$$
\begin{gathered}
t\in\mathbb Z^{\mathcal S},\qquad0\le t_i<K
\end{gathered}
$$

t 是形状为 S 的模型类型索引张量，i 枚举其各位置，K 是类型表行数。该式检查合法整数行域，S 可包含节点、边或其他调用方声明的离散批次轴。

[validate_type_indices API](../data/index.md#equitorch.data.validate_type_indices)

## equitorch.irreps.blocks

第 $b$ 个规范块具有基础副本数 $\mu_b$ 和不可约维数 $d_b$，其起点 $start_b$ 按前面各块的 $\mu_qd_q$ 累计。$m_{index}=0,\ldots,d_b-1$ 是块内表示分量序号，$a=0,\ldots,\mu_b-1$ 是副本序号。独立通道为 $C$，通道序号为 $c=0,\ldots,C-1$。这些角色在[表示布局](../irreps/layout.md)中对应具体张量视图。

### IrrepBlock

$$
\begin{gathered}
\operatorname{stop}=\operatorname{start}+\mu d,\qquad k=\operatorname{start}+m_{\rm index}\mu+a
\end{gathered}
$$

stop 给出一个规范块的半开结束位置，k 将块内分量 m_index 和副本 a 定位到系数轴。分量在外、副本在内的索引顺序用于后续共享表示矩阵作用。此处尚未计入独立通道。

[IrrepBlock API](../irreps/layout.md#equitorch.irreps.IrrepBlock)

### IrrepsLayout

$$
\begin{gathered}
k(b,m_{\rm index},a,c)=C[\operatorname{start}_b+m_{\rm index}\mu_b+a]+c,\qquad D=\sum_b\mu_b d_b
\end{gathered}
$$

k 将块号、表示分量、副本和独立通道转换为规范扁平位置，通道 c 是最内层坐标。D 只计表示系数数，完整带通道张量的末轴展平宽度为 D×C。

[IrrepsLayout API](../irreps/layout.md#equitorch.irreps.IrrepsLayout)

## equitorch.irreps.channeled

### ChanneledIrreps

$$
\begin{gathered}
V=\left(\bigoplus_aV_a\otimes\mathbb R^{\mu_a}\right)\otimes\mathbb R^C,\qquad\dim V=C\sum_a\mu_ad_a
\end{gathered}
$$

V_a 为第 a 类不可约表示，μ_a 为其基础副本数，d_a 为不可约维数，R^C 是独立通道空间。群作用在 V_a 上，副本与通道作为互相独立的共享或学习坐标保留。

[ChanneledIrreps API](../irreps/channeled.md#equitorch.ChanneledIrreps)

### channeled_coerce

$$
\begin{gathered}
(\mathcal I,C)\longmapsto\operatorname{ChanneledIrreps}(\mathcal I,C)
\end{gathered}
$$

该式把表示声明 I 与独立通道数 C 统一为 ChanneledIrreps 类型。它规范化元数据，不对输入张量执行通道混合或布局转置。

[channeled_coerce API](../irreps/channeled.md#equitorch.channeled_coerce)

## equitorch.irreps.contraction

对称多体缩并用同一通道的输入乘积形成输出。$k$ 标记输出不可约表示及其副本，$m$ 为其表示分量，$c$ 为独立通道。$\mathcal C_k$ 给出所选乘积次数 $\nu$，$\alpha$ 枚举固定耦合基，$U^{km,\nu\alpha}$ 为将 $\nu$ 个输入系数轴映到输出分量的基张量。冒号对这 $\nu$ 个输入轴收缩，$w$ 为对应学习权重。次数与基的选择见[对称幂](../primitives/irreps_product.md#contraction)和[耦合基](../primitives/irreps_product.md#basis)。

### ContractionPlan

$$
\begin{gathered}
y_{kmc}=\sum_{\nu\in\mathcal C_k}\sum_\alpha w_{k\nu\alpha c}\,U^{km,\nu\alpha}:x_c^{\otimes\nu}
\end{gathered}
$$

该式指定整个对称缩并的输出如何由各次数与固定耦合基组合，冒号表示收缩同一通道的 ν 个输入系数轴。计划保存次数、基和权重分段元数据，实际张量求值由缩并算子执行。

[ContractionPlan API](../primitives/irreps_product.md#equitorch.irreps.contraction.ContractionPlan)

### ContractionSegment

$$
\begin{gathered}
y_{kmc}^{(\nu)}=\sum_\alpha w_{k\nu\alpha c}\!\sum_{a_1\ldots a_\nu}U^{km,\nu\alpha}_{a_1\ldots a_\nu}\prod_{q=1}^\nu x_{a_qc}
\end{gathered}
$$

该式取出一个固定输出副本 k 和次数 ν 的贡献，a₁…a_ν 枚举参与乘积的输入系数，α 枚举该段耦合路径。c 在全部输入因子与输出中保持同一独立通道，不跨通道收缩。

[ContractionSegment API](../primitives/irreps_product.md#equitorch.irreps.contraction.ContractionSegment)

## equitorch.irreps.grid

### SO3FrameLayout

$$
\begin{gathered}
\mathcal J=\{(l,a,m,k):(l,a,m)\in\mathcal J_{S^2},\ -K\le k\le K\},\qquad\operatorname{support}_{lamk}=\mathbf1_{|k|\le l}
\end{gathered}
$$

J 在球面系数标签 (l,a,m) 之外增加坐标架阶数 k，K 是保留的最大绝对坐标架阶数。support 标记 |k|≤l 的有效位置。规则存储中其余槽为结构性零，k 不等于独立特征通道。

[SO3FrameLayout API](../primitives/grid.md#equitorch.irreps.grid.SO3FrameLayout)

### SphericalGridLayout

$$
\begin{gathered}
\mathcal J=\{(l,a,m):0\le a<\mu_l,\ |m|\le\min(l,M)\},\\
K=\max_l\mu_l,\\
\operatorname{grid\_index}(g,a)=gK+a
\end{gathered}
$$

每个副本对应独立球面函数，缺失的 degree/copy 组合补零，网格函数副本与通道保持独立。

J 枚举各角阶 l、函数副本 a 和保留的有符号分量 m，M 控制分量截断。此处 K 是最大函数副本数，grid_index 将采样点 g 与函数副本 a 展平。它与 SO3FrameLayout 中的坐标架阶数上界不是同一角色。

[SphericalGridLayout API](../primitives/grid.md#equitorch.irreps.grid.SphericalGridLayout)

## equitorch.irreps.layout

### IrrepsReshape

$$
\begin{gathered}
x_{\rm flat}[jC+c]=x_{\rm channels}[j,c]
\end{gathered}
$$

j 为规范表示系数位置，c 为独立通道，C 为通道数。该式只在显式 (...,D,C) 与末轴展平 (...,D×C) 之间转换视图，保持系数和通道的对应关系。

[IrrepsReshape API](../irreps/layout.md#equitorch.IrrepsReshape)

### TransposeIrrepsLayout

$$
\begin{gathered}
x_{\rm canonical}[m\mu+a]=x_{\rm source}[ad+m]
\end{gathered}
$$

在单个表示块内，来源按副本 a 在前、分量 m 在后存储，规范布局改为分量在前、副本在后。μ、d 分别为该块副本数与不可约维数。该变换是存储置换，不是空间旋转。

[TransposeIrrepsLayout API](../irreps/layout.md#equitorch.TransposeIrrepsLayout)

## equitorch.irreps.order

### IrrepsOrderPlan

$$
\begin{gathered}
x_{\rm canonical}=P x_{\rm source},\qquad x_{\rm source}=P^{\mathsf T}x_{\rm canonical}
\end{gathered}
$$

P 是由来源原始块序及副本顺序生成的置换矩阵，规范张量与来源张量通过 P 和其转置互相恢复。该计划改变存储位置，保留全部已声明的系数和独立参数副本。

[IrrepsOrderPlan API](../irreps/layout.md#equitorch.irreps.IrrepsOrderPlan)

## equitorch.irreps.routing

### CopyRoute

$$
\begin{gathered}
(i,j,s)\in\mathcal R\quad\Longrightarrow\quad y_{jm}\mathrel{+}=s x_{im},\quad\operatorname{irrep}(i)=\operatorname{irrep}(j)
\end{gathered}
$$

i、j 是输入和输出的表示副本，m 是同一 irrep 的分量，s 是固定标量路由系数。一次路由把完整副本逐分量加到目标副本，多个输入可累加到同一目标。

[CopyRoute API](../irreps/layout.md#equitorch.irreps.CopyRoute)

### IrrepsRoutingPlan

$$
\begin{gathered}
R_{jm,in}=\sum_{(i,j,s)\in\mathcal R}s\delta_{mn},\qquad y=Rx
\end{gathered}
$$

R 的行由输出副本 j、分量 m 编号，列由输入副本 i、分量 n 编号。δ_mn 使路由只连接对应分量。固定系数 s 对同一副本的全部表示分量相同，因此相同 irrep 间的选择、补零与求和保持作用律。

[IrrepsRoutingPlan API](../irreps/layout.md#equitorch.irreps.IrrepsRoutingPlan)

## equitorch.irreps.o2

### SO2Irrep

$$
\begin{gathered}
\rho_m(\phi)=\begin{cases}1,&m=0,\\\begin{pmatrix}\cos(m\phi)&-\sin(m\phi)\\\sin(m\phi)&\cos(m\phi)\end{pmatrix},&m>0,\end{cases}\quad d_m=1+\mathbf1_{m>0}
\end{gathered}
$$

m 是非负频率，φ 是局部绕轴旋转角。零频是一个不变标量，正频以角 mφ 旋转余弦/正弦两分量。d_m 因此分别为 1 或 2，而非 SO(3) 的 2l+1。

[SO2Irrep API](../irreps/o2.md#equitorch.SO2Irrep)

### SO2RealIrreps

$$
\begin{gathered}
\mathcal I=\bigoplus_m\mu_m\rho_m,\qquad D_{\mathcal I}=\sum_m\mu_m(1+\mathbf1_{m>0})
\end{gathered}
$$

μ_m 是频率 m 的独立副本数，I 为这些实 SO(2) 表示的直和。D_I 将零频的一个分量与正频的两个分量逐副本相加，尚不包括另行声明的独立通道轴。

[SO2RealIrreps API](../irreps/o2.md#equitorch.SO2RealIrreps)

## equitorch.irreps.o2_tensor_product

### SO2ProductCopyPath

$$
\begin{gathered}
\lambda=(I,J,K,b)\in\mathcal P,\qquad m_K\in\{m_I+m_J,|m_I-m_J|\}
\end{gathered}
$$

I、J、K 分别标记两输入和输出的基础副本，b 区分独立实耦合分支。和频与差频给出允许输出频率。同频输入还可产生 dot、cross 两条独立零频分支。

[SO2ProductCopyPath API](../irreps/coupling.md#equitorch.irreps.SO2ProductCopyPath)

### SO2TensorProductPlan

$$
\begin{gathered}
z_K=\sum_{(I,J,K,b)\in\mathcal P}w_{IJKb}s_{IJKb}\,C_b(x_I,y_J)
\end{gathered}
$$

P 是实际选择的副本/分支路径集合，C_b 为分支 b 的固定实耦合公式，s 为声明的归一化尺度。w 在路径及允许的独立通道坐标上提供权重，全部路径贡献累加到输出副本 K。

[SO2TensorProductPlan API](../irreps/coupling.md#equitorch.irreps.SO2TensorProductPlan)

## equitorch.irreps.o3

### Irrep

$$
\begin{gathered}
\dim(l,p)=2l+1,\qquad \rho_{l,p}(R)=D^l(R),\quad\rho_{l,p}(-I)=pI\ \text{(O(3))}
\end{gathered}
$$

l 是角动量阶，p 是 O(3) 反演宇称，D^l(R) 为正旋转 R 的实表示矩阵。SO(3) 只使用正旋转部分。O(3) 另以 pI 指定反演，p 不构成额外张量分量。

[Irrep API](../irreps/o3.md#equitorch.Irrep)

### Irreps

$$
\begin{gathered}
\mathcal I=\bigoplus_a\mu_a(l_a,p_a),\quad D_{\mathcal I}=\sum_a\mu_a(2l_a+1),\quad\rho_{\mathcal I}=\bigoplus_a(\rho_{l_a,p_a}\otimes I_{\mu_a})
\end{gathered}
$$

a 枚举不可约表示标签块，μ_a 为基础副本数，D_I 为直和的系数维数。块内写成 ρ⊗I_μ 表示同一群矩阵作用于各副本、互不混合，与分量在外、副本在内的规范存储对应。

[Irreps API](../irreps/o3.md#equitorch.Irreps)

## equitorch.irreps.spherical

### SphericalCopy

$$
\begin{gathered}
\lambda=(l,p,b,a,m),\qquad 0\le m\le\min(l,M),\quad 0\le a<\mu_b
\end{gathered}
$$

该标签追踪一个限制后 SO(2) 副本的来源：l、p 为来源角阶与宇称，b 为来源规范块，a 为块内副本。此处 m 是绝对 SO(2) 频率。正频的两个实分量另由布局表示，不应把 m 读作有符号分量索引。

[SphericalCopy API](../irreps/layout.md#equitorch.irreps.SphericalCopy)

### SphericalLayout

$$
\begin{gathered}
\mathcal J=\{(l,a,m):0\le l\le L,\ 0\le a<\mu_l,\ |m|\le M_{l,a}\},\\
D=\sum_l\sum_{a=0}^{\mu_l-1}(2M_{l,a}+1)
\end{gathered}
$$

$\mathcal J$ 列出保留的 $(l,a,m)$ 坐标。$l$ 是角阶，上限为 $L$。$a$ 枚举该阶的 $\mu_l$ 个基础副本，$m$ 是有符号分量。$M_{l,a}$ 是该副本实际保留的最大绝对频率，统一截断时取 $\min(l,M)$，逐分辨率布局可按副本变化。$D$ 是这些分量的总数。

[SphericalLayout API](../irreps/layout.md#equitorch.irreps.SphericalLayout)

## equitorch.irreps.tensor_product

### ProductCopyPath

$$
\begin{gathered}
(I,J,K)\in\mathcal P,\qquad |l_I-l_J|\le l_K\le l_I+l_J,\quad p_K=p_Ip_J\ \text{(O(3))}
\end{gathered}
$$

I、J、K 是具体表示副本，P 是被选中的三端路径集合。三角条件约束允许输出角阶，O(3) 再要求宇称乘积匹配。满足选择规则不代表所有允许路径都必须启用。

[ProductCopyPath API](../irreps/coupling.md#equitorch.irreps.ProductCopyPath)

### TensorProductPlan

$$
\begin{gathered}
y_K=\sum_{(I,J,K)\in\mathcal P}w_{IJK}s_{IJK}\,\mathrm{CG}_{IJ\to K}(x_I,y_J)
\end{gathered}
$$

每条路径用固定 CG 双线性映射耦合输入副本 I、J，再以路径尺度 s 和权重 w 累加到输出副本 K。此式右侧 y_J 是第二输入副本的值，左侧 y_K 表示输出。实际通道共享与副本连接由计划单独声明。

[TensorProductPlan API](../irreps/coupling.md#equitorch.irreps.TensorProductPlan)

## equitorch.irreps.tp_execution

### TensorProductExecutionGroup

$$
\begin{gathered}
\mathcal P_g\subseteq A_g\times B_g\times T_g,\qquad\mathcal P=\bigcup_g\mathcal P_g
\end{gathered}
$$

每组保存同一基础耦合块的实际副本路径及原始权重列坐标，pattern 描述笛卡尔积、对齐、两端到第三端的绑定或稀疏连接。

g 标记具有相同基础耦合块及分支的一组路径，A_g、B_g、T_g 分别是两输入和输出的局部副本索引集合。P_g 记录它们之间实际存在的连接，分组只组织执行批次与原权重列对应，不增删数学路径。

[TensorProductExecutionGroup API](../irreps/coupling.md#equitorch.irreps.tp_execution.TensorProductExecutionGroup)

## equitorch.processing.graph

### ase_neighborlist

$$
\begin{gathered}
\mathcal E=\{(i,j,\mathbf n):\mathbf n\in\Lambda_{\rm pbc},\ (i,j,\mathbf n)\ne(i,i,0),\ \|\mathbf r_j-\mathbf r_i+\mathbf n C\|<r_c\}
\end{gathered}
$$

$\mathcal E$ 包含截断 $r_c$ 内的有向端点 $i,j$ 及整数晶格平移 $\mathbf n$。$\mathbf r$ 是位置，$C$ 是按行存储晶格向量的晶胞。$\Lambda_{\rm pbc}$ 仅允许周期轴的平移系数非零。集合排除相同节点且零平移的自环。

[ase_neighborlist API](../data/processing.md#equitorch.processing.ase_neighborlist)

### edge_displacements

$$
\begin{gathered}
\mathbf r_e=\mathbf r_{t(e)}-\mathbf r_{s(e)}+\boldsymbol\delta_e,\qquad\boldsymbol\delta_e=\mathbf n_eC_{b(s(e))}
\end{gathered}
$$

提供 cartesian_shifts 时 delta 直接取该笛卡尔平移，未提供平移时 delta=0。

s(e)、t(e) 是同一条规范有向边的起点和终点，b(s(e)) 选择其所属图的晶胞。δ_e 将整数晶格平移转换为笛卡尔偏移后加入节点差。固定拓扑下位置和晶胞仍可保留连续导数。

[edge_displacements API](../data/processing.md#equitorch.processing.edge_displacements)

### edge_geometry

$$
\begin{gathered}
\mathbf r_e=\mathbf r_{t(e)}-\mathbf r_{s(e)}+\mathbf n_eC_{b(e)},\qquad d_e=\|\mathbf r_e\|
\end{gathered}
$$

r_e 是带周期偏移的规范边向量，d_e 是它的欧氏长度，b(e) 为该边所属图。该式在同一边顺序上连接方向与径向输入，输出长度是旋转不变量。

[edge_geometry API](../data/processing.md#equitorch.processing.edge_geometry)

### radius_graph

$$
\begin{gathered}
\mathcal E=\bigcup_b\{(i,j,\mathbf n):b(i)=b(j)=b,\ \mathbf n\in\Lambda_b,\ (i,j,\mathbf n)\ne(i,i,0),\ \|\mathbf r_j-\mathbf r_i+\mathbf nC_b\|<r_c\}
\end{gathered}
$$

按图 $b$ 独立搜索并合并有向邻居。$i,j$ 是节点，$b(i)$ 是其图编号，$\mathbf r_i$ 是位置，$r_c$ 是截止半径。$C_b$ 是该图晶胞，$\mathbf n\in\Lambda_b$ 是该图允许的整数平移，非周期轴分量必须为零。

[radius_graph API](../data/processing.md#equitorch.processing.radius_graph)

## equitorch.processing.graph

### prepare_edge_domain

$$
\begin{gathered}
\mathcal P=\{(i,j):i\ne j,\ b(i)=b(j)\},\qquad\operatorname{reverse}(i,j)=(j,i)
\end{gathered}
$$

P 是同一分子内全部不同节点组成的有向矩阵 pair 集合，b(i) 为分子图归属，reverse 将每个 pair 对应到反方向。该完整 pair 域用于轨道矩阵块与对称约束，独立于按距离截断的消息邻居图。

[prepare_edge_domain API](../data/processing.md#equitorch.processing.prepare_edge_domain)
