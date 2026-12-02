# 网络实现与子模块

<details open markdown="1">
<summary>页内索引</summary>

[TOC]

</details>

符号与公共约定见[数学定义总览](index.md)。函数名对应具体实现的子模块，构造参数决定其实际激活、归一化及路径选择。

## equitorch.nn.models.allegro._allegro

### Allegro_Module

令 $d$ 为规范基础表示的系数索引，$a(d)$ 为其基础副本，$n_i$ 为 AvgNumNeighborsNorm 实际使用的逐节点因子，则

$$
\begin{gathered}
A_{idc}^{(k)}=n_i\sum_{e:t(e)=i}\alpha Y_{ed}w_{e,a(d),c}^{(k)},\\
h_e^{(k+1)}=\operatorname{Contracter}(h_e^{(k)},A_{t(e)}^{(k)}),\\
s_e^{(k+1)}=\operatorname{latent}_k([s_e^{(0:k)}\oplus P_0h_e^{(k+1)}])
\end{gathered}
$$

实际环境权重由当前 latent 切分得到，$\alpha$ 为 MakeWeightedChannels 的固定尺度。全局或逐类型的固定平均邻居统计给出 $n_i=\bar N_i^{-\frac{1}{2}}$，已提供的有效缓存按其保存值使用。共享副本权重分支令 $w_{e,a,c}=w_{e,c}$。逐层 scalar 输出拼接后作为最终不变量特征。

该式描述第 $k$ 层如何把同一接收中心的边球谐加权汇成环境 $A$，再与各边张量 $h$ 耦合并更新标量链 $s$。$e,i,d,c$ 分别标记边、中心节点、表示系数和通道，$P_0$ 提取偶标量，$s^{(0:k)}$ 表示此前各层标量的拼接。

[Allegro_Module API](../networks/allegro.md#equitorch.nn.models.allegro.Allegro_Module)

## equitorch.nn.models.allegro.channels

### MakeWeightedChannels

令 $a$ 为规范基础副本索引，$m$ 为其表示分量，$c$ 为独立通道，$\alpha$ 为模块固定缩放，则

$$
\begin{gathered}
y_{e,a,m,c}=\alpha Y_{e,a,m}w_{e,a,c}
\end{gathered}
$$

`weight_individual_irreps=True` 时，权重按 `(channel,canonical_copy)` 展平，每个基础副本独立。设为 False 时使用共享 $w_{e,c}$。同阶的多个基础副本因此可按构造配置独立加权。

该式把每条边的方向基 $Y$ 扩展为独立通道，并用不变权重 $w$ 调整各基础副本的幅度。$e,a,m,c$ 分别标记边、副本、表示分量和通道。同一 $(a,c)$ 的所有 $m$ 共用权重，因此缩放不改变该副本的群作用。

[MakeWeightedChannels API](../networks/allegro.md#equitorch.nn.models.allegro.MakeWeightedChannels)

## equitorch.nn.models.allegro.contracter

### Contracter

$$
\begin{gathered}
y_e=\operatorname{TP}_{uuu}(x_{1,e},x_{2,\operatorname{idxs}(e)};w)
\end{gathered}
$$

该式将边行上的第一输入与由 $\operatorname{idxs}(e)$ 从第二输入选出的行做加权 CG 耦合。下标 $uuu$ 表示三端通道编号完全对齐，$w$ 控制允许的角动量与基础副本路径，而不混合独立通道。

[Contracter API](../networks/allegro.md#equitorch.nn.models.allegro.Contracter)

## equitorch.nn.models.allegro.edgeembed

### ProductTypeEmbedding

$$
\begin{gathered}
y_e=[E_{\rm center}(z_{t(e)})\oplus E_{\rm neighbor}(z_{s(e)})]\odot L(R_e)
\end{gathered}
$$

Allegro 的 `edge_index[0]` 为接收中心 $t(e)$，`edge_index[1]` 为发送邻居 $s(e)$，两端使用独立类型表。

该式把有向两端的化学信息与径向编码相乘，得到逐边不变量。$z$ 是模型类型编号，$E_{\rm center}$ 与 $E_{\rm neighbor}$ 是独立查表，$R_e$ 是径向特征，$L$ 将其投影到与两端嵌入拼接相同的宽度。

[ProductTypeEmbedding API](../networks/allegro.md#equitorch.nn.models.allegro.ProductTypeEmbedding)

## equitorch.nn.models.allegro.edgewise

### EdgewiseReduce

$$
\begin{gathered}
y_i=\frac{n_i}{\sqrt2}\operatorname{reduce}_{e:\,\mathrm{edge}[0,e]=i}x_e
\end{gathered}
$$

reduce 为 sum、mean、min 或 max，n_i 为 AvgNumNeighborsNorm 的实际标量因子。

该式把逐边值 $x_e$ 归约到第零端点中心 $i$，随后乘固定邻居归一化与双向贡献尺度。$n_i$ 是实际使用的逐节点因子，$\operatorname{reduce}$ 决定同中心边行采用何种归约，尾部特征轴保持原声明。

[EdgewiseReduce API](../networks/allegro.md#equitorch.nn.models.allegro.EdgewiseReduce)

## equitorch.nn.models.allegro.scalarembed

### TwoBodySplineScalarEmbed

$$
\begin{gathered}
y_{ec}=\sum_j W_{z_{t(e)}T+z_{s(e)},c,j}B_j(\frac{r_e}{r_c})
\end{gathered}
$$

类型对按中心类型乘类型数 $T$ 再加邻居类型编码，基函数索引为 $j$，端点沿本页的发送/接收定义。

该式按有向类型对选择一张径向权重表，将窗口基展开为边标量通道。$\frac{r_e}{r_c}$ 是归一化距离，$T$ 为类型数，$c$ 为输出通道，$j$ 为基函数编号，$W$ 的首轴是中心和邻居共同确定的类号。

[TwoBodySplineScalarEmbed API](../networks/allegro.md#equitorch.nn.models.allegro.TwoBodySplineScalarEmbed)

## equitorch.nn.models.allegro.spline

### PerClassSpline

$$
\begin{gathered}
y_{ec}=\sum_s W_{\operatorname{class}(e),c,s}B_s(r_e)
\end{gathered}
$$

该式对输入行 $e$ 的窗口基值做逐类线性组合。此处 $r_e$ 是传入的归一化标量坐标，$\operatorname{class}(e)$ 选择权重表，$s$ 是样条窗口编号，$c$ 是输出通道。求和仅发生在窗口轴。

[PerClassSpline API](../nn/scalar_conditions.md#equitorch.nn.models.allegro.spline.PerClassSpline)

## equitorch.nn.models.allegro.tensorembed

### TwoBodySphericalHarmonicTensorEmbed

$$
\begin{gathered}
b_{e,a,m}=Y^{l(a)}_m(\widehat{\mathbf r}_e),\qquad
h_{e,a,m,c}=w_{e,a,c}(s_e)b_{e,a,m}
\end{gathered}
$$

$a$ 为基础副本索引，$l(a)$ 为其角动量，同阶可包含多个副本。标量投影产生逐副本或共享通道权重，经 MakeWeightedChannels 连接同一边行上的球谐基，权重展平与共享规则沿用该组合。

该式先从边方向生成球谐基，再由边标量 $s_e$ 生成各副本与通道的幅度。$l(a)$ 是副本 $a$ 的角动量，$m$ 遍历该阶分量，权重 $w$ 在同一副本的全部 $m$ 上共享。

[TwoBodySphericalHarmonicTensorEmbed API](../networks/allegro.md#equitorch.nn.models.allegro.TwoBodySphericalHarmonicTensorEmbed)

## equitorch.nn.models.deeph2.blocks

### ELCTBlock

$$
\begin{gathered}
\begin{aligned}u_e&=G_n(L_sD_eN_n(x_s)+L_tD_eN_n(x_t)),\quad v_e=D_eN_e(h_e),\\m_e&=G_m(u_e+L_mv_e),\quad\alpha_e=\operatorname{ScatterSoftmax}(\operatorname{logits}(m_e^{(0)})),\\x^\prime&=x+\sum_{e:t(e)=i}D_e^{-1}\sum_h\alpha_{eh}\operatorname{values}(m_e)_h,\\h_e^\prime&=h_e+D_e^{-1}L_{\rm last}G_e(L_{\rm first}v_e+L_nu_e).\end{aligned}
\end{gathered}
$$

节点和边随后分别加上归一化后的全局前馈残差，N、G 分别对应实际 node/edge normalization 与标量门模块。

该式在同一边局部架中联合处理两端节点和持久边特征：$u_e$ 是节点中间量，$v_e$ 是局部边状态，$m_e$ 是节点消息。$D_e$ 负责全局到局部旋转，$h$ 在求和中标记注意力头，$\alpha_{eh}$ 对同接收节点的邻居归一化，逆旋转后分别加入节点与边残差。

[ELCTBlock API](../networks/deeph2.md#equitorch.nn.models.deeph2.blocks.ELCTBlock)

## equitorch.nn.models.deeph2.model

### DeepH2

$$
\begin{gathered}
(x^{(k+1)},h^{(k+1)})=\operatorname{ELCT}_k(x^{(k)},h^{(k)},\mathcal G),\\ H_{ij}=\operatorname{Readout}(x^{(K)},h^{(K)})_{ij},\qquad H_{ji}=H_{ij}^{\dagger}
\end{gathered}
$$

$k$ 是交互层序号，$K$ 为层数，$x^{(k)}$ 和 $h^{(k)}$ 分别是节点特征和持续更新的边特征，$\mathcal G$ 提供固定图及边几何。$\operatorname{ELCT}_k$ 同时更新两组状态。$H_{ij}$ 是第 $i$、$j$ 个原子间的轨道块，匹配的反向块 $H_{ji}$ 使用共轭转置 $\dagger$。

[DeepH2 API](../networks/deeph2.md#equitorch.nn.models.deeph2.DeepH2)

## equitorch.nn.models.equiformer_v2.gaussian_rbf

### GaussianRadialBasisLayer

$$
\begin{gathered}
B_n(r)=\frac{1}{\sqrt{2\cdot3.14159}\,s_n}\exp\!\left[-\frac{(\frac{1}{r_c}ar+b-\mu_n)^2}{2s_n^2}\right],\qquad s_n=|\sigma_n|+10^{-5}
\end{gathered}
$$

该式把标量距离 $r$ 展开为编号 $n$ 的 Gaussian 基通道。$r_c$ 是归一化半径，$a,b$ 是输入仿射参数，$\mu_n$ 和 $\sigma_n$ 分别控制各基的中心与宽度，正下界使实际宽度 $s_n$ 非零。

[GaussianRadialBasisLayer API](../networks/equiformer_v2.md#equitorch.nn.models.equiformer_v2.GaussianRadialBasisLayer)

## equitorch.nn.models.equiformer_v2.input_block

### EdgeDegreeEmbedding

$$
\begin{gathered}
h_i=\bar d^{-1}\sum_{e:t(e)=i}D(R_e)^{-1}\operatorname{Lift}_{m=0}[f_{\rm env}(r_e)\operatorname{rad\_func}(r_e,z_s,z_t)]
\end{gathered}
$$

未提供边包络时 f_env=1。

该式从边径向与类型标量生成每阶局部 $m=0$ 系数，逆旋转后累加为节点初始方向特征。$e$ 遍历以 $i$ 为接收端的边，$z_s,z_t$ 是两端类型，$\bar d$ 是固定归约除数。$\operatorname{Lift}_{m=0}$ 把轴对称系数放入局部表示。

[EdgeDegreeEmbedding API](../networks/equiformer_v2.md#equitorch.nn.models.equiformer_v2.EdgeDegreeEmbedding)

## equitorch.nn.models.equiformer_v2.model

### EquiformerV2EnergyModel

$$
\begin{gathered}
E_b=\bar N^{-1}\sum_{i:b(i)=b}L_E(x_i)_{l=0},\qquad\mathbf F_i=C_{\rm Cartesian}P_{l=1}\operatorname{force\_block}(x)_i
\end{gathered}
$$

该式分别定义图能量与独立直接力预测，二者使用不同输出网络。$b$ 是图编号，$i$ 是节点，$\bar N$ 为固定平均节点数。$P_{l=1}$ 提取向量表示，$C_{\rm Cartesian}$ 把所选系数基转换成物理 XYZ。

[EquiformerV2EnergyModel API](../networks/equiformer_v2.md#equitorch.nn.models.equiformer_v2.EquiformerV2EnergyModel)

## equitorch.nn.models.equiformer_v2.radial_function

### RadialFunction

$$
\begin{gathered}
h_0=r_e,\quad h_{k+1}=\operatorname{SiLU}(\operatorname{LayerNorm}(W_kh_k+b_k)),\quad y=W_Kh_K+b_K
\end{gathered}
$$

隐藏层是否配置 LayerNorm 按构造参数决定，输出层为实际末层线性映射。

该式将逐边径向特征 $r_e$ 映射成后续调制权重，$h_k$ 是第 $k$ 个隐藏层的标量向量。$W_k,b_k$ 是该层的通道矩阵与偏置，LayerNorm 在隐藏标量宽度上计算统计，最后一层只做线性映射。

[RadialFunction API](../networks/equiformer_v2.md#equitorch.nn.models.equiformer_v2.RadialFunction)

## equitorch.nn.models.equiformer_v2.so2_ops

### SO2_Convolution

$$
\begin{gathered}
\widetilde x^{(m),\prime}=\widetilde x^{(m)}\odot g_m(r),\quad\widetilde y^{(m)}=(A_m+iB_m)\widetilde x^{(m),\prime},\quad y^{(0)}=W_0x^{(0),\prime}+b_0
\end{gathered}
$$

径向门存在时 g 由 rad_func 生成或由调用方按已准备的权重传入，内部固定权重模式可省略径向门。

该式先用径向不变量 $g_m$ 调制频率 $m$ 的输入，再在相同频率内混合副本和通道。$\widetilde x$ 以复数记号合并余弦、正弦分量，$A_m,B_m$ 是复权重的实部和虚部。零频为实标量，可单独添加偏置。

[SO2_Convolution API](../networks/equiformer_v2.md#equitorch.nn.models.equiformer_v2.SO2_Convolution)

### SO2_Linear

$$
\begin{gathered}
y_{\alpha}^{(m)}=W_m[x_{\alpha}^{(m)}\odot g_m(r)]+\mathbf1_{m=0}b_0,\qquad\alpha\in\{\cos,\sin\}
\end{gathered}
$$

正频率的两个分量共享同一个实矩阵，未声明径向条件时 g=1。

该式对同一正频率的余弦和正弦分量应用相同实矩阵，径向门也在这两个分量之间共享。$\alpha$ 仅表示分量类别，$W_m$ 混合该频率的副本与通道，偏置 $b_0$ 只进入不变零频。

[SO2_Linear API](../networks/equiformer_v2.md#equitorch.nn.models.equiformer_v2.SO2_Linear)

## equitorch.nn.models.equiformer_v2.so3

### SO3_LinearV2

$$
\begin{gathered}
y^{(l)}_{mo}=\sum_iW^{(l)}_{oi}x^{(l)}_{mi}+\mathbf1_{l=0}b_o
\end{gathered}
$$

该式在固定角动量 $l$ 内混合输入通道，同时保持全部表示分量使用同一矩阵。此处 $i,o$ 分别是输入、输出通道编号，$m$ 是表示分量，偏置只允许作用于 $l=0$。

[SO3_LinearV2 API](../networks/equiformer_v2.md#equitorch.nn.models.equiformer_v2.SO3_LinearV2)

## equitorch.nn.models.equiformer_v2.transformer_block

### FeedForwardNetwork

$$
\begin{gathered}
y=L_2\mathcal A(L_1x;x^{(0)}),\qquad \mathcal A_{\rm grid}(u)=B\operatorname{MLP}(Au)\quad\text{（纯网格分支）}
\end{gathered}
$$

激活按配置选择谱域 Gate 或 S² 网格路径，独立标量分支按声明替换或加到 l=0。

$L_1,L_2$ 为两次逐阶通道投影，$y$ 为输出，$x^{(0)}$ 是原输入的零阶分量。启用独立标量或门时，$\mathcal A$ 同时使用 $L_1x$ 和由 $x^{(0)}$ 产生的分支。纯网格分支以 $u=L_1x$ 为输入，$A$ 合成网格、MLP 逐点混合、$B$ 回投影。

[FeedForwardNetwork API](../networks/equiformer_v2.md#equitorch.nn.models.equiformer_v2.FeedForwardNetwork)

### SO2EquivariantGraphAttention

$$
\begin{gathered}
\alpha_{eh}=\operatorname{softmax}_{e:t(e)=i}(a_h^{\mathsf T}\phi(\operatorname{Norm}(s_{eh}))),\qquad y_i=L_{\rm proj}\sum_{e:t(e)=i}D(R_e)^{-1}[\alpha_e\odot v_e]
\end{gathered}
$$

该式从局部不变特征生成每头权重，并用该权重汇聚局部表示值。$e,h$ 标记边与头，$s_{eh}$ 是该头的打分通道向量，$a_h$ 是收缩权重。$v_e$ 的全部表示分量共享对应头权重，逆旋转后按接收节点 $i$ 求和。

[SO2EquivariantGraphAttention API](../networks/equiformer_v2.md#equitorch.nn.models.equiformer_v2.SO2EquivariantGraphAttention)

### TransBlockV2

$$
\begin{gathered}
u=x+\operatorname{Drop}(\operatorname{GA}(\operatorname{Norm}_1x)),\qquad y=\operatorname{shortcut}(u)+\operatorname{Drop}(\operatorname{FFN}(\operatorname{Norm}_2u))
\end{gathered}
$$

Drop 包含所选逐图随机深度和等变随机失活，shortcut 在通道匹配时为恒等映射。

该式把注意力和节点前馈分别组织为一次预归一化残差。$x,u,y$ 是块输入、注意力更新后的中间状态和块输出，$\operatorname{GA}$ 与 $\operatorname{FFN}$ 是两条独立更新网络，$\operatorname{shortcut}$ 负责输出通道变化时的残差匹配。

[TransBlockV2 API](../networks/equiformer_v2.md#equitorch.nn.models.equiformer_v2.TransBlockV2)

## equitorch.nn.models.equiformer_v3.envelope

### PolynomialEnvelope

$$
\begin{gathered}
f(u)=1-\frac{1}{2}(p+1)(p+2)u^p+p(p+2)u^{p+1}-\frac{1}{2}p(p+1)u^{p+2},\\
u=\frac{r}{r_c},\\
f(r\ge r_c)=0
\end{gathered}
$$

该式给出距离包络，使边贡献在截止半径 $r_c$ 处归零。$u$ 是无量纲距离，$p$ 决定过渡多项式的阶数与端点平滑程度，$f$ 为逐边标量，在同一边的表示分量上共享。

[PolynomialEnvelope API](../networks/equiformer_v3.md#equitorch.nn.models.equiformer_v3.PolynomialEnvelope)

## equitorch.nn.models.equiformer_v3.input_block

### EdgeDegreeEmbedding

$$
\begin{gathered}
h_i=\bar d^{-1}\sum_{e:t(e)=i}D(R_e)^{-1}\operatorname{Lift}_{m=0}[f_{\rm env}(r_e)\operatorname{rad\_func}(r_e,z_s,z_t)]
\end{gathered}
$$

未提供边包络时 f_env=1。

该式以径向和类型特征生成轴对称局部系数，并在乘包络后逆旋转、按接收节点聚合。$f_{\rm env}$ 控制边的距离支持，$z_s,z_t$ 是端点类型，$\bar d$ 为固定邻居归约尺度，$h_i$ 是节点方向增量。

[EdgeDegreeEmbedding API](../networks/equiformer_v3.md#equitorch.nn.models.equiformer_v3.EdgeDegreeEmbedding)

## equitorch.nn.models.equiformer_v3.model

### EquiformerV3EnergyModel

$$
\begin{gathered}
E_b=\bar N^{-1}\sum_{i:b(i)=b}\operatorname{energy\_block}(x_i^{(0)}),\\
\mathbf F_i=C_{\rm Cartesian}P_{l=1}\operatorname{force\_block}(x)_i,\\
\sigma_b=\operatorname{stress\_block}(x)_b
\end{gathered}
$$

该式展示共享主干上的三种独立物理读出：零阶节点贡献生成图能量，$l=1$ 生成直接力，应力头生成逐图张量。$i,b$ 标记节点和图，$\bar N$ 是固定能量除数，$P$ 与 $C_{\rm Cartesian}$ 分别执行表示提取及系数基到 XYZ 的转换。

[EquiformerV3EnergyModel API](../networks/equiformer_v3.md#equitorch.nn.models.equiformer_v3.EquiformerV3EnergyModel)

### EquiformerV3GradientModel

$$
\begin{gathered}
\mathbf F_i=-\frac{\partial E}{\partial\mathbf r_i},\qquad\sigma_b=|\det C_b|^{-1}\frac{\partial E}{\partial\epsilon_b}
\end{gathered}
$$

该式从实际报告能量 $E$ 的几何导数得到保守力与应力。$\mathbf r_i$ 是节点位置，$\epsilon_b$ 是图 $b$ 的应变，$C_b$ 是行晶胞矩阵，绝对行列式给出体积。求导目标包含能量模型自身的固定归一化尺度。

[EquiformerV3GradientModel API](../networks/equiformer_v3.md#equitorch.nn.models.equiformer_v3.EquiformerV3GradientModel)

## equitorch.nn.models.equiformer_v3.radial_function

### RadialFunction

$$
\begin{gathered}
h_0=r_e,\quad h_{k+1}=\operatorname{SiLU}(\operatorname{LayerNorm}(W_kh_k+b_k)),\quad y=W_Kh_K+b_K
\end{gathered}
$$

隐藏层是否配置 LayerNorm 按构造参数决定，输出层为实际末层线性映射。

该式用标量 MLP 从逐边径向编码产生门参数，$k$ 标记隐藏层而非角动量。$W_k,b_k$ 混合标量通道，隐藏层执行归一化与 SiLU，末层输出按后续 degree 或频率参数计划解释。

[RadialFunction API](../networks/equiformer_v3.md#equitorch.nn.models.equiformer_v3.RadialFunction)

## equitorch.nn.models.equiformer_v3.so2_ops

### SO2Linear

$$
\begin{gathered}
\widetilde y^{(m)}=(A_m+iB_m)\widetilde x^{(m)},\quad\widetilde x^{(m)}=x_{\cos}^{(m)}+ix_{\sin}^{(m)},\qquad y^{(0)}=W_0x^{(0)}+b_0
\end{gathered}
$$

每个频率的角动量副本及通道组成矩阵轴，可选的额外零频率输出从 m=0 仿射结果切分。

该式给出同频复线性映射，允许余弦和正弦分量相互混合。$A_m,B_m$ 作用于频率 $m$ 的全部角阶副本及通道，$W_0,b_0$ 处理零频。额外打分或激活标量也从零频仿射输出切分。

[SO2Linear API](../networks/equiformer_v3.md#equitorch.nn.models.equiformer_v3.SO2Linear)

### SO2MLinear

$$
\begin{gathered}
\begin{pmatrix}y_{\cos}^{(m)}\\y_{\sin}^{(m)}\end{pmatrix}=\begin{pmatrix}A_m&-B_m\\B_m&A_m\end{pmatrix}\begin{pmatrix}x_{\cos}^{(m)}\\x_{\sin}^{(m)}\end{pmatrix},\qquad m>0
\end{gathered}
$$

副本和通道组成矩阵输入输出轴。

该式是复乘法在实余弦、正弦基中的分块矩阵形式。$m>0$ 固定当前频率，$A_m$ 混合同相分量，$B_m$ 以相反符号混合两种分量。每个矩阵轴同时包含角阶副本和独立通道。

[SO2MLinear API](../networks/equiformer_v3.md#equitorch.nn.models.equiformer_v3.SO2MLinear)

## equitorch.nn.models.equiformer_v3.so3

### SO3_Linear

$$
\begin{gathered}
y^{(l)}_{mo}=\sum_iW^{(l)}_{oi}x^{(l)}_{mi}+\mathbf1_{l=0}b_o
\end{gathered}
$$

该式在每个 $l$ 块内做通道线性映射，$m$ 维度上的共享保证 SO(3) 作用与该映射交换。求和指标 $i$ 是输入通道，$o$ 为输出通道，$l=0$ 的平凡表示可以带独立偏置。

[SO3_Linear API](../networks/equiformer_v3.md#equitorch.nn.models.equiformer_v3.SO3_Linear)

## equitorch.nn.models.equiformer_v3.stress_block

### EquivariantGraphAttentionStressHead

$$
\begin{gathered}
\sigma_b=\operatorname{Reconstruct}\!\left[\frac{1}{N_b}\sum_{i:b(i)=b}P_{l\le2}\operatorname{GA}(x)_i\right]
\end{gathered}
$$

重建只消费 $l=0,2$。系数基由 `coefficient_basis` 声明，可选 `native` 或 `cyclic`。

该式先对注意力输出的低阶系数取逐图均值，再重建笛卡尔对称应力。$N_b$ 是图 $b$ 的节点数，$P_{l\le2}$ 取前三级系数，其中重建只使用 $l=0,2$。恢复矩阵须与实际 native/cyclic 输入基匹配。

[EquivariantGraphAttentionStressHead API](../networks/equiformer_v3.md#equitorch.nn.models.equiformer_v3.EquivariantGraphAttentionStressHead)

### FeedForwardNetworkStressHead

$$
\begin{gathered}
\sigma_b=\operatorname{Reconstruct}\!\left[\frac{1}{N_b}\sum_{i:b(i)=b}P_{l\le2}\operatorname{FFN}(x)_i\right]
\end{gathered}
$$

重建只消费 $l=0,2$。系数基由 `coefficient_basis` 声明，可选 `native` 或 `cyclic`。

该式将节点 FFN 产生的标量和四极矩按图平均，组合成对称应力张量。$i$ 为节点，$b(i)$ 为其所属图，$N_b$ 为实际节点计数。$\operatorname{Reconstruct}$ 读取与所声明系数基匹配的 $l=0,2$ 部分。

[FeedForwardNetworkStressHead API](../networks/equiformer_v3.md#equitorch.nn.models.equiformer_v3.FeedForwardNetworkStressHead)

## equitorch.nn.models.equiformer_v3.transformer_block

### EquivariantGraphAttention

设 $z_{eh}$ 为经 softcap 处理的 logits，$c_e$ 为边包络，$m_{ih}$ 为接收组内分离梯度的最大值。令 $d_{\rm exp}$、$d_{\rm weight}$ 分别表示指数和归一化权重位置的 dropout，计算

$$
\begin{aligned}
 q_{eh}&=d_{\rm exp}\!\left[c_e\exp(z_{eh}-m_{t(e),h})\right],\\
 \alpha_{eh}&=\frac{q_{eh}}{\sum_{f:t(f)=t(e)}q_{fh}+\epsilon},\qquad
 \beta_{eh}=d_{\rm weight}[c_e\alpha_{eh}],\\
 y_i&=L_{\rm proj}\sum_{e:t(e)=i}D(R_e)^{-1}[\beta_e\odot v_e].
\end{aligned}
$$

未提供包络权重时 $c_e=1$。epsilon 加在最大值平移后的指数坐标中，默认值为 $10^{-16}$，分母为零的合法组返回零权重。标量打分和等变值由局部 SO(2) 投影和配置激活生成，形状与随机位置见[V3注意力](../networks/equiformer_v3.md#attention)。

该式同时在指数归一化和最终值权重中引入边包络，并保留两个不同位置的 dropout。$e,f$ 都是边编号，$h$ 是头编号，$\alpha$ 是归一化权重而 $\beta$ 是实际施加到值上的乘数，$L_{\rm proj}$ 在节点聚合后混合值通道。

[EquivariantGraphAttention API](../networks/equiformer_v3.md#equitorch.nn.models.equiformer_v3.EquivariantGraphAttention)

### FeedForwardNetwork

$$
\begin{gathered}
y=L_2\mathcal A(L_1x;x^{(0)}),\qquad \mathcal A_{\rm grid}(u)=B\operatorname{MLP}(Au)\quad\text{（纯网格分支）}
\end{gathered}
$$

激活按配置选择谱域 Gate 或 S² 网格路径，独立标量分支按声明替换或加到 l=0。

$L_1,L_2$ 为两次逐阶通道投影，$x^{(0)}$ 是原输入的零阶分量。$\mathcal A$ 在独立标量、门或 `gates2` 配置下另外使用该分量，纯网格配置只使用 $u=L_1x$。$A,B$ 分别为网格合成和分析矩阵，MLP 在各采样点上求值，$y$ 为最终输出。

[FeedForwardNetwork API](../networks/equiformer_v3.md#equitorch.nn.models.equiformer_v3.FeedForwardNetwork)

### TransBlockV3

$$
\begin{gathered}
u=x+\operatorname{Drop}(\operatorname{GA}(\operatorname{Norm}_1x)),\qquad y=\operatorname{shortcut}(u)+\operatorname{Drop}(\operatorname{FFN}(\operatorname{Norm}_2u))
\end{gathered}
$$

Drop 包含所选逐图随机深度和等变随机失活，shortcut 在通道匹配时为恒等映射。

该式表示注意力和 FFN 两次独立的预归一化残差，$u$ 为两者之间的节点状态。Drop 为所声明随机正则，捷径在输入输出通道不同时执行逐阶线性，因此残差两项始终具有相同表示和通道形状。

[TransBlockV3 API](../networks/equiformer_v3.md#equitorch.nn.models.equiformer_v3.TransBlockV3)

## equitorch.nn.models.esen.backbone

### ESENBackbone

$$
\begin{gathered}
h_0=\operatorname{degree\_embedding}(\operatorname{embedding}(Z)),\quad h_{k+1}=\operatorname{block}_k(h_k),\quad x=\operatorname{norm}(h_K)
\end{gathered}
$$

该式说明节点状态从原子序数 $Z$ 的零阶嵌入与几何度嵌入开始，经过 $K$ 个块后执行末端归一化。$k$ 是层号，$h_k$ 为全局球面节点系数，$x$ 是供独立读出头使用的最终状态。

[ESENBackbone API](../networks/esen.md#equitorch.nn.models.esen.ESENBackbone)

### EdgeDegreeEmbedding

$$
\begin{gathered}
x_i^\prime=x_i+\frac{1}{\bar d}\sum_{e:t(e)=i}D(R_e)^{-1}\operatorname{Lift}_{m=0}(\operatorname{radial}(r_e))
\end{gathered}
$$

该式以轴对称径向系数构造节点几何增量，并加到已有类型嵌入 $x_i$。$D(R_e)^{-1}$ 将局部 $m=0$ 提升恢复到全局系数，$\bar d$ 是固定缩放除数，同一接收节点的各边贡献相加。

[EdgeDegreeEmbedding API](../networks/esen.md#equitorch.nn.models.esen.backbone.EdgeDegreeEmbedding)

## equitorch.nn.models.esen.blocks

### ESENBlock

$$
\begin{gathered}
h=x+\operatorname{edge\_wise}(\operatorname{norm}_1(x)),\qquad y=h+\operatorname{atom\_wise}(\operatorname{norm}_2(h))
\end{gathered}
$$

该式把边消息和节点前馈拆成两个残差单元。$x,h,y$ 依次为输入、消息残差后的状态和输出。两次 norm 的参数独立，edge_wise 交换图邻居信息，atom_wise 只在每个节点内部混合特征。

[ESENBlock API](../networks/esen.md#equitorch.nn.models.esen.ESENBlock)

### Edgewise

$$
\begin{gathered}
m_e=D_e^{-1}L_2^{\rm SO(2)}\mathcal A\!\left(L_1^{\rm SO(2)}P_MD_e[x_s\oplus x_t];r_e\right),\quad y_i=\sum_{e:t(e)=i}f_{\rm env}(r_e)m_e
\end{gathered}
$$

该式先把两端节点通道拼接后旋入局部架，限制频率，再经两次 SO(2) 映射产生边消息。$P_M$ 保留 $|m|\le M$，$r_e$ 在局部网络中代表径向条件，$f_{\rm env}$ 是距离包络，消息旋回后向接收端 $i$ 求和。

[Edgewise API](../networks/esen.md#equitorch.nn.models.esen.blocks.Edgewise)

### GridOperation

$$
\begin{gathered}
y=P_{\rm out}\,\operatorname{network}(P_{\rm in}x,s)
\end{gathered}
$$

$x,y$ 是输入和输出系数。$P_{\rm in},P_{\rm out}$ 只做 m_block 与 l_major 之间的存储置换。$s$ 是可选独立标量。球面合成、逐采样点的通道运算和分析由 network 内部完成，固定基变换吸收入其投影矩阵。

[GridOperation API](../networks/esen.md#equitorch.nn.models.esen.blocks.GridOperation)

## equitorch.nn.models.esen.denoising

### ESENDeNSBackbone

$$
\begin{gathered}
h_0=\operatorname{embedding}(Z)+\operatorname{ForceEmbedding}(M\mathbf F),\qquad h_{k+1}=\operatorname{block}_k(h_k)
\end{gathered}
$$

该式把元素类型与力条件共同加入初始节点，再沿普通主干块更新。$Z$ 是原子序数，$\mathbf F$ 是物理 XYZ 力，$M$ 是逐节点噪声掩码。力嵌入内部由方向球谐、模长和逐阶投影组成，掩码按其既定位置应用。

[ESENDeNSBackbone API](../networks/esen.md#equitorch.nn.models.esen.ESENDeNSBackbone)

### ESENDeNSModel

$$
\begin{gathered}
\operatorname{output}=\operatorname{ESENDeNSReadout}(\operatorname{ESENDeNSBackbone}(\mathcal G,\mathbf F,M))
\end{gathered}
$$

该式表示去噪模型先计算带力条件的共享主干，再交给独立 DeNS 读出组合。$\mathcal G$ 为准备后的图字段，$\mathbf F$ 和 $M$ 为逐节点连续力条件及离散掩码，最终输出的能量/力分支由读出模式决定。

[ESENDeNSModel API](../networks/esen.md#equitorch.nn.models.esen.ESENDeNSModel)

### ESENDeNSReadout

$$
\begin{gathered}
\mathbf f_{\rm denoise}=C_{\rm Cartesian}P_{l=1}L(x),\qquad\mathbf f_{\rm out}=M\mathbf f_{\rm denoise}+(1-M)\mathbf f_{\rm physical}
\end{gathered}
$$

该选择式对应去噪模式且提供 noise_mask，普通模式返回物理力，无掩码的去噪模式使用全部去噪向量。 gradient 去噪位置模式将用于导数和返回的能量置零。

该式从全局 $l=1$ 系数生成去噪向量，并按逐节点布尔掩码选择训练位置的输出分支。$L$ 为独立逐阶线性，$P_{l=1}$ 提取向量块，$C_{\rm Cartesian}$ 恢复 XYZ。同一节点的三个笛卡尔分量共享 $M$。

[ESENDeNSReadout API](../networks/esen.md#equitorch.nn.models.esen.ESENDeNSReadout)

## equitorch.nn.models.esen.model

### ESENHydraModel

$$
\begin{gathered}
h=\operatorname{backbone}(\mathcal G),\qquad \operatorname{output}_k=\operatorname{head}_k(h)
\end{gathered}
$$

该式说明多个具名输出头复用同一次主干计算得到的特征 $h$。$k$ 在此是头编号而非消息层号，各 head 拥有自己的参数和物理输出域，导数头仍共享这一主干的几何计算图。

[ESENHydraModel API](../networks/esen.md#equitorch.nn.models.esen.ESENHydraModel)

### ESENModel

$$
\begin{gathered}
\operatorname{output}(\mathcal G)=\operatorname{readout}(\operatorname{backbone}(\mathcal G))
\end{gathered}
$$

该式把模型分成图到隐藏状态的 backbone 和隐藏状态到物理量的 readout。$\mathcal G$ 包含节点、拓扑与连续几何字段，二者的连接点是同一份规范球面节点系数及所需几何计算图。

[ESENModel API](../networks/esen.md#equitorch.nn.models.esen.ESENModel)

### ESENReadout

$$
\begin{gathered}
E_b=\sum_{i:b(i)=b}\operatorname{energy\_block}(x_i^{(0)}),\quad\mathbf F_i=-\frac{\partial E}{\partial\mathbf r_i},\quad\sigma_b=\frac{1}{|\det C_b|}\frac{\partial E}{\partial\epsilon_b}
\end{gathered}
$$

gradient 模式对能量求导，direct/force 模式用 l=1 线性读出笛卡尔力，mean 输出将总能量除以原子数。

该式在 gradient 模式下先求图能量，再对位置和应变求导。$x_i^{(0)}$ 是节点零阶通道，$b(i)$ 为图归属，$C_b$ 为晶胞，$\epsilon_b$ 为应变。直接力模式使用独立向量头，不能把其输出替换为这里的能量梯度。

[ESENReadout API](../networks/esen.md#equitorch.nn.models.esen.ESENReadout)

## equitorch.nn.models.esen.radial

### EnvelopedBesselBasis

$$
\begin{gathered}
R_n(r)=f_{\rm envelope}(r)\sqrt{\frac{2}{r_c^3}}\,
       \frac{\sin(\frac{1}{r_c}\omega_n r)}{\frac{r}{r_c}}
\end{gathered}
$$

$\omega_n$ 为当前保存的无量纲可训练频率，$r_c$ 为物理截断半径。若改用物理频率 $\omega_n^{\rm phys}=\frac{\omega_n}{r_c}$，对应的 $\frac{1}{r}\sin(\omega_n^{\rm phys}r)$ 前因子为 $\sqrt{\frac{2}{r_c}}$。

该式把正距离 $r$ 编码为具有平滑包络的 Bessel 通道。$n$ 标记径向基，$\omega_n$ 是当前无量纲频率，$\frac{r}{r_c}$ 是无量纲输入，前置幂次尺度确定不同截止半径下的输出归一化。

[EnvelopedBesselBasis API](../networks/esen.md#equitorch.nn.models.esen.EnvelopedBesselBasis)

### GaussianSmearing

$$
\begin{gathered}
B_n(r)=\exp[a(r-\mu_n)^2]
\end{gathered}
$$

该式用固定中心与宽度展开标量距离。$n$ 是基函数通道，$\mu_n$ 是中心，负系数 $a$ 控制 Gaussian 衰减。每个边距离独立产生一整行基值。

[GaussianSmearing API](../networks/esen.md#equitorch.nn.models.esen.radial.GaussianSmearing)

## equitorch.nn.models.esen.rank2

### ESENRank2Head

$$
\begin{gathered}
u_e=\operatorname{Norm}\!\left(\sum_{l,m}x_{t(e),mc}^{(l)}Y^l_m(\widehat{\mathbf r}_e)\right),\\
s=\operatorname{Aggregate}(\operatorname{MLP}_0(u_e)),\\
q_m=\operatorname{Aggregate}(\operatorname{MLP}_2(u_eY^2_m)),\\
T=\operatorname{Reconstruct}(s,q)
\end{gathered}
$$

此式对应 decompose 模式，非分解模式以 u_e(r_e⊗r_e) 经标量 MLP 和节点/图归约生成张量。MLP 位于边级或节点级由 edge_level_mlp 声明。

该式把边球谐与节点系数收缩为通道量 $u_e$，再分别形成标量 $s$ 和五个四极矩分量 $q_m$，最后恢复张量 $T$。$l,m,c$ 为角阶、表示分量和通道，Aggregate 包含实际节点及图归约。逐分量非线性 MLP 一般不保持四极矩的旋转作用律，线性重建不能消除该缺陷。

[ESENRank2Head API](../networks/esen.md#equitorch.nn.models.esen.ESENRank2Head)

## equitorch.nn.models.esen.so2

### ESENSO2Convolution

$$
\begin{gathered}
\widetilde x^{(m),\prime}=\widetilde x^{(m)}\odot g_m(r),\quad\widetilde y^{(m)}=(A_m+iB_m)\widetilde x^{(m),\prime},\quad y^{(0)}=W_0x^{(0),\prime}+b_0
\end{gathered}
$$

径向门存在时 g 由 rad_func 生成或由调用方按已准备的权重传入，内部固定权重模式可省略径向门。

该式对每个局部频率执行径向输入门和复线性映射，是 eSEN 双卷积中的基本单元。$\widetilde x^{(m)}$ 合并余弦与正弦，$A_m,B_m$ 混合相同频率的阶副本及通道，$b_0$ 只进入零频。

[ESENSO2Convolution API](../networks/esen.md#equitorch.nn.models.esen.ESENSO2Convolution)

## equitorch.nn.models.fairchem.dataset_head

### DatasetExpertHead

数据集标签选择头部参数的one-hot专家系数。$a_{bp}$ 为图b选择专家p的系数，输出再按数据集命名空间选择图行或节点行。

$$
 y_{b,d}=\mathbf1_{\operatorname{dataset}(b)=d}\operatorname{head}_{W_b}(h)_b,
 \qquad W_b=\sum_pa_{bp}W_p.
$$

节点掩码按所属图广播。导出实例对选定命名空间求值，其余命名空间按约定填NaN。

该式按图的数据集标签选择专家参数，再将结果写入对应数据集命名空间。$b,d,p$ 分别为图、数据集名和专家编号，$a_{bp}$ 是 one-hot 路由系数。$W_b$ 是实际执行的混合矩阵，节点输出的掩码按图归属广播。

[DatasetExpertHead API](../networks/fairchem.md#equitorch.nn.models.fairchem.DatasetExpertHead)

### DatasetSharedHead

各数据集消费同一组头参数W，其可训练性由实际参数声明，标签控制输出行掩码。

$$
 y_{b,d}=\mathbf1_{\operatorname{dataset}(b)=d}\operatorname{head}_{W}(h)_b.
$$

图与节点行使用声明的output_domains，命名空间和导出规则见[数据集读出](../networks/fairchem.md#datasets)。

该式让所有数据集共享同一套头参数 $W$，标签只决定输出行进入哪个命名空间。$b$ 是图编号，$d$ 是数据集名，指示函数在未选择行取零，节点行则使用其所属图的同一选择。

[DatasetSharedHead API](../networks/fairchem.md#equitorch.nn.models.fairchem.DatasetSharedHead)

## equitorch.nn.models.fairchem.dataset_model

### DatasetExpertModel

$$
 h=\operatorname{backbone}(\mathcal G),\qquad
 y=\operatorname{head}(\mathcal G,h).
$$

数据集标签属于图输入，输出域、参数选择和几何导数目标按注册头的配置求值。该组合连接一次主干与一个具名读出，具体物理目标由相应头条目定义。

该式把一次主干求值与一个数据集读出组合连接起来。$\mathcal G$ 同时携带几何、图归属和数据集标签，$h$ 是共享隐藏状态，头部按自身配置选择参数、输出命名与图/节点行域。

[DatasetExpertModel API](../networks/fairchem.md#equitorch.nn.models.fairchem.DatasetExpertModel)

## equitorch.nn.models.fairchem.embedding

### ChgSpinEmbedding

$$
\begin{gathered}
E(q)=\begin{cases}[\sin(2\pi Wq),\cos(2\pi Wq)],&\mathrm{pos\_emb},\\Wq+b,&\mathrm{lin\_emb},\\T[q],&\mathrm{rand\_emb}.\end{cases}
\end{gathered}
$$

自旋的位置编码在 q=0 时置零，线性自旋编码先将零值替换为 -100，类别编码消费已准备的整数编号。

该式列出连续周期编码、连续线性编码和离散类别查表三种标量条件表示。$q$ 是单个图的电荷或自旋条件，$W,b$ 为学习参数，$T$ 为类别表。sin/cos 的拼接轴是输出通道轴，不是空间向量分量。

[ChgSpinEmbedding API](../nn/scalar_conditions.md#equitorch.nn.models.fairchem.embedding.ChgSpinEmbedding)

### EdgeDegreeEmbedding

$$
\begin{gathered}
x_i^\prime=x_i+\bar d^{-1}\sum_{e:t(e)=i}D(R_e)^{-1}\operatorname{Lift}_{m=0}(\operatorname{rad\_func}(r_e,z_s,z_t))
\end{gathered}
$$

该式将径向与类型条件生成的局部零频系数逆旋转，并作为增量加入节点。$i$ 为接收节点，$e$ 为其入边，$z_s,z_t$ 是有序类型标签，$\bar d$ 是固定缩放。调用方传入的逆矩阵可已包含边包络。

[EdgeDegreeEmbedding API](../networks/fairchem.md#equitorch.nn.models.fairchem.EdgeDegreeEmbedding)

## equitorch.nn.models.fairchem.escn_md

### GradRegressConfig

$$
\begin{gathered}
\mathbf F=\begin{cases}f_{\rm direct}(h),&\mathrm{direct\_forces},\\-\nabla_{\mathbf r}E,&\mathrm{forces},\end{cases}\qquad\sigma=\frac{1}{V}\frac{\partial E}{\partial\epsilon},\quad H=\nabla_{\mathbf r}^2E
\end{gathered}
$$

配置决定请求哪些物理输出及是否使用直接预测分支，具体模型按该开关执行。

该式说明回归配置选择直接预测还是能量导数，并决定是否请求应力与 Hessian。$h$ 为主干系数，$E$ 为相应物理导数目标，$\epsilon$ 为应变，$V$ 为体积，$H$ 在此为位置能量 Hessian而非 Hamiltonian。

[GradRegressConfig API](../networks/fairchem.md#equitorch.nn.models.fairchem.GradRegressConfig)

### eSCNMDBackbone

$$
\begin{gathered}
h_0=\operatorname{degree\_embedding}(\operatorname{embedding}(Z,c)),\\
h_{k+1}=\operatorname{balance\_channels}(\operatorname{block}_k(h_k)),\\
x=\operatorname{norm}(h_K)
\end{gathered}
$$

该式概括 UMA 节点的初始化、逐块更新、通道总和校正与末端归一化。$Z,c$ 是原子序数与图级不变条件，$k$ 为残差块号。balance_channels 在每图的指定零阶通道上施加电荷/自旋总和约束。

[eSCNMDBackbone API](../networks/fairchem.md#equitorch.nn.models.fairchem.eSCNMDBackbone)

## equitorch.nn.models.fairchem.escn_md_block

### Edgewise

$$
\begin{gathered}
y_i=\sum_{e:t(e)=i}D(R_e)^{-1}L_2^{\rm SO(2)}\mathcal A\!\left(L_1^{\rm SO(2)}P_MD(R_e)[x_s\oplus x_t];r_e\right)
\end{gathered}
$$

包络可吸收入逆旋转矩阵，检查点分块按边域分割再对节点输出求和。

该式在边局部坐标中处理拼接的两端特征，再逆旋转并累加节点消息。$P_M$ 是频率截断，$L_1,L_2$ 是局部 SO(2) 通道映射，$r_e$ 为径向标量条件。逆向矩阵可包含边包络，不能再当成无权重的纯旋转。

[Edgewise API](../networks/fairchem.md#equitorch.nn.models.fairchem.Edgewise)

### GridAtomwise

$$
\begin{gathered}
y=B\operatorname{grid\_mlp}(Ax)
\end{gathered}
$$

该式通过球面网格在每个节点内部执行通道 MLP。$A$ 把带限系数 $x$ 合成为采样值，$B$ 将网格输出分析回系数，grid_mlp 混合通道而不混合节点。有限求积的误差由网格与非线性共同决定。

[GridAtomwise API](../networks/fairchem.md#equitorch.nn.models.fairchem.GridAtomwise)

### SpectralAtomwise

$$
\begin{gathered}
y=L_2\operatorname{Gate}(L_1x;\operatorname{scalar\_mlp}(x^{(0)}))
\end{gathered}
$$

该式在谱域用两层逐阶线性更新节点，高阶门由原输入零阶 $x^{(0)}$ 生成。$L_1,L_2$ 在相同角阶内混合通道，Gate 对同阶全部表示分量使用同一实门，因而无需球面采样。

[SpectralAtomwise API](../networks/fairchem.md#equitorch.nn.models.fairchem.SpectralAtomwise)

### eSCNMD_Block

$$
\begin{gathered}
u=x+\operatorname{edge\_wise}(\operatorname{norm}_1(x)+\operatorname{Lift}_0c_{\rm system}),\qquad y=u+\operatorname{atom\_wise}(\operatorname{norm}_2u)
\end{gathered}
$$

该式把图条件 $c_{\rm system}$ 在消息分支前注入节点零阶，并保留消息与前馈两次残差。$\operatorname{Lift}_0$ 只写平凡标量块，$u$ 是边消息后的全局节点状态，第二个 norm 与第一个 norm 参数独立。

[eSCNMD_Block API](../networks/fairchem.md#equitorch.nn.models.fairchem.eSCNMD_Block)

## equitorch.nn.models.fairchem.escn_moe

### eSCNMDMoeBackbone

$$
\begin{gathered}
a_b=\operatorname{router}(Z_b,q_b,s_b,d_b),\quad W_b^{(k)}=\sum_pa_{bp}W_p^{(k)},\quad h_{k+1}=\operatorname{block}_k(h_k;W_b^{(k)})
\end{gathered}
$$

该式先根据每个系统的元素/组成及图条件生成专家系数，再在权重空间混合各层参数。$b,p,k$ 为系统、专家和层编号，$q_b,s_b,d_b$ 分别表示电荷、自旋和数据集条件。同一系统的相关行共享 $W_b^{(k)}$。

[eSCNMDMoeBackbone API](../networks/fairchem.md#equitorch.nn.models.fairchem.eSCNMDMoeBackbone)

## equitorch.nn.models.fairchem.expert_merge

### ExpertMergeGuard

$$
\begin{gathered}
c(\mathcal D)=c_{\rm exported},\qquad W_{\rm merged}=\sum_pa_p(c_{\rm exported})W_p
\end{gathered}
$$

验证当前输入的电荷、自旋、数据集及组成等路由条件与导出条件一致，按来源策略检查实际组成或组成比例。

该式描述固定路由条件的专家导出：只有当前条件与导出条件相同时，合并矩阵才代表原路由函数。$c(\mathcal D)$ 汇集实际使用的条件与组成约束，$a_p$ 为这些条件下的专家系数，$W_p$ 为专家参数。

[ExpertMergeGuard API](../networks/fairchem.md#equitorch.nn.models.fairchem.expert_merge.ExpertMergeGuard)

## equitorch.nn.models.fairchem.heads

### Linear_Energy_Head

$$
\begin{gathered}
E_b=\operatorname{reduce}_{i:b(i)=b}\operatorname{energy\_block}(x_i^{(0)})
\end{gathered}
$$

该式把节点零阶通道映射为原子标量贡献，再按图归约能量。$i$ 是节点，$b(i)$ 是图归属，energy_block 只处理零阶通道。reduce 决定 sum 或以实际节点数归一化的 mean。

[Linear_Energy_Head API](../networks/fairchem.md#equitorch.nn.models.fairchem.Linear_Energy_Head)

### Linear_Force_Head

$$
\begin{gathered}
\mathbf F_i=C_{\rm Cartesian}P_{l=1}L(x_i)
\end{gathered}
$$

该式从完整节点系数直接预测物理向量。$L$ 是逐阶通道投影，$P_{l=1}$ 取三维向量表示，$C_{\rm Cartesian}$ 按规定系数基恢复 XYZ。该头与能量梯度路线具有不同参数与物理约束。

[Linear_Force_Head API](../networks/fairchem.md#equitorch.nn.models.fairchem.Linear_Force_Head)

### MLP_EFS_Head

先把节点零阶映射为原子贡献，并区分未归一化能量与报告能量

$$
 E_b^{part}=\sum_{i\in b}\operatorname{MLP}(x_i^{(0)}),\qquad
 E_b^{report}=E_b^{part}\ \mathrm{或}\ \frac{E_b^{part}}{n_b}.
$$

$b$ 是图，$i$ 是节点，$n_b$ 是该图的节点数。MLP 读取节点零阶特征 $x_i^{(0)}$，沿图求和得到导数所用的 $E_b^{\rm part}$，报告能量 $E_b^{\rm report}$ 可选求和或平均。

sum/mean决定报告值，物理导数始终采用未除节点数的能量。对声明的力与应力配置，求导目标为

$$
 F_i=-\frac{\partial\sum_bE_b^{part}}{\partial r_i},\qquad
 \sigma_b=\frac{1}{V_b}\frac{\partial\sum_qE_q^{part}}{\partial\epsilon_b}.
$$

标量报告、位置力、应力及其图寿命见[独立物理头](../networks/fairchem.md#readout)。

这两组式子区分图能量的报告值和求导目标，防止 mean 归约改变物理导数的尺度。$n_b$ 为图节点数，$E_b^{part}$ 为未归一化原子贡献和，$i,b,q$ 分别是节点与图编号，$V_b$ 和 $\epsilon_b$ 为体积及图应变。

[MLP_EFS_Head API](../networks/fairchem.md#equitorch.nn.models.fairchem.MLP_EFS_Head)

## equitorch.nn.models.fairchem.layer_norm

### EquivariantDegreeLayerScale

$$
\begin{gathered}
y^{(l)}_{mc}=\gamma_{lc}x^{(l)}_{mc},\qquad\gamma_{0c}^{\rm init}=1,\quad\gamma_{lc}^{\rm init}=(sl)^{-\frac{1}{2}}\quad(l>0)
\end{gathered}
$$

实际前向使用保存的 affine_weight，每个阶和通道独立。

该式以每阶、每通道的实参数缩放节点系数。$l,m,c$ 分别是角阶、表示分量和通道，$s$ 是初始化尺度参数。同一 $(l,c)$ 的全部 $m$ 共享 $\gamma_{lc}$，其初值不等于训练后的实际值。

[EquivariantDegreeLayerScale API](../networks/fairchem.md#equitorch.nn.models.fairchem.EquivariantDegreeLayerScale)

## equitorch.nn.models.fairchem.model

### FairchemEnergyModel

$$
\begin{gathered}
E_b=\operatorname{reduce}_{i:b(i)=b}\operatorname{energy\_block}(x_i^{(0)}),\qquad\mathbf F_i=C_{\rm Cartesian}P_{l=1}\operatorname{direct\_force\_head}(x_i)
\end{gathered}
$$

能量 reduce 为 sum 或 mean，直接力按 direct_forces 配置启用。

该式连接图能量归约和可选独立向量头，两种输出共享主干但不共享读出参数。$x_i^{(0)}$ 为零阶通道，$P_{l=1}$ 为向量块提取，$C_{\rm Cartesian}$ 恢复物理坐标，图编号由 $b(i)$ 给出。

[FairchemEnergyModel API](../networks/fairchem.md#equitorch.nn.models.fairchem.FairchemEnergyModel)

### FairchemGradientModel

模型先准备位置及所需晶胞的AD，再连接主干和MLP_EFS_Head。采用该头定义的$E^{part}$，令$E_{total}^{part}=\sum_bE_b^{part}$，配置的物理量为

$$
 \begin{aligned}
 F_i&=-\frac{\partial E_{total}^{part}}{\partial r_i},\\
 \sigma_b&=|\det A_b|^{-1}\frac{\partial E_{total}^{part}}{\partial\epsilon_b},\\
 H_{ij}&=\frac{\partial^2E_{total}^{part}}{\partial r_i\partial r_j}.
 \end{aligned}
$$

mean归约作用于返回能量，几何导数的标量目标仍为上述未归一化和。

该式把未归一化标量目标 $E_{total}^{part}$ 连接到位置力、应力和位置 Hessian。$i,j$ 指节点位置自由度，$b$ 指图，$A_b$ 是晶胞，$\epsilon_b$ 是应变。Hessian 的两端各带一个位置向量轴。

[FairchemGradientModel API](../networks/fairchem.md#equitorch.nn.models.fairchem.FairchemGradientModel)

## equitorch.nn.models.fairchem.mole

### MOLE

$$
\begin{gathered}
y_n=\left(\sum_pa_{b(n),p}W_p\right)x_n+b
\end{gathered}
$$

该式对当前输入行 $n$ 应用其所属系统的专家混合矩阵，偏置 $b$ 在专家间共享。$p$ 是专家编号，$a_{b(n),p}$ 为系统系数，$b(n)$ 在此表示行到系统的路由，不能与末尾偏置符号混淆。

[MOLE API](../networks/fairchem.md#equitorch.nn.models.fairchem.MOLE)

### MOLEDGL

$$
\begin{gathered}
y_n=x_n\left(\sum_pa_{b(n),p}W_p\right)^{\mathsf T}+b
\end{gathered}
$$

该式以行向量存储的输入右乘混合矩阵的转置，实现与输出优先权重相同的线性函数。$n$ 是当前路由行，$p$ 是专家，$a_{b(n),p}$ 在系统内共享，末尾 $b$ 是不随专家变化的输出偏置。

[MOLEDGL API](../networks/fairchem.md#equitorch.nn.models.fairchem.MOLEDGL)

### MOLEGlobals

$$
\begin{gathered}
\mathcal R=(A,\{n_b\}_{b=1}^B,o),\quad A\in\mathbb R^{B\times P},\quad g_b=\sum_{q<b}n_q
\end{gathered}
$$

该式把一次执行的专家系数、连续行计数和当前块偏移保存为路由元数据。$A$ 的轴为系统 $B$ 与专家 $P$，$n_b$ 是当前节点或边行域的系统计数，$g_b$ 是系统 $b$ 在完整行域的起点，$q$ 枚举此前系统。$o$ 是当前块在完整行域的起点。取系统段与当前块的交集后，端点减去 $o$ 得到块内坐标。

[MOLEGlobals API](../networks/fairchem.md#equitorch.nn.models.fairchem.MOLEGlobals)

### MOLERouting

$$
\begin{gathered}
W_b=\sum_pA_{bp}W_p,\qquad n_b=|\{j\in\mathcal J:b(j)=b\}|
\end{gathered}
$$

$A_{bp}$ 是系统 $b$ 对专家 $p$ 的混合系数，$W_p$ 是该专家权重，$W_b$ 是混合矩阵。$\mathcal J$ 是当前投影消费的连续行域，$j$ 为其中一行，$n_b$ 记录系统 $b$ 的行数，可对应节点域或边域。

[MOLERouting API](../networks/fairchem.md#equitorch.nn.models.fairchem.mole.MOLERouting)

### MOLE_SO2Linear

$$
\begin{gathered}
\widetilde y_n^{(m)}=\left(\sum_pa_{b(n),p}W_p^{(m)}\right)\widetilde x_n^{(m)}
\end{gathered}
$$

该式在每个频率 $m$ 内按系统混合专家 SO(2) 权重，再作用于当前行的局部系数。$\widetilde x$ 代表余弦/正弦复记号，$n$ 是节点或边投影使用的路由行，矩阵轴涵盖该频率的副本和通道。

[MOLE_SO2Linear API](../networks/fairchem.md#equitorch.nn.models.fairchem.MOLE_SO2Linear)

## equitorch.nn.models.fairchem.radial

### GaussianSmearing

$$
\begin{gathered}
B_n(r)=\exp[a(r-\mu_n)^2]
\end{gathered}
$$

该式以固定 Gaussian 通道对标量距离进行展开。$n$ 标记中心 $\mu_n$，负数 $a$ 控制平方距离的衰减宽度。这里 $B_n$ 是基函数值，不能与批图数 $B$ 混淆。

[GaussianSmearing API](../networks/fairchem.md#equitorch.nn.models.fairchem.GaussianSmearing)

### PolynomialEnvelope

$$
\begin{gathered}
f(u)=1-\frac{1}{2}(p+1)(p+2)u^p+p(p+2)u^{p+1}-\frac{1}{2}p(p+1)u^{p+2},\\
u=\frac{r}{r_c},\\
f(r\ge r_c)=0
\end{gathered}
$$

该式定义无量纲距离上的多项式包络，$p$ 控制过渡阶数，$r_c$ 是外部物理截断尺度。此 UMA 包装前向直接消费调用方准备好的 $u=\frac{r}{r_c}$，因此零区间按输入 $u\ge1$ 判断。

[PolynomialEnvelope API](../networks/fairchem.md#equitorch.nn.models.fairchem.PolynomialEnvelope)

### RadialMLP

$$
\begin{gathered}
h_0=r_e,\quad h_{k+1}=\operatorname{SiLU}(\operatorname{LayerNorm}(W_kh_k+b_k)),\quad y=W_Kh_K+b_K
\end{gathered}
$$

隐藏层是否配置 LayerNorm 按构造参数决定，输出层为实际末层线性映射。

该式把径向不变特征映射为局部卷积需要的调制参数。$h_k$ 为隐藏标量向量，$k$ 为网络层号，$W_k,b_k$ 为各层参数，最后的 $y$ 保留边行而改变末尾权重通道宽度。

[RadialMLP API](../networks/fairchem.md#equitorch.nn.models.fairchem.RadialMLP)

## equitorch.nn.models.fairchem.so2_layers

### SO2_Convolution

$$
\begin{gathered}
\widetilde x^{(m),\prime}=\widetilde x^{(m)}\odot g_m(r),\quad\widetilde y^{(m)}=(A_m+iB_m)\widetilde x^{(m),\prime},\quad y^{(0)}=W_0x^{(0),\prime}+b_0
\end{gathered}
$$

径向门存在时 g 由 rad_func 生成或由调用方按已准备的权重传入，内部固定权重模式可省略径向门。

该式在局部频率块中先乘径向门，再执行复权重映射。$m$ 是频率，$g_m$ 对同一余弦/正弦副本共享，$A_m,B_m$ 混合同频副本与通道，零频实线性单独带偏置。

[SO2_Convolution API](../networks/fairchem.md#equitorch.nn.models.fairchem.SO2_Convolution)

### SO2_Linear

$$
\begin{gathered}
y_{\alpha}^{(m)}=W_m[x_{\alpha}^{(m)}\odot g_m(r)]+\mathbf1_{m=0}b_0,\qquad\alpha\in\{\cos,\sin\}
\end{gathered}
$$

正频率的两个分量共享同一个实矩阵，未声明径向条件时 g=1。

该式使用受约束实权重映射，相同 $W_m$ 分别作用于余弦和正弦，不产生二者之间的复混合。$\alpha$ 为两分量类别，$g_m$ 是可选径向实门，偏置仅存在于平凡零频。

[SO2_Linear API](../networks/fairchem.md#equitorch.nn.models.fairchem.SO2_Linear)

### SO2_m_Conv

$$
\begin{gathered}
\begin{pmatrix}y_{\cos}^{(m)}\\y_{\sin}^{(m)}\end{pmatrix}=\begin{pmatrix}A_m&-B_m\\B_m&A_m\end{pmatrix}\begin{pmatrix}x_{\cos}^{(m)}\\x_{\sin}^{(m)}\end{pmatrix},\qquad m>0
\end{gathered}
$$

副本和通道组成矩阵输入输出轴。

该式是单个正频率卷积的实矩阵展开，$m$ 固定当前频率。$A_m,B_m$ 的输入输出轴由该频率的角阶副本和通道共同组成，正负号结构保证映射与局部 SO(2) 旋转交换。

[SO2_m_Conv API](../networks/fairchem.md#equitorch.nn.models.fairchem.SO2_m_Conv)

### SO2_m_Conv_Block

$$
\begin{gathered}
\widetilde y^{(m)}=\operatorname{stopgrad}(W_{\rm snapshot}^{(m)})\widetilde x^{(m)}
\end{gathered}
$$

snapshot 在准备或显式 refresh_cache 时复制，前向消费已分离的实际复数权重，权重梯度遵循来源快照契约。

该式以已保存的实际复权重快照进行同频映射。$W_{\rm snapshot}^{(m)}$ 是准备或刷新时复制的矩阵，stopgrad 表示当前前向不把梯度传回其来源权重，但输入系数 $\widetilde x^{(m)}$ 仍保留导数连接。

[SO2_m_Conv_Block API](../networks/fairchem.md#equitorch.nn.models.fairchem.SO2_m_Conv_Block)

## equitorch.nn.models.fairchem.so3

### SO3_Linear

$$
\begin{gathered}
y^{(l)}_{mo}=\sum_iW^{(l)}_{oi}x^{(l)}_{mi}+\mathbf1_{l=0}b_o
\end{gathered}
$$

该式在每个角阶内共享表示分量上的通道矩阵。求和指标 $i$ 与输出指标 $o$ 是通道，$m$ 为该阶的表示分量，$b_o$ 只进入零阶平凡表示。

[SO3_Linear API](../networks/fairchem.md#equitorch.nn.models.fairchem.SO3_Linear)

## equitorch.nn.models.fairchem.stress_head

### MLP_Stress_Head

$$
\begin{gathered}
s_b=\operatorname{reduce}_{i\in b}\operatorname{scalar\_block}(x_i^{(0)}),\\
q_b=\operatorname{reduce}_{i\in b}P_{l=2}L_2(x_i),\\
\sigma_b=\operatorname{Reconstruct}(s_b,q_b)
\end{gathered}
$$

该式分别从节点提取标量和四极矩，按图归约后重建对称张量。$s_b$ 是迹对应的标量系数，$q_b$ 是五维无迹系数，$L_2$ 为逐阶投影，Reconstruct 把两种表示恢复成笛卡尔应力。

[MLP_Stress_Head API](../networks/fairchem.md#equitorch.nn.models.fairchem.MLP_Stress_Head)

## equitorch.nn.models.ggnn.atomic_reduce

### AtomicReduce

$$
\begin{gathered}
e_i=s_{z_i}L_2L_1(x_i)+b_{z_i},\qquad E_b=\sum_{i:b(i)=b}e_i
\end{gathered}
$$

该式先把节点特征线性映射为原子能量，再应用逐物种缩放和平移。$z_i$ 是模型类型编号，$s_z,b_z$ 为类型参数，$L_1,L_2$ 之间没有额外非线性，最后只在同图节点轴上求和。

[AtomicReduce API](../networks/ggnn.md#equitorch.nn.models.ggnn.AtomicReduce)

## equitorch.nn.models.ggnn.convolution

### IntegratedConv

$$
\begin{gathered}
y_i=\bar d^{-1}\sum_{e:t(e)=i}\operatorname{TP}(x_{s(e)},Y_e;\operatorname{weight\_nn}(r_e))
\end{gathered}
$$

该式把发送端节点与边方向球谐做径向加权张量积，得到接收节点消息。$e,i$ 为边与节点，$Y_e$ 是方向表示，$r_e$ 表示已展开的径向输入，$\bar d$ 是实际标量分母。独立路径输出副本随后可由线性层混合。

[IntegratedConv API](../networks/ggnn.md#equitorch.nn.models.ggnn.IntegratedConv)

## equitorch.nn.models.ggnn.edge_embedding

### BesselBasis

$$
\begin{gathered}
B_n(r)=\frac{2}{r_c}\frac{1}{r}\sin(\omega_n r),\qquad
 \omega_n^{\rm init}=\frac{1}{r_c}n\pi
\end{gathered}
$$

$\omega_n$ 为当前 `coeffs`，`trainable_coeff=True` 时持有可训练参数，False 时保存为固定缓冲区。距离 $r>0$，零距离采用直接商的执行定义。

该式将正距离 $r$ 展开成径向振荡通道，$n$ 是基函数编号。$r_c$ 是长度尺度，$\omega_n$ 是当前物理频率而非固定初始化编号，$\frac{1}{r_c}n\pi$ 仅规定初值，直接商公式要求 $r>0$。

[BesselBasis API](../networks/ggnn.md#equitorch.nn.models.ggnn.BesselBasis)

### EdgeEmbedding

$$
\begin{gathered}
R_e=B(\|\mathbf r_e\|)f_{\rm cut}(\|\mathbf r_e\|),\qquad a_e=\operatorname{SphericalEncoding}(\mathbf r_e)
\end{gathered}
$$

该式从同一边向量构造互补的距离不变量 $R_e$ 与方向系数 $a_e$。$B$ 为径向基，$f_{\rm cut}$ 为包络，$Y$ 为球谐。单位方向写法对应 normalize_sph=True，关闭时角特征使用相应齐次多项式。

[EdgeEmbedding API](../networks/ggnn.md#equitorch.nn.models.ggnn.EdgeEmbedding)

### PolynomialCutoff

$$
\begin{gathered}
f(r)=1-\frac{1}{2}(p+1)(p+2)u^p+p(p+2)u^{p+1}-\frac{1}{2}p(p+1)u^{p+2},\qquad u=\frac{r}{r_c}
\end{gathered}
$$

该式给出 GGNN 使用的距离多项式，$u$ 为无量纲距离，$p$ 为指数参数。该包装不在 $r_c$ 外主动截零，故公式的多项式延拓与输入邻居图共同决定边的实际支持域。

[PolynomialCutoff API](../networks/ggnn.md#equitorch.nn.models.ggnn.PolynomialCutoff)

### SphericalEncoding

$$
\begin{gathered}
h_{lm}(\mathbf r)=\begin{cases}Y^l_m(\widehat{\mathbf r}),&\text{normalize=True},\\ \|\mathbf r\|^lY^l_m(\widehat{\mathbf r}),&\text{normalize=False}.\end{cases}
\end{gathered}
$$

该式把物理方向映射为编号 $(l,m)$ 的实球谐系数。$l$ 是角阶，$m$ 为该阶分量。normalize=True 时只依赖单位方向，False 时输出相应的 $r^lY_m^l(\widehat r)$ 齐次函数。

[SphericalEncoding API](../networks/ggnn.md#equitorch.nn.models.ggnn.SphericalEncoding)

### XPLORCutoff

$$
\begin{gathered}
f(r)=\begin{cases}1,&r<r_{\rm on},\\\dfrac{(r_c^2-r^2)^2(r_c^2+2r^2-3r_{\rm on}^2)}{(r_c^2-r_{\rm on}^2)^3},&r\ge r_{\rm on}.\end{cases}
\end{gathered}
$$

GGNN 包装使用 truncate=False，保留多项式延拓。

该式在内侧尺度 $r_{\rm on}$ 以下保持边权重为一，并在之后采用平方距离多项式。$r_c$ 是外侧零点尺度，GGNN 的 truncate=False 保留其后的延拓，因而边域仍由图准备限制。

[XPLORCutoff API](../networks/ggnn.md#equitorch.nn.models.ggnn.XPLORCutoff)

## equitorch.nn.models.ggnn.equivariant_gate

### EquivariantGate

$$
\begin{gathered}
y=\phi_s(s)\oplus[\phi_g(g)\odot v]
\end{gathered}
$$

该式把输入切分为普通标量 $s$、独立门槽 $g$ 与高阶值 $v$，再激活和相乘。$\phi_s,\phi_g$ 包含声明的二阶矩尺度，一个高阶副本的全部表示分量共享同一门，门槽在输出中被消费。

[EquivariantGate API](../networks/ggnn.md#equitorch.nn.models.ggnn.EquivariantGate)

## equitorch.nn.models.ggnn.feed_foward

### FeedForward

$$
\begin{gathered}
y=x+L_2\operatorname{Gate}(L_1x)
\end{gathered}
$$

该式以节点内部的门控映射产生保持同表示的残差增量。$L_1$ 生成隐藏值与门槽，Gate 激活标量并缩放高阶块，$L_2$ 恢复输出副本宽度，原输入 $x$ 在外层保留。

[FeedForward API](../networks/ggnn.md#equitorch.nn.models.ggnn.FeedForward)

## equitorch.nn.models.ggnn.force_output

### ForceStressOutputFromEdge

$$
\begin{gathered}
g_e=\frac{\partial E}{\partial\mathbf r_e},\quad\mathbf F_i=\sum_{e:\,\mathrm{edge}[0,e]=i}g_e-\sum_{e:\,\mathrm{edge}[1,e]=i}g_e,\quad\sigma_b=\frac{1}{V_b}\sum_{e\in b}\mathbf r_e\otimes g_e
\end{gathered}
$$

symmetrize=True 时在除以体积前对张量取对称部分，端点方向使用 GGNN 当前图约定。

该式从边位移的能量梯度组装位置力与应力。$g_e$ 是边梯度，$i,b$ 为节点与图，$\mathbf r_e$ 为邻居减中心的边向量。力在两个端点取相反符号，$V_b$ 为本包装实际采用的有符号晶胞行列式。

[ForceStressOutputFromEdge API](../networks/ggnn.md#equitorch.nn.models.ggnn.ForceStressOutputFromEdge)

## equitorch.nn.models.ggnn.interaction_blocks

### InteractionBlock

$$
\begin{gathered}
u=\mathcal A\!\left(L_2\operatorname{Conv}(L_1x)+\operatorname{sc}(x)\right),\qquad y=\operatorname{FeedForward}(u)
\end{gathered}
$$

该式先在线性投影后的方向卷积上加入自连接，再做节点非线性和可选前馈。$x,u,y$ 是输入、中间状态和输出，sc 是原节点到当前输出的线性自连接，$L_1,L_2$ 分别位于卷积前后。

[InteractionBlock API](../networks/ggnn.md#equitorch.nn.models.ggnn.InteractionBlock)

## equitorch.nn.models.ggnn.linear

### Linear

$$
\begin{gathered}
y=\operatorname{Route}\!\left(\bigoplus_{l,p}s_{lp}W^{lp}x^{lp}\right)+\operatorname{Route}_0(b)
\end{gathered}
$$

该式先对相同 $(l,p)$ 标签混合副本，再路由到完整输出表示。$s_{lp}$ 是该块的归一化尺度，$W^{lp}$ 为学习矩阵，Route 对缺少输入路径的输出块补零，Route$_0$ 只向平凡标量放入偏置。

[Linear API](../networks/ggnn.md#equitorch.nn.models.ggnn.Linear)

## equitorch.nn.models.ggnn.model

### EquFlash

$$
\begin{gathered}
x_0=\operatorname{NodeEmbedding}(Z),\quad x_{k+1}=\operatorname{Interaction}_k(x_k),\quad E=\operatorname{AtomicReduce}(x_K)
\end{gathered}
$$

该式描述 EquFlash 从模型类型嵌入、交互层堆栈到原子能量归约的完整链。$Z$ 表示物种输入，$k$ 为交互层号，$x_k$ 为规范节点特征，$E$ 是按图求和后的标量能量。

[EquFlash API](../networks/ggnn.md#equitorch.nn.models.ggnn.EquFlash)

## equitorch.nn.models.ggnn.model_v2

### EquFlashV2

$$
\begin{gathered}
x_0=\operatorname{embedding}(Z),\quad x_{k+1}=\operatorname{block}_k(x_k),\quad E_b=\sum_{i:b(i)=b}\operatorname{readout}(x_i)
\end{gathered}
$$

该式表示 EquFlashV2 的嵌入、逐层更新与图能量读出。$k$ 为层号，$i,b$ 为节点和图，block 包含所选交互及配置的前馈组合，readout 对最后节点特征生成原子贡献。

[EquFlashV2 API](../networks/ggnn.md#equitorch.nn.models.ggnn.EquFlashV2)

## equitorch.nn.models.ggnn.node_embedding

### OneHotNodeEmbedding

$$
\begin{gathered}
h_i=L\operatorname{onehot}(z_i)
\end{gathered}
$$

该式用零起始类型编号 $z_i$ 产生 one-hot，再线性投影为初始节点特征。$i$ 是节点，$L$ 的输入轴为模型物种表，只有匹配的平凡标量输出在初始化阶段可以非零。

[OneHotNodeEmbedding API](../networks/ggnn.md#equitorch.nn.models.ggnn.OneHotNodeEmbedding)

## equitorch.nn.models.ggnn.scale

### SpeciesWiseRescale

$$
\begin{gathered}
y_i=s_{z_i}x_i+b_{z_i}
\end{gathered}
$$

该式按模型类型 $z_i$ 查找独立缩放与平移，对逐原子标量性质进行标定。$i$ 是节点，$s_z,b_z$ 在同一节点的性质通道上按参数表形状广播，输出的节点和性质轴不变。

[SpeciesWiseRescale API](../networks/ggnn.md#equitorch.nn.models.ggnn.SpeciesWiseRescale)

## equitorch.nn.models.ggnn.v2

### EfficientConv

$$
\begin{gathered}
y_i=\bar d^{-1}\sum_{e:t(e)=i}\operatorname{TP}_{\mathcal P_{\rm diagonal}}(x_{s(e)},Y_e;\operatorname{weight\_nn}(r_e))
\end{gathered}
$$

路径仅保留构造时声明的对角副本连接。

该式只在构造时选择的对角副本路径上执行方向消息。$\mathcal P_{\rm diagonal}$ 要求输入与输出基础副本编号对齐，$r_e$ 为径向编码，$Y_e$ 为方向球谐，$\bar d$ 是消息归约后的实际分母。

[EfficientConv API](../networks/ggnn.md#equitorch.nn.models.ggnn.v2.EfficientConv)

### FeedForwardBlockV2

$$
\begin{gathered}
y=L_2\mathcal A(L_1\operatorname{norm}_2(x))+\operatorname{skip}(x)
\end{gathered}
$$

该式把前置归一化、两级线性和非线性组织为一条节点前馈残差。$L_1$ 生成非线性所需隐藏表示，$L_2$ 恢复声明输出，skip 为固定副本路由或学习线性，使两条支路能够相加。

[FeedForwardBlockV2 API](../networks/ggnn.md#equitorch.nn.models.ggnn.v2.FeedForwardBlockV2)

### FullConv

$$
\begin{gathered}
y_i=\bar d^{-1}\sum_{e:t(e)=i}\operatorname{TP}_{\mathcal P}(x_{s(e)},Y_e;\operatorname{weight\_nn}(r_e))
\end{gathered}
$$

该式为所有构造时允许的 CG 路径产生径向条件消息，并归约到接收节点。$\mathcal P$ 是完整路径集合，$e$ 为边，$Y_e$ 为单通道方向表示，$r_e$ 为径向特征。不同合法路径可以保留独立输出副本。

[FullConv API](../networks/ggnn.md#equitorch.nn.models.ggnn.v2.FullConv)

### InteractionBlockV2

$$
\begin{gathered}
u=L_2\operatorname{Conv}(L_1\operatorname{Norm}(x)),\qquad y=L_3\mathcal A(u)+\operatorname{skip}(x)
\end{gathered}
$$

此式对应 equflash 架构，nequip 架构省略前置 norm 和 L3，并在非线性之前加 skip。

该式表示 equflash 交互的前置归一化卷积和非线性后残差。$u$ 是方向卷积后的隐藏值，$L_3$ 匹配实际非线性输出与目标表示，skip 独立传递原节点。nequip 分支按下文说明改变归一化与自连接位置。

[InteractionBlockV2 API](../networks/ggnn.md#equitorch.nn.models.ggnn.v2.InteractionBlockV2)

## equitorch.nn.models.mace.blocks

### AtomicEnergiesBlock

$$
\begin{gathered}
e_{ih}=\sum_z a_{iz}E_{hz}
\end{gathered}
$$

该式按原子元素属性混合固定基线能量表，产生每个输出头的原子基线。$i,h,z$ 分别标记节点、头和元素通道，$a_{iz}$ 常为 one-hot，也可作为混合系数，$E_{hz}$ 是头与元素共同索引的基线值。

[AtomicEnergiesBlock API](../networks/mace.md#equitorch.nn.models.mace.AtomicEnergiesBlock)

### EquivariantProductBasisBlock

$$
\begin{gathered}
y=L\operatorname{SymmetricContraction}(x;w(a))+\operatorname{sc},\qquad w(a)=\sum_z a_zW_z
\end{gathered}
$$

该式用元素属性 $a$ 线性组合多体收缩参数，再对同一环境特征 $x$ 做对称多项式收缩。$z$ 标记元素表行，$L$ 混合输出副本与通道，sc 为已匹配到目标表示的独立自连接。

[EquivariantProductBasisBlock API](../networks/mace.md#equitorch.nn.models.mace.EquivariantProductBasisBlock)

### GatedEquivariantBlock

$$
\begin{gathered}
y=\phi_s(s)\oplus\bigoplus_a[\phi_g(g_a)x_a]
\end{gathered}
$$

该式分别激活普通标量与门槽，再由每个门缩放对应受门控副本。$a$ 是基础副本编号，$x_a$ 包含该副本的全部表示分量，$g_a$ 为共享不变标量。输出按声明的规范表示顺序组合。

[GatedEquivariantBlock API](../networks/mace.md#equitorch.nn.models.mace.GatedEquivariantBlock)

### LinearNodeEmbeddingBlock

$$
\begin{gathered}
h_i=W\operatorname{onehot}(z_i)
\end{gathered}
$$

该式将元素 one-hot 属性映射成初始节点偶标量。$z_i$ 是节点物种，$W$ 的输入轴对应元素属性通道，输出轴对应节点嵌入通道，节点行 $i$ 在计算中保持不变。

[LinearNodeEmbeddingBlock API](../networks/mace.md#equitorch.nn.models.mace.LinearNodeEmbeddingBlock)

### LinearReadoutBlock

$$
\begin{gathered}
e_i=L(x_i)
\end{gathered}
$$

该式从节点隐藏表示线性提取逐头不变标量贡献。$i$ 是节点，$L$ 只把可连接到平凡表示的输入通道映射到输出头，输出列尚未进行图级求和。

[LinearReadoutBlock API](../networks/mace.md#equitorch.nn.models.mace.LinearReadoutBlock)

### NonLinearReadoutBlock

$$
\begin{gathered}
e_i=L_2\!\left(M_{h_i}\odot\phi(L_1x_i)\right)
\end{gathered}
$$

多头选择时 M 是头 one-hot 广播掩码，单头配置省略掩码。

该式在两级标量读出之间加入激活和所选头掩码。$h_i$ 是节点所属图的头编号，$M_{h_i}$ 为广播到隐藏标量列的 one-hot 选择，$L_1,L_2$ 是两级线性，$e_i$ 为逐头节点贡献。

[NonLinearReadoutBlock API](../networks/mace.md#equitorch.nn.models.mace.NonLinearReadoutBlock)

### RadialEmbeddingBlock

$$
\begin{gathered}
R_e=B(T(r_e,z_s,z_t)),\qquad c_e=f_{\rm cutoff}(r_e)
\end{gathered}
$$

apply_cutoff=True 时返回 c_e R_e，并将独立 cutoff 输出置空。

该式将类型条件距离变换 $T$ 的结果送入径向基 $B$，同时从原始物理距离计算包络 $c_e$。$e$ 是边，$z_s,z_t$ 为端点类型。是否把两者相乘返回由 apply_cutoff 决定。

[RadialEmbeddingBlock API](../networks/mace.md#equitorch.nn.models.mace.RadialEmbeddingBlock)

### ScaleShiftBlock

$$
\begin{gathered}
y_i=s_{h_i}x_i+b_{h_i}
\end{gathered}
$$

该式按节点所属图的输出头 $h_i$ 标定交互能量。$s_h,b_h$ 是逐头或共享的尺度与偏移，$x_i$ 是已汇总的原子交互贡献，头索引不作用于空间表示维度。

[ScaleShiftBlock API](../networks/mace.md#equitorch.nn.models.mace.ScaleShiftBlock)

## equitorch.nn.models.mace.interaction

### RealAgnosticResidualInteractionBlock

$$
\begin{gathered}
m_i=\bar d^{-1}L\sum_{e:t(e)=i}\operatorname{TP}_{u1u}(L_{\rm up}x_s,Y_e;\operatorname{MLP}(r_e)c_e),\qquad\operatorname{sc}_i=\operatorname{skip\_tp}(x_i,a_i)
\end{gathered}
$$

该式用径向权重和包络调制 $u1u$ 方向消息，再按固定平均邻居数 $\bar d$ 归一化。$x_s,Y_e$ 为发送节点与边球谐，$a_i$ 为节点元素属性，skip_tp 独立生成与后续产品块目标匹配的自连接 sc。

[RealAgnosticResidualInteractionBlock API](../networks/mace.md#equitorch.nn.models.mace.RealAgnosticResidualInteractionBlock)

## equitorch.nn.models.mace.model

### MACE

$$
\begin{gathered}
E_b=\sum_{i:b(i)=b}\left(E_{z_i}^{0}+E_i^{pair}+\sum_k\operatorname{readout}_k(x_i^{(k)})\right)+E_b^{embed},\qquad \mathbf F_i=-\frac{\partial E}{\partial\mathbf r_i}
\end{gathered}
$$

该式把原子基线、可选对势和逐层学习贡献相加，再加入可选图条件基线。$b,i,k$ 分别是图、节点和读出层，$E_b^{embed}$ 为额外图项。力取整个实际标量能量对位置的负梯度。

[MACE API](../networks/mace.md#equitorch.nn.models.mace.MACE)

### ScaleShiftMACE

$$
\begin{gathered}
E_b=\sum_{i:b(i)=b}\left[E_{z_i}^{0}+s_{h_i}[E_i^{pair}+\sum_k\operatorname{readout}_k(x_i^{(k)})]+b_{h_i}\right]+E_b^{embed}
\end{gathered}
$$

该式只对对势与学习读出组成的原子交互和作逐头仿射，原子表基线与额外图基线在外侧相加。$h_i$ 是输出头，$s_{h_i},b_{h_i}$ 是其尺度和偏移，$k$ 遍历启用的读出层。

[ScaleShiftMACE API](../networks/mace.md#equitorch.nn.models.mace.ScaleShiftMACE)

## equitorch.nn.models.mace.radial

### AgnesiTransform

$$
\begin{gathered}
T(r)=\left[1+a\frac{(\frac{r}{r_0})^q}{1+(\frac{r}{r_0})^{q-p}}\right]^{-1},\qquad r_0=\frac{1}{2}(r_{\rm cov}(Z_s)+r_{\rm cov}(Z_t))
\end{gathered}
$$

该式依据两端共价半径确定参考长度 $r_0$，将原始距离压缩成类型相关径向坐标。$Z_s,Z_t$ 是核电荷，$a,p,q$ 为变换参数。此处 $q$ 是幂指数，不能与表示分量或电荷条件混淆。

[AgnesiTransform API](../networks/mace.md#equitorch.nn.models.mace.AgnesiTransform)

### SoftTransform

$$
\begin{gathered}
T(r)=r_-+(r-r_-)\frac{1}{2}\left(1+\tanh[\frac{\alpha\bigl(r-\frac{1}{2}(r_-+r_+)\bigr)}{r_+-r_-}]\right)
\end{gathered}
$$

该式在内外尺度 $r_-,r_+$ 间用 tanh 平滑连接近场距离与原距离。$\alpha$ 控制过渡陡峭度，$r$ 是标量距离，$r_-,r_+$ 由端点类型半径确定，输出 $T(r)$ 作为径向基的输入。

[SoftTransform API](../networks/mace.md#equitorch.nn.models.mace.SoftTransform)

### ZBLBasis

$$
\begin{gathered}
e_i=\frac{1}{2}\sum_{e:t(e)=i}\frac{1}{r_e}k_CZ_sZ_t\left(\sum_n a_ne^{-\frac{b_nr_e}{a(Z_s,Z_t)}}\right)f_{\rm cutoff}\!\left(\frac{r_e}{r_{\rm cov}(Z_s)+r_{\rm cov}(Z_t)}\right)
\end{gathered}
$$

该式把每条有向边的半个屏蔽核排斥能累加到接收节点。$Z_s,Z_t$ 为两端核电荷，$k_C$ 为库仑常数，$a(Z_s,Z_t)$ 为屏蔽长度，$a_n,b_n$ 是指数展开系数，共价半径和决定截断输入尺度。

[ZBLBasis API](../networks/mace.md#equitorch.nn.models.mace.ZBLBasis)

## equitorch.nn.models.nequip.atomwise

### AtomwiseReduce

$$
\begin{gathered}
y_b=c\sum_{i:b(i)=b}x_i\quad\text{或}\quad y_b=\frac{c}{N_b}\sum_{i:b(i)=b}x_i
\end{gathered}
$$

sum 或 mean 由 reduce 指定。

该式把逐节点字段归约为图字段，$b(i)$ 指节点所属图，$N_b$ 为该图实际节点数。$c$ 是归约的固定乘数，普通 sum/mean 为一，normalized_sum 使用固定平均原子数的平方根倒数。

[AtomwiseReduce API](../networks/nequip.md#equitorch.nn.models.nequip.AtomwiseReduce)

### ScalarMLP

$$
\begin{gathered}
h_0=x,\qquad h_{k+1}=\phi_k(h_k(s_kW_k)+b_k),\qquad y=h_K
\end{gathered}
$$

该式采用行向量坐标逐层计算标量 MLP。$k$ 为线性层号，$W_k$ 的轴为输入与输出标量通道，$s_k$ 为来源参数化尺度，$b_k$ 为偏置，末层 $\phi_k$ 为恒等映射。

[ScalarMLP API](../networks/nequip.md#equitorch.nn.models.nequip.ScalarMLP)

## equitorch.nn.models.nequip.convnetlayer

### ConvNetLayer

$$
\begin{gathered}
y=\mathcal A(\operatorname{conv}(x))+\delta_{\rm resnet}x
\end{gathered}
$$

该式先计算卷积与非线性，再在表示完全匹配且启用时加入原节点残差。$\delta_{\rm resnet}$ 是取零或一的有效开关，$\mathcal A$ 消费其构造时声明的标量、门及高阶槽位。

[ConvNetLayer API](../networks/nequip.md#equitorch.nn.models.nequip.ConvNetLayer)

## equitorch.nn.models.nequip.embedding

### ApplyFactor

$$
\begin{gathered}
y=\alpha x
\end{gathered}
$$

该式对所选图字段乘一个固定实数 $\alpha$。$x$ 与 $y$ 具有相同的节点或边行及特征形状，系数不随表示分量变化，因此保留输入原有的变换律。

[ApplyFactor API](../networks/nequip.md#equitorch.nn.models.nequip.ApplyFactor)

### BesselEdgeLengthEncoding

$$
\begin{gathered}
b_n(x)=f_{\rm cutoff}(x)\frac{\sin(\pi w_nx)}{\pi x},\qquad x=\frac{r}{r_c}
\end{gathered}
$$

该式在无量纲距离 $x=\frac{r}{r_c}$ 上生成编号 $n$ 的 sinc 型径向通道，并乘距离包络。$w_n$ 为当前保存的频率编号参数，分子中的 $\pi w_n$ 决定振荡。零距离使用该商的连续延拓。

[BesselEdgeLengthEncoding API](../networks/nequip.md#equitorch.nn.models.nequip.BesselEdgeLengthEncoding)

### EdgeLengthNormalizer

$$
\begin{gathered}
\widetilde r_e=\frac{r_e}{r_{c,z_s,z_t}}
\end{gathered}
$$

该式根据边两端类型选择截止半径，再归一化物理距离。$e$ 是边，$z_s,z_t$ 为两端模型类型，$r_{c,z_s,z_t}$ 是全局或逐类型对的长度尺度，输出 $\widetilde r_e$ 为不变量。

[EdgeLengthNormalizer API](../networks/nequip.md#equitorch.nn.models.nequip.EdgeLengthNormalizer)

### NodeTypeEmbed

$$
\begin{gathered}
h_i=E_Z[z_i]\oplus\bigoplus_kE_k[q_{k,i}]
\end{gathered}
$$

图级条件先按节点所属图广播，再与节点类别嵌入拼接。

该式把类型嵌入与可选类别条件嵌入按通道拼接，形成节点标量属性。$i$ 为节点，$z_i$ 为其模型类型，$k$ 枚举独立条件表。图级 $q_k$ 先按节点图归属收集，因此其最终行域与节点一致。

[NodeTypeEmbed API](../networks/nequip.md#equitorch.nn.models.nequip.NodeTypeEmbed)

### SphericalHarmonicEdgeAttrs

$$
\begin{gathered}
a_e^{lm}=Y^l_m(\widehat{\mathbf r}_e)
\end{gathered}
$$

该式把边单位方向映射为角阶 $l$、分量 $m$ 的实球谐属性。$e$ 是边行，$\widehat{\mathbf r}_e$ 与模型的邻居减中心方向一致。公式对应单位化配置，关闭单位化时使用相应齐次角函数。

[SphericalHarmonicEdgeAttrs API](../networks/nequip.md#equitorch.nn.models.nequip.SphericalHarmonicEdgeAttrs)

## equitorch.nn.models.nequip.interaction_block

### InteractionBlock

$$
\begin{gathered}
y_i=L_2\sum_{e:t(e)=i}\operatorname{TP}_{u1u}(n_{z_s}L_1x_s,Y_e;\operatorname{edge\_mlp}(r_e))+\operatorname{sc}(x_i,a_i)
\end{gathered}
$$

该式先在线性投影后的发送节点上乘类型邻居归一化，再与方向球谐耦合、按接收中心求和。$n_{z_s}$ 是发送端固定因子，$r_e$ 表示径向编码，$a_i$ 为初始节点标量属性。sc 是独立属性双线性自连接。

[InteractionBlock API](../networks/nequip.md#equitorch.nn.models.nequip.InteractionBlock)

## equitorch.nn.models.nequip.norm

### AvgNumNeighborsNorm

$$
\begin{gathered}
y_i=\frac{x_i}{\sqrt{\overline N_{z_i}}}
\end{gathered}
$$

该式用固定平均邻居统计缩放节点特征。$z_i$ 为模型类型，$\overline N_{z_i}$ 为该类型或全局统计量，同一节点的全部表示分量和通道共享其平方根倒数。

[AvgNumNeighborsNorm API](../networks/nequip.md#equitorch.nn.models.nequip.AvgNumNeighborsNorm)

## equitorch.nn.models.nequip.pair_potential

### AddRadialCutoffToData

$$
\begin{gathered}
c_e=f_{\rm polynomial}(\frac{r_e}{r_{c,e}})
\end{gathered}
$$

该式从归一化距离生成逐边标量截断并写入图字段。$r_{c,e}$ 是该边的截止长度，$f_{\rm polynomial}$ 为固定指数的包络，已有 cutoff 缓存是否复用由该模块字段契约决定。

[AddRadialCutoffToData API](../networks/nequip.md#equitorch.nn.models.nequip.AddRadialCutoffToData)

### ZBL

$$
\begin{gathered}
\Delta e_i=\frac{1}{2}\sum_{e:\,\mathrm{edge}[0,e]=i}f_{\rm cutoff}(\frac{r_e}{r_{c,e}})\,k_C\frac{1}{r_e}Z_sZ_t\sum_n a_n e^{-\frac{b_nr_e}{a(Z_s,Z_t)}}
\end{gathered}
$$

k_C 按 metal/real 单位取实际库仑常数，每条有向边先乘 $\frac{1}{2}$ 再汇入接收端。

该式按中心归约半个有向边 ZBL 能量，在现有原子贡献上增加屏蔽库仑排斥。$r_e$ 为物理边长，$Z_s,Z_t$ 为核电荷，$a$ 为屏蔽长度，$a_n,b_n$ 是展开系数，$r_{c,e}$ 仅控制外层包络。

[ZBL API](../networks/nequip.md#equitorch.nn.models.nequip.ZBL)

## equitorch.nn.models.qhnet.blocks

### BlockInnerProduct

$$
\begin{gathered}
s_{ac}=\frac{1}{2l_a+1}\sum_mx_{amc}y_{amc}
\end{gathered}
$$

该式对两个同表示输入的对应副本、对应通道求表示轴内积，并除以该副本维数。$a,m,c$ 为副本、分量和通道，$l_a$ 为副本角动量，输出 $s_{ac}$ 不再带表示分量轴，因此是旋转不变量。

[BlockInnerProduct API](../networks/qhnet.md#equitorch.nn.models.qhnet.blocks.BlockInnerProduct)

### ConvNetLayer

$$
\begin{gathered}
w_e=\operatorname{fc\_node}(r_e)\odot\operatorname{layer\_l0}(s_e),\\
u_i=\sum_{e:t(e)=i}\operatorname{TP}_{u1u}(x_{s(e)}^{\prime},Y_e;w_e),\\
y=L_{\rm out}(u+\delta x^{\prime})+\delta x
\end{gathered}
$$

x_prime 由配置的 NormGate 与节点 Linear 得到，s_e 拼接两端标量和归一化内积，delta 表示形状匹配时的残差开关。

该式由边径向编码和端点不变量共同生成张量积权重，再形成节点消息与双残差。$s_e$ 为拼接标量条件，$w_e$ 为路径/通道权重，$u_i$ 是接收节点聚合。$\delta$ 仅在实际输入与隐藏表示匹配时启用两处残差。

[ConvNetLayer API](../networks/qhnet.md#equitorch.nn.models.qhnet.blocks.ConvNetLayer)

### FeatureLinear

$$
\begin{gathered}
y=\operatorname{Route}(\operatorname{PerIrrepLinear}(x))
\end{gathered}
$$

该式先对输入中可匹配的角标签做逐表示通道线性，再嵌入完整目标表示。PerIrrepLinear 负责学习通道矩阵，Route 负责规范副本位置及缺块补零，二者各自不改变同一 irrep 的分量作用律。

[FeatureLinear API](../networks/qhnet.md#equitorch.nn.models.qhnet.blocks.FeatureLinear)

### PairNetLayer

$$
\begin{gathered}
w_e=\operatorname{fc\_node\_pair}(r_e)\odot\operatorname{fc}(s_e),\\
y_e=h_{e,\rm previous}+L\operatorname{NormGate}(\operatorname{TP}_{uuu}(x_{s(e)}^{\prime},x_{t(e)}^{\prime};w_e))
\end{gathered}
$$

该式在有向完整 pair 域中耦合两端节点，形成可累加的非对角隐藏特征。$e$ 在此枚举矩阵 pair，$s_e$ 是端点不变量，$r_e$ 为 pair 径向编码，$uuu$ 要求三端通道一致，$h_{e,\rm previous}$ 为前一头层的同形状态。

[PairNetLayer API](../networks/qhnet.md#equitorch.nn.models.qhnet.blocks.PairNetLayer)

### SelfNetLayer

$$
\begin{gathered}
u=L_1\operatorname{NormGate}_1(x),\\
v=L_2\operatorname{NormGate}_2(x),\\
y=h_{\rm previous}+L_3\operatorname{NormGate}(\operatorname{TP}_{uuu}(u,v)+x)
\end{gathered}
$$

该式用同一节点的两套独立范数门和线性生成 $u,v$，再经内部权重 $uuu$ 张量积产生对角隐藏增量。$L_1,L_2,L_3$ 是独立通道映射，$x$ 是原节点，$h_{\rm previous}$ 为此前累积的对角特征。

[SelfNetLayer API](../networks/qhnet.md#equitorch.nn.models.qhnet.blocks.SelfNetLayer)

## equitorch.nn.models.qhnet.model

### QHNet

$$
\begin{gathered}
x^{(k+1)}=\operatorname{Conv}_k(x^{(k)}),\\
f_{ii}^{(k+1)}=\operatorname{Self}_k(x^{(k+1)},f_{ii}^{(k)}),\\
f_{ij}^{(k+1)}=\operatorname{Pair}_k(x^{(k+1)},f_{ij}^{(k)}),\\
H_{ij}=\operatorname{Expansion}_{ij}(f_{ij})+\operatorname{Expansion}_{ji}(f_{ji})^{\mathsf T}
\end{gathered}
$$

该式将节点消息、对角 self 特征和非对角 pair 特征连接为 Hamiltonian 预测链。$k$ 为有效更新层号，$i,j$ 为原子端点，$f_{ii},f_{ij}$ 为矩阵头隐藏系数。轨道展开后与反向块转置相加，确定最终对称关系及输出尺度。

[QHNet API](../networks/qhnet.md#equitorch.nn.models.qhnet.QHNet)

## equitorch.nn.models.qhnet_v2.blocks

### QHNetV2Block

$$
\begin{gathered}
\begin{aligned}x^\prime&=\operatorname{node\_norm}(x+\operatorname{after}\!\sum_e m_e),\\x_i^{\prime\prime}&=x_i^\prime+\operatorname{Mean}_{e\in\mathcal N_{\rm nearest}(i)}D(R_e)^{-1}\operatorname{node\_gate}\operatorname{polynomial}(P D(R_e)x_i^\prime),\\p_{ij}^\prime&=\operatorname{pair\_norm}\!\left(p_{ij}+L_{\rm out}\operatorname{pair\_gate}(L_Lx_{i,\rm local}^{\prime\prime}+L_Rx_{j,\rm local}^{\prime\prime})\right).\end{aligned}
\end{gathered}
$$

m_e 由 before、局部 message_linear/message_gate、径向与两端内积调制及逆旋转组成，最近邻分支对并列方向取平均。

该式依次更新全局节点消息、最近邻局部多体增量和持久局部 pair 状态。$P D(R_e)$ 是全局到局部的完整映射，$\mathcal N_{\rm nearest}(i)$ 是按接收节点选出的并列最近方向集合。$p_{ij}$ 属于独立 pair 行域，其两端局部特征在同一个 pair 架中相加。

[QHNetV2Block API](../networks/qhnet_v2.md#equitorch.nn.models.qhnet_v2.blocks.QHNetV2Block)

## equitorch.nn.models.qhnet_v2.model

### QHNetV2

$$
\begin{gathered}
(x^{(k+1)},p^{(k+1)})=\operatorname{block}_k(x^{(k)},p^{(k)},\mathcal G),\\
p_{ij}^{\rm global}=D(R_{ij})^{-1}P^{\mathsf T}p_{ij}^{(K)},\\
H=\operatorname{readout}(x^{(K)},p^{\rm global})
\end{gathered}
$$

节点从类型标量嵌入，局部 pair 从两端类型及径向条件标量初始化。当前 SO2Polynomial 使用完整副本路径，其论文通道配对对应关系按网络页面的研究边界说明。

该式让节点 $x$ 与局部 pair 状态 $p$ 跨 $K$ 层共同演化，最后把 pair 系数恢复到全局再读出轨道块。$R_{ij}$ 由该 pair 方向确定，$P^{\mathsf T}$ 表示完整局部表示的回升路由，不能与轨道宇称算符混淆。

[QHNetV2 API](../networks/qhnet_v2.md#equitorch.nn.models.qhnet_v2.QHNetV2)

## equitorch.nn.models.qhnet_v2.normalization

### SO2MagnitudeNorm

$$
\begin{gathered}
\rho_a=\sqrt{x_{\cos,a}^2+x_{\sin,a}^2+\epsilon_{\rm norm}^2},\\
y_{\alpha,a}=x_{\alpha,a}\frac{1}{\rho_a}\operatorname{LayerNorm}(\rho)_a\quad(m>0),\\
y^{(0)}=\operatorname{LayerNorm}(x^{(0)})
\end{gathered}
$$

该式先对每个正频副本取平滑模长，沿同频副本轴做标量 LayerNorm，再用归一化模长缩放原二维向量。$a$ 是副本编号，$\alpha$ 为余弦或正弦分量，$\epsilon_{\rm norm}$ 是模长平滑量。$m=0$ 则直接归一化带符号的标量值。

[SO2MagnitudeNorm API](../networks/qhnet_v2.md#equitorch.nn.models.qhnet_v2.SO2MagnitudeNorm)

## equitorch.nn.models.qhflow2.blocks

### MatrixCondition

固定轨道直和为 `3x0+2x1+1x2`。令 $q_a(H)$ 为在该双轨道表示下选出的14条零阶耦合坐标，则原生参数定义为

$$
s_c(H)=\sum_{a=1}^{14}W_{ca}q_a(H)+\sum_{\ell=0}^{2}b_{c\ell}.
$$

$W$ 与 $b$ 分别是 `linear.weight` 和 `bias_paths` 的实际参数，初始化及来源参数映射已包含各自尺度。输入矩阵的双轴作用与零阶路径定义见[QHFlow2条件编码](../networks/qhflow2.md#conditions)。

该式把双轨道矩阵 $H$ 的全部零阶耦合坐标压成不变条件通道。$a$ 枚举 $3^2+2^2+1^2=14$ 条同阶壳层对路径，$c$ 为输出条件通道，$\ell$ 枚举三组独立偏置路径，而不是对矩阵空间轴求和。

[MatrixCondition API](../networks/qhflow2.md#equitorch.nn.models.qhflow2.MatrixCondition)

### PairReadout

$$
p_e=\operatorname{FFN}\circ\operatorname{Norm}_2
\left[D_e^{-1}L_2\mathcal A\left(L_1D_e[\bar x_s,\bar x_t];
 r_e\odot f(\bar x_s^0\bar x_t^0)\right)f_{\rm env}(d_e)\right],
\qquad\bar x=\operatorname{Norm}_1(x).
$$

该式在边局部架中联合读取归一化后的两端节点，以径向和零阶端点乘积作为调制条件，生成全局边特征 $p_e$。$D_e$ 为边架映射，$r_e$ 为径向输入向量，$f$ 为标量网络，$f_{\rm env}$ 为距离包络。逆旋转之后仍经过独立归一化和谱域 FFN。

[PairReadout API](../networks/qhflow2.md#equitorch.nn.models.qhflow2.blocks.PairReadout)

## equitorch.nn.models.qhflow2.model

### QHFlowBackbone

$$
h_k=x_k+\operatorname{Edge}\left(\operatorname{Norm}_1(x_k)+E_{cs}\right),
\qquad x_{k+1}=h_k+\operatorname{FFN}\left(\operatorname{Norm}_2(h_k)\right).
$$

初始标量包含元素、时间、矩阵条件和系统嵌入。边读出从最后一个归一化之前的节点状态生成。

该式表示条件谱主干的消息与前馈双残差。$k$ 为层号，$x_k,h_k$ 为全局节点系数，$E_{cs}$ 是由图级电荷/自旋编码生成并仅注入零阶的系统项，Edge 通过显式图交换节点信息。

[QHFlowBackbone API](../networks/qhflow2.md#equitorch.nn.models.qhflow2.QHFlowBackbone)

### QHFlow2

$$
\begin{gathered}
\widehat H=\operatorname{Hermitize}\circ\operatorname{Expansion}
\circ\operatorname{QHNetHead}\circ\operatorname{ConditionalESEN}(\mathbf r,H_t,t),\\
F_{O(3)}(\mathbf r,H)=\frac{1}{2}\left(F(\mathbf r,H)+PF(-\mathbf r,PHP)P\right).
\end{gathered}
$$

物理宇称 P 在两端轨道轴作用，第二分支同时反演所有启用的矩阵条件。
字段、构造和当前来源限制见 [QHFlow2](../networks/qhflow2.md)。

第一式给出矩阵条件到轨道块的预测流水线，Hermitize 对对角块及反向 pair 实施转置平均。第二式用身份和反演两支共享参数的平均扩展到 O(3)：$F$ 是原 SO(3) 预测函数，$\mathbf r$ 为全部位置，$H$ 为当前矩阵条件，$P$ 是作用于两端轨道轴的物理宇称矩阵。

[QHFlow2 API](../networks/qhflow2.md#equitorch.nn.models.qhflow2.QHFlow2)

## equitorch.nn.models.deeptb_e3

### DeePTBSO2Linear

$$
\begin{gathered}
y_e = D(R_e)^{-1}\,L_{\mathrm{SO(2)}}\!\left(D(R_e)\,x_e;\,z_e\right),\\
\widetilde{y}^{(m)} = \left(W_u^{(m)} + i W_v^{(m)}\right)\widetilde{x}^{(m)},\quad m \ge 1,\qquad
y^{(0)} = W_0 x^{(0)} + b_0.
\end{gathered}
$$

其中 $R_e$ 将中心到邻居方向 $\hat{\mathbf{v}}_e = -\hat{\mathbf{d}}_e$ 对齐至 $+\hat{\mathbf{z}}$（零相位偏移，$l \le 8$），$\widetilde{x}^{(m)} = x_{\cos}^{(m)} + i x_{\sin}^{(m)}$ 按 `(+m, -m)` 排序；可选径向权重由两体标量 $z_e$ 经 MLP 生成，在 `front=True` 时作用于线性前、`front=False` 时作用于线性后。因正频复混合在局部架内不区分宇称，该算子满足严格 $SO(3)$ 旋转等变而在空间反演 $-I$ 下破缺。

[DeePTBSO2Linear API](../networks/deeptb_e3.md#equitorch.nn.models.deeptb_e3.DeePTBSO2Linear)

### DeePTBSlemBackbone 与 DeePTBLemBackbone

设非活跃边掩码 $m_e = \mathbf{1}_{f_{\mathrm{cut}}(r_e) > 0}$。两主干从径向基与球谐构造初始边特征 $h_e^{(0)}$、两体标量 $z_e^{(0)}$ 及归一化聚合节点特征 $x_i^{(0)}$；每层在有效边掩码下迭代：

$$
\begin{aligned}
\text{SLEM:}\quad & u_i^{(k+1)} = \operatorname{UpdateHidden}\!\left(u_i^{(k)}, h_e^{(k)}, z_e^{(k)}\right),\\
& x_i^{(k+1)} = \operatorname{UpdateNode}\!\left(x_i^{(k)}, u_i^{(k+1)}, z_e^{(k)}\right),\\
& (h_e^{(k+1)}, z_e^{(k+1)}) = \operatorname{UpdateEdge}_{\mathrm{SLEM}}\!\left(x^{(k+1)}, u^{(k+1)}, h_e^{(k)}, z_e^{(k)}\right),\\
\text{LEM:}\quad & x_i^{(k+1)} = \operatorname{UpdateNode}\!\left(x_i^{(k)}, h_e^{(k)}, z_e^{(k)}\right),\\
& (h_e^{(k+1)}, z_e^{(k+1)}) = \operatorname{UpdateEdge}_{\mathrm{LEM}}\!\left(x^{(k+1)}, h_e^{(k)}, z_e^{(k)}\right).
\end{aligned}
$$

所有边更新与节点聚合均在静态图张量上按 $m_e$ 显式置零非活跃边，保证无动态图断图与任意阶自动微分。

[DeePTBSlemBackbone API](../networks/deeptb_e3.md#equitorch.nn.models.deeptb_e3.DeePTBSlemBackbone) | [DeePTBLemBackbone API](../networks/deeptb_e3.md#equitorch.nn.models.deeptb_e3.DeePTBLemBackbone)

### DeePTBE3 与 DeePTBReadout

$$
\begin{gathered}
\widetilde{x}_i = s_{\mathrm{node}}(t_i) \odot x_i + \mathbf{1}_{l=0,p=+1}\,b_{\mathrm{node}}(t_i),\qquad
\widetilde{h}_e = m_e\left(s_{\mathrm{edge}}(b_e) \odot h_e + \mathbf{1}_{l=0,p=+1}\,b_{\mathrm{edge}}(b_e)\right),\\
\left(H^{\mathrm{block}}_{a \le b}\right)_{m_1 m_2} = \sum_{L=|l_a-l_b|}^{l_a+l_b} \sum_{M=-L}^{L} C^{L M}_{l_a m_1,\, l_b m_2}\, q^{(a,b)}_{L M}.
\end{gathered}
$$

`factorize=False` 返回规范 `ir_mul` 耦合 RME $q$；`factorize=True` 经 Clebsch-Gordan 系数 $C^{LM}_{l_a m_1, l_b m_2}$ 将全部上三角轨道对 $(a \le b)$（支持 `s, p, d, f, g`，$L \le 8$）展开为扁平轨道块，满足主动 $SO(3)$ 旋转下的双轴等变变换 $H_{ab} \mapsto D^{l_a}(R)\,H_{ab}\,D^{l_b}(R)^{\mathsf T}$。

[DeePTBE3 API](../networks/deeptb_e3.md#equitorch.nn.models.deeptb_e3.DeePTBE3)
