# 局部非线性、消息与特征组组合

共享网络组合将表示运算、显式几何和图域连接起来。先在边坐标架中定义局部频率运算，再决定消息按接收节点如何竞争与归约，最后通过通道投影进入下一层。本页模块消费显式张量，输入行域与布局由构造器和调用参数共同声明。

## 局部零频生成实门 {#local-gates}

`SO2GatedMLP` 要求输入包含零频，支持普通与显式通道 SO(2) 表示，各频率可以有不同 multiplicity。它将全部零频副本与通道展平，分别送入标量更新网络和门生成网络

$$
 y^{(0)}=\operatorname{MLP}_0(x^{(0)}),\qquad
 y^{(m)}_{ac}=\sigma[\operatorname{MLP}_g(x^{(0)})]_{ac}x^{(m)}_{ac}.
$$

标量网络为共享 ScalarFeedForward，默认隐藏宽度等于零频总宽度，hidden 可显式指定。每个非零频副本与通道得到独立实门，其余弦与正弦共享同一值。输入输出为 `(...,D)` 或 `(...,D,C)`，前导轴与整体形状保持一致。纯零频输入只执行标量更新。

DeepH2 和 QHNetV2 的局部块使用该组合，局部零频可来自不同全局角动量。几何与全局恢复由 [LocalFrameMap](edge_frames.md) 等组合提供。

## 完整 SO(2) 多重积与最终投影 {#so2-polynomial}

`SO2Polynomial(in,out,correlation=nu)` 计算指定多项式阶数的连续乘积

$$
 h_1=x,\qquad h_k=\operatorname{SO2FullTP}(h_{k-1},x),\qquad
 y=\operatorname{SO2Linear}(h_\nu).
$$

nu 为正输入因子数，实际执行 nu-1 次完整张量积，nu=1 时直接使用最终线性。中间完整副本与频率坐标全部保留，采用 irrep/path normalization 均为 none。最终 SO2Linear 混合选定频率的副本与通道，并可对零频添加偏置。输出频率须存在于该次完整乘积中。

输入和输出各自可声明普通或显式通道布局，最终线性允许不同输出通道数。乘积阶段保留输入通道，输出布局由 irreps_out 指定。该组合返回 nu 因子乘积的线性投影，中间重复坐标的参数化与[对称幂约简](../primitives/irreps_product.md#basis)分别定义。

```python
import torch
from equitorch import ChanneledIrreps, SO2RealIrreps
from equitorch.nn import SO2GatedMLP, SO2Polynomial

source = ChanneledIrreps(SO2RealIrreps("3x0+2x1+1x2"), 2)
target = ChanneledIrreps(SO2RealIrreps("2x0+1x1"), 3)
x = torch.randn(4, 9, 2)
assert SO2GatedMLP(source)(x).shape == x.shape
assert SO2Polynomial(source, target, correlation=2)(x).shape == (4, 4, 3)
```

## 配对 CG 乘积与输入门槽 {#bilinear}

`BilinearGatedProduct` 以基础 SO(3)/O(3) 表示构造受约束的配对乘积。基础表示须从平凡标量开始，零阶奇标量被拒绝。有高阶输入时，参与匹配路径的两端 multiplicity 必须相同。高阶与平凡标量的匹配路径也参与检查，因此各高阶块与标量块须具有相同基础副本数。

构造器从高阶第一分支与基础第二分支中选择允许输出，保留左角动量不小于右角动量、两端块内副本编号相同的路径。第二分支的标量槽使用常数一。每条路径使用一个输入标量门，门与独立标量输出均采用 SiLU

$$
 y=\operatorname{SiLU}(s)\oplus
   \operatorname{TP}_{\mathcal P}(x_A,x_B;\operatorname{SiLU}(g)).
$$

构造参数表示用于生成实际输入输出声明。`irreps_in` 在平凡块中先包含全部路径门，再包含标量特征，高阶块包含两组副本。`irreps_out` 包含激活标量和所选乘积，规范合并其中的零阶输出。

普通输入或 `storage="flat"` 使用 `(...,D_actual)`，显式通道默认使用 `(...,D_base,C)`。实际宽度与切片由 input_view、output_view、scalar_slice 和 feature_slices 给出。模块使用外部权重 TensorProduct 执行门控路径，学习参数由上游输入生成层持有。GGNN V2 的 BiLinearGate 路线消费此组合。

## 由不变打分聚合全局边值 {#edge-attention}

`FocusEdgeAttention` 接受完整 l_major 球面系数，查询、键与输出门读取节点第零系数，因此该位置需为平凡标量。其节点与边值的匹配为

| 参数 | 形状与作用 |
|---|---|
| nodes | `(N,D,F,C)` 全局节点值 |
| values | `(E,D,F,C)` 已生成的全局边消息 |
| radial | `(E,F,C)` 不变径向特征 |
| edge_index | `(2,E)`，source 在前、target 在后 |
| envelope、source_weight | 每边标量，遵循 EnvelopeAttentionWeights 的形状 |
| 返回 | `(N,D,F,C)` 接收节点域 |

默认各[特征组](../irreps/layout.md#feature-groups)独立打分，单条边有 $F H$ 个打分。`merge_focus=True` 将 $FC$ 个通道作为一个注意力组，查询、键和径向打分读取合并后的通道，边值先通过一层逐阶线性混合。头数 $H$ 须整除实际参与划分的宽度，默认每组为 $C$，合并后为 $FC$。

节点标量经 RMS 归一化后分别生成查询与键，target 读取 query，source 读取 key，再加径向打分

$$
 z_{efh}=q_{t(e),fh}^{\mathsf T}k_{s(e),fh}/\sqrt{d_h}+L_r(r_e)_{fh}.
$$

EnvelopeAttentionWeights 按接收节点执行带包络和分母偏置的归一化，AttentionValueAggregation 将权重广播到相应头的全部表示分量。可选 value_projection 与 output_projection 为逐阶通道线性。输出头门由独立 RMS 分支与 Sigmoid 生成，具体归一化定义见[注意力权重](../primitives/scatter.md#attention)。

计算精度由注意力参数声明，值和径向在相应阶段转换，结果按实际参数计算精度返回。特征组合并前的值混合还需满足输入与矩阵的 dtype 兼容。F 轴在最终输出中显式恢复。

## 特征组之间的竞争 {#competition}

`FocusCompetition` 用不变标量为同一条边上的各组打分。以下公式固定一条边，$s_f$ 为传入的第 $f$ 组标量向量，$x_f$ 为待缩放的第 $f$ 组完整特征。

$$
 u_f=\frac{L_f(\operatorname{RMS}_f(s_f))}{T},
 \qquad
 \alpha_f=(1-\eta)\frac{\exp u_f}{\sum_{g=1}^{F}\exp u_g}
            +\frac{\eta}{F},
 \qquad
 y_f=\alpha_fx_f.
$$

组内 RMS 计算该组标量通道的尺度，逐组线性 $L_f$ 将它们映射为一个标量分数。$T>0$ 是温度，$\eta\in[0,1]$ 是均匀平滑比例，默认值为 $0.02$。softmax 的分母枚举全部组 $g$，因此一组的分数会影响其他组分到的权重。权重满足 $\sum_f\alpha_f=1$，并在同一组的全部表示分量和通道上共享。

输入值为 `(...,D,F,C)`，标量为同前导轴的 `(...,F,C)`，输出仍为 `(...,D,F,C)`。每一组在局部堆栈里都已计算完成，再一起参与软竞争。邻居注意力则固定组和头，沿接收节点的入边归一化。

门按每阶一份副本的球面布局构造，支持完整或局部截断顺序。统计计算跟随标量参数精度，竞争权重转换到值精度后应用。SeZM 消息堆栈在第一层局部线性之前捕获打分用的标量，在最后一层之后用权重缩放局部值。

## 局部消息堆栈的连接顺序 {#message}

`SphericalMessagePassing` 将上述组合接到图。局部布局每阶一个副本，采用 m_block 或 m_negative；全局节点投影采用完整 l_major 存储。输入为

| 输入 | 形状 |
|---|---|
| x | `(N,(L+1)**2,C_in)` |
| radial | `(E,L+1,C_in)` |
| edge_index | `(2,E)` source/target |
| rotation、可选 rotation_inverse | `(E,D,D)` 完整特征空间矩阵，D=(L+1)**2 |
| envelope | `(E,1)` |
| inverse_degree | `(N,1,1)` |
| source_weight | 普通聚合为 `(E,1)`，注意力分支支持 `(E,)` 或 `(E,1)` |

输入投影生成 F*C_focus 隐藏通道，source 特征按边读取并旋转/截断为局部值。径向按来源角动量展开，可选通道投影和角动量混合，然后可与同边 target 局部值作 node_product。

径向通道投影后的末轴须为 `F*C_focus`，用于局部门和后续 `radial_scalar (E,F,C_focus)`。省略 `radial_projection` 要求 `C_in=F*C_focus`。未配置 `radial_mixer` 时，展开后的径向系数直接作为逐副本门。配置混合器时，它消费局部值与已投影径向系数，并返回同形局部值。两条路线都保留上述径向宽度要求。

局部堆栈的 linears、norms、activations 数量一致，每单元按前置归一化、SO(2) 线性、激活、可选 LayerScale 和残差相加执行。线性与激活需恢复与残差匹配的 F、C_focus 和系数轴。LayerScale 是形状 `(F,C_focus)` 的浮点 Parameter，可含负值并独立设置训练状态。

首单元有偏置时，在首个局部系数槽额外加入 `bias*(radial_scalar*envelope-1)`，保留来源的径向偏置调制。可选深度残差在有多个历史状态时将零阶的组轴和通道轴展平后计算打分。它沿历史状态轴做 softmax，同一历史权重广播到所有组。组间竞争则使用堆栈前捕获的 `scalar_source`，沿组轴做 softmax。

逆向使用提供的 rotation_inverse，省略时取 rotation 转置，随后逐全局系数乘持久 inverse_scale。注意力路线消费全局边值及包络，普通路线则按 `envelope*source_weight` 加权求和，再乘 inverse_degree。默认 source_weight 为一，普通路线按原值使用 `(E,1)` 权重，使其与同形 envelope 逐边相乘。注意力分支由 EnvelopeAttentionWeights 解析 `(E,)` 或 `(E,1)` 权重。两条路线的归一化公式各自声明。

可选 `message_product` 在节点域将每组聚合值与已投影节点的对应组配对。随后将全部组合并到通道轴，输出线性混合组通道并恢复 `(N,D,C_out)`。输出节点数由 x 的行数决定，图端点与几何输入都保持同一边序。参见[水模型中各阶段的形状](../networks/dpa4.md#message-feature-groups)。

## 全局逐阶前馈 {#ffn}

`EquivariantFeedForward` 接受 `(...,D,1,C)`，D=(L+1)**2，返回同形。它依次执行逐阶输入投影、门控或网格非线性、逐阶输出投影，输出矩阵初始为零。

`grid="none"` 使用 FocusSphericalGate，glu 决定隐藏值是否分成 value 与独立 gate 两半。网格配置为 s2_equiangular、s2_lebedev 或 so3 时，隐藏值按两操作数组织，由 PolynomialGridNetwork 的 product、mlp 或 branch 处理。该路线按投影声明保留坐标架，最后合入输出通道。

`activation` 作用于系数门分支，网格路线采用所声明的多项式操作。门计算或网格投影使用 FP64 当参数精度为 FP64，其余参数精度下使用 FP32 计算配置，前后线性保留参数构造精度。各阶段 dtype 需满足其线性和投影契约。

特征组注意力、竞争、局部堆栈和该前馈组合用于 SeZM 模型配置，几何、径向、相互作用单元和任务读出通过各自显式接口连接。全局和局部的群作用取决于表示、频率支撑与所选恢复，见[坐标架](edge_frames.md)及[网格求积边界](../primitives/grid.md#quadrature)。

## 方向嵌入、双线性消息与对称多项式 {#embedding}

### 稀疏球谐方向嵌入 {#sh-embedding}

`SphericalHarmonicEmbedding` 在完整 [SphericalHarmonics](../primitives/spherical_harmonics.md) 之外组合坐标置换与 `IrrepsRoute`：只输出非空 `irreps_out` 声明的阶数与副本（规范 `(m, copy)` 排列，独立通道数为一）。`input_parity` 声明极向量（`-1`）、轴向量（`+1`）或 SO(3)（`None`）；`cartesian_order=(2,0,1)` 对物理 xyz 输入生成 e3nn 顺序系数基。NequIP、Allegro、GGNN 与 MACE 均消费该共享组合。

### 双线性图消息 {#messages}

`TensorProductMessage` 把发送节点读取、带权 `u1u` 耦合与接收端归约组合起来：节点与输出声明显式通道，边属性使用共享单通道；节点特征为 `(N, D_node*C)`，边属性为 `(E, D_edge)`，权重生成器输出 `(E, P*C)`。

$$
 m_e=\operatorname{TP}_{u1u}(x_{s(e)},Y_e;w_e),\qquad
 h_i=\operatorname{ScatterSum}_{t(e)=i}(m_e).
$$

`edge_messages` 返回逐边结果，`forward` 同时执行聚合。若满足 SO(3) 无宇称、`u1u` 单通道球谐且 $l_{\max}\le 8$，可参考[对齐球谐卷积](../primitives/aligned_convolution.md)的局部 SO(2) 执行契约。

### 条件对称多项式与表权重 {#symmetric-polynomial}

`ContractionWeights(plan, num_elements)` 按段保存 `(num_elements, P_segment, C)` 参数表，支持整数元素索引 `forward(indices)`、软属性线性混合 `mix(coefficients)` 与单行共享 `shared()`。`SymmetricPolynomial` 将输入输出设为同一基础表示，封装布局、缩并原语与权重策略（`joint` 或 `recursive`），支持 `(..., D, C)` 与 `storage="flat"`。

### 表示拆分与任务编排 {#separable-orchestration}

在[表示拆分与独立处理](../primitives/others.md)之上，`Separable` 可将同一特征张量按 `(l, p)` 块组分别路由至不同子模块（例如偶标量组走标量激活，高阶组走门控、逐表示线性或归一化）。

## API {#api}

::: equitorch.nn.SphericalHarmonicEmbedding
::: equitorch.nn.TensorProductMessage
::: equitorch.nn.contraction.ContractionWeights
::: equitorch.nn.SymmetricPolynomial
::: equitorch.nn.gating.SO2GatedMLP
::: equitorch.nn.polynomial.SO2Polynomial
::: equitorch.nn.BilinearGatedProduct
::: equitorch.nn.FocusEdgeAttention
::: equitorch.nn.FocusCompetition
::: equitorch.nn.SphericalMessagePassing
::: equitorch.nn.EquivariantFeedForward
