# EquiformerV2 的局部注意力与球面前馈

EquiformerV2 将球面节点状态旋转到各边的局部 SO(2) 表示，以径向调制、逐频率卷积和不变注意力更新消息，再旋回并归约到目标节点。全局前馈通过标量门或球面网格形成非线性，能量与直接力分别使用独立输出组合。

来源为 [EquiformerV2 源码](https://github.com/atomicarchitects/equiformer_v2/tree/d5ad4be729b56f74012ebb7f097f77c5b00a1004/nets/equiformer_v2) 中的 EquiformerV2_OC20、输入块、Transformer、SO(2)/SO(3) 线性及径向组件。EquiformerV2EnergyModel 组织显式预构图的完整本机网络，共享原语负责表示、对齐、线性、门、网格、归约及随机正则。

## 显式几何和单分辨率节点链 {#inputs}

| 输入字段 | 形状与消费 |
|---|---|
| pos、atomic_numbers | `(N,3)`、`(N,)`，节点域、精度及原子序数查表 |
| edge_index | `(2,E)`，第零行为 source，第一行为 target |
| edge_vectors、edge_lengths | `(E,3)`、`(E,1)`，已准备的规范几何 |
| batch、ptr | `(N,)`、`(B+1,)`，图归属及显式图数 |

模型原位写入 total_energy `(B,)`、forces `(N,3)` 并返回同一字典，默认字段可由 key_mapping 映射。pos 提供节点数及存储精度，角向与距离运算消费 edge_vectors/edge_lengths。位置或晶胞变化后，调用方按当前拓扑重新计算这两个连续几何字段，实际 AD 连接由几何准备保留。

网络节点为 `(N,D,C)`，D=(L+1)^2，每阶一个 SO(3) 基础副本，C=sphere_channels。局部保留 |m|≤M，DM=sum_l[2*min(l,M)+1]。整网使用 `[L]`、`[M]` 单分辨率列表，直接力头消费 l=1，使用 L≥1。

## 坐标架、截断和实基 {#frames}

frame_policy=smooth 使用规范边向量及双图册 +Z 几何，节点系数采用规范全局实基，直接向量读出通过 ToEuc 恢复 XYZ。frame_policy=random_detached 消费规范向量的负值，以来源随机辅助轴构造 +Y 中间架，再经 EdgeFrame 的循环基变换生成局部 +Z 表示矩阵。该策略分离旋转梯度，全局系数采用 cyclic 基，直接向量头按该基的读出坐标返回 XYZ。

EdgeFrame 返回 `(E,DM,D)` 正向和 `(E,D,DM)` 逆向矩阵。M<L 时，逆向保留列按 sqrt((2*l+1)/(2*M+1)) 缩放，正向对齐及逆向恢复分别使用 SO3ToSO2Aligned/SO2AlignedToSO3。

随机来源架每次调用采样横向轴。原生 smooth 的几何梯度和来源分离旋转的输入 AD 由各策略声明，具体定义见[边坐标架](../nn/edge_frames.md)。精确来源数值转换按其架和系数坐标构造目标。

## 类型、径向与轴对称边初始化 {#embedding}

sphere_embedding 初始化节点 l=0。距离展开默认使用固定 GaussianSmearing，distance_expansion_factory 可构造实际来源的距离模块，输出宽度与 num_distance_basis 一致。工厂在节点表之后调用，保持所声明的初始化次序。

GaussianRadialBasisLayer 提供带可训练输入仿射、中心和宽度的来源 Gaussian 组合

$$
 B_n(r)=\frac{1}{\sqrt{2\cdot3.14159}\,s_n}
        \exp\!\left[-\frac{(ar/r_c+b-\mu_n)^2}{2s_n^2}\right],\qquad
 s_n=|\sigma_n|+10^{-5}.
$$

use_atom_edge_embedding 启用两端类型嵌入，share_atom_edge_embedding=True 时由模型共享表生成边标量，否则各输入/注意力组合持有自己的两端表。RadialFunction 使用隐藏 Linear/ScalarLayerNorm/SiLU 及末层线性。

EdgeDegreeEmbedding 从边标量生成每阶 m=0 系数，经逆旋转和 target 归约后除以 avg_degree，加入初始节点。该组合使用所传逆矩阵的实际截断/缩放，模型从输入距离计算径向值。

## 端点对齐与双 SO(2) 卷积 {#local-message}

SO2EquivariantGraphAttention 读取两端节点并拼接为 2*C 通道。use_m_share_rad=True 时先按全局 degree 用径向门调制，再旋转/截断；False 时第一层 SO2_Convolution 在局部频率空间内应用径向门。

第一层卷积输出 hidden_channels 个张量通道，并在零频返回额外注意力/激活标量。正频率使用共享 SO2Linear 的复矩阵，零频使用带偏置实线性。局部激活在截断 l_major 次序中计算，m_block 与该次序之间由显式索引计划连接。

use_gate_act=True 使用每阶标量门，额外标量宽度为 H*A+L*C_hidden；否则为球面 SiLU，use_sep_s2_act=True 时额外返回 H*A+C_hidden，并以独立标量分支替换零阶。H=num_heads，A=attn_alpha_channels。

第二层卷积将消息映射为 H*V 通道，V=attn_value_channels。每个头的 V 个值通道独立于表示轴，所有分量按同一不变头权重缩放。

## 不变打分、邻居归一化与聚合 {#attention}

第一层额外输出的注意力标量重塑为 `(E,H,A)`，按需执行最后一轴 LayerNorm，经 SmoothLeakyReLU 后与 alpha_dot `(H,A)` 收缩

$$
 q_{eh}=a_h^{\mathsf T}\phi(\operatorname{Norm}(s_{eh})),\qquad
 \alpha_{eh}=\frac{\exp(q_{eh}-m_{ih})}
 {\sum_{e':target(e')=i}\exp(q_{e'h}-m_{ih})+10^{-16}}.
$$

组最大值 m_ih 在稳定化分支分离梯度。ScatterSoftmax 按 target 分组，alpha_drop 在 softmax 后应用。use_s2_act_attn 的独立打分分支受当前构造断言约束，公开组合使用 False。

消息为 `(E,DM,H,V)`，权重广播至表示及 V 轴，逆旋转后按 target 求和，再由 SO3_LinearV2 将 H*V 映射为 output_channels

$$
 y_i=L_{proj}\sum_{e:target(e)=i}D_e^{-1}[\alpha_e\odot v_e].
$$

这一层的 wigner/wigner_inv 为本次前向显式参数，原子序数与边标量的行分别对应当前节点和当前边。

## 球面前馈与有效非线性分支 {#ffn}

FeedForwardNetwork 在两层逐阶通道线性之间组织非线性，输入/输出为 `(N,D,C_in/C_out)`。

use_grid_mlp=True 时，第一层隐藏系数投影到完整球面，执行三层无偏置隐藏通道 MLP 和两次 SiLU，再回投影。use_sep_s2_act 还从原输入零阶生成独立标量并替换回投影的零阶。

use_grid_mlp=False 且 use_gate_act=True 时采用谱域门，该分支由门的标量通道定义。两者均 False 时，use_sep_s2_act 选择普通球面 SiLU 或独立零阶替换。FFN 按这些互斥条件构造有效分支。网格使用 component 归一化、e3nn 投影尺度及所声明采样分辨率，其有限采样性质见[网格原语](../primitives/grid.md#quadrature)。

## 预归一化残差与随机正则 {#transformer}

TransBlockV2 的两次预归一化残差为

$$
 u=x+\operatorname{Drop}_{attn}[\operatorname{GA}(\operatorname{Norm}_1x)],\qquad
 y=L_{shortcut}u+\operatorname{Drop}_{ffn}[\operatorname{FFN}(\operatorname{Norm}_2u)].
$$

Norm 采用 degree/higher/all 的来源预设。GraphDropPath 按图采样，投影随机失活的掩码在完整表示上共享。两个残差分支分别调用其随机操作，输出通道改变时 shortcut 使用逐阶线性。

整网的注意力 alpha_drop 固定为 0，drop_path_rate 和 proj_drop 传入所有块。显式 num_graphs 可供图随机深度保持空图域。掩码与逐次随机样本的契约见[随机正则](../nn/regularization.md)。

## 能量与独立直接力 {#readout}

最终归一化后的节点送入两个独立组合。energy_block 是输出一个通道的全局 FFN，仅取 l=0，按图求和并除以固定 avg_num_nodes。force_block 是输出一个通道的局部注意力，取其 l=1 并按 frame_policy 的坐标读出生成物理力

$$
 E_b=\bar N^{-1}\sum_{i\in b}\operatorname{FFN}_E(x_i)_{0},\qquad
 F_i=C_{vector}\operatorname{GA}_F(x)_i^{(1)}.
$$

两头具有各自参数。规范图可通过 atomic_geometries 准备，模型直接消费该几何字段。

```python
import torch
from equitorch.convert.base.graphs import atomic_geometries
from equitorch.processing import ase_neighborlist
from equitorch.nn.models.equiformer_v2 import EquiformerV2EnergyModel

graph = atomic_geometries({
    "pos":torch.tensor([[.1,.2,.3],[.9,-.1,.4],[-.3,.8,-.2]]),
    "atomic_numbers":torch.tensor([1,6,8]),
},r_max=3.,neighborlist=ase_neighborlist)
model = EquiformerV2EnergyModel(
    lmax=1,mmax=1,sphere_channels=3,attn_hidden_channels=4,
    num_heads=1,attn_alpha_channels=2,attn_value_channels=2,
    ffn_hidden_channels=4,num_layers=1,max_num_elements=10,
    edge_channels=3,num_distance_basis=4,cutoff=3.,use_gate_act=True,
)
result = model(graph)
assert result["total_energy"].shape == (1,)
assert result["forces"].shape == (3,3)
```

## 多分辨率 SO(2) 子模块 {#resolutions}

独立 SO2_Convolution 和 SO2_Linear 接收 SphericalLayout.from_resolutions(lmax_list,mmax_list)。同一频率中的基础副本来自各分辨率实际保留的角阶

$$
 \mu_m=\sum_r\mathbf1_{|m|\le M_r}\max(L_r-|m|+1,0).
$$

规范副本编号和 component_order 同时进入径向门及 SO2Linear。正频率 cos/sin 共享同一径向标量，复卷积可混合两分量，实 SO2_Linear 对两分量使用同一矩阵。原始分辨率优先数据通过布局计划转换为所声明规范存储，多分辨率的局部系数支持域见[球面布局](../irreps/layout.md)。

## 来源状态和数值验证 {#conversion}

equitorch.convert.models.equiformer_v2 提供图输入转换、来源图对象、完整/独立线性状态转换及数值验证。完整参考数值对照按来源 random_detached 架、实际距离模块、固定平均节点数与初始化归约尺度构造目标。

独立矩阵、注意力/FFN和完整来源模型的入口选择、对象准备及可执行配对示例见[球面模型转换](../conversion/spherical_models.md)。

来源 RotationToWignerDMatrix 按 Torch 默认 dtype 分配表示矩阵，FP64 来源前向在同一默认精度上下文中求值。来源矩阵的实际精度与原生几何计算精度分别按各端调用记录。

球面网格的实际矩阵按来源转移，模型和子模块的激活选择、dropout 槽及 softmax 算术按结构核对。转换报告覆盖实际学习参数和固定状态，数值范围由[验证报告](../conversion/verification.md)记录，组合检查见[注意力与随机转换](../conversion/stochastic.md)。

## API {#api}

::: equitorch.nn.models.equiformer_v2.EquiformerV2EnergyModel
::: equitorch.nn.models.equiformer_v2.EdgeDegreeEmbedding
::: equitorch.nn.models.equiformer_v2.SO2EquivariantGraphAttention
::: equitorch.nn.models.equiformer_v2.FeedForwardNetwork
::: equitorch.nn.models.equiformer_v2.TransBlockV2
::: equitorch.nn.models.equiformer_v2.SO2_Convolution
::: equitorch.nn.models.equiformer_v2.SO2_Linear
::: equitorch.nn.models.equiformer_v2.SO3_LinearV2
::: equitorch.nn.models.equiformer_v2.RadialFunction
::: equitorch.nn.models.equiformer_v2.GaussianRadialBasisLayer
::: equitorch.nn.models.equiformer_v2.make_grid_activation
::: equitorch.nn.models.equiformer_v2.get_normalization_layer
