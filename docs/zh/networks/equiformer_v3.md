# EquiformerV3 的径向端点合并、球面乘积与物理输出

EquiformerV3 以球面节点状态和边局部注意力组织相互作用，径向网络决定两端特征的 degree/频率调制，不变标量控制注意力与球面非线性。全局前馈、预归一化残差和独立输出头连接能量、直接向量/张量及能量导数任务。

来源为 [EquiformerV3 源码](https://github.com/atomicarchitects/equiformer_v3/tree/a7300c58df683dc99cb48027d5bfd4c887486c48/experimental/models/equiformer_v3) 中的 EquiformerV3_OC、Transformer、输入/输出块及数学组件。共享原语执行 SO(2) 线性、表示对齐、门、球面网格、归约与张量重建，网络组合保留该来源的参数结构、随机位置和几何配置。

## 字段、节点表示与图域 {#inputs}

| 字段 | 形状与用途 |
|---|---|
| pos、atomic_numbers | `(N,3)`、`(N,)`，物理坐标和原子序数查表 |
| batch、ptr | `(N,)`、`(B+1,)`，节点归属及显式图数 |
| edge_index | 预构图为 `(2,E)`，第一端 source、第二端 target |
| edge_vectors、edge_lengths | 可选配对几何缓存 `(E,3)`、`(E,1)` |
| unit_shifts、cell | 晶格坐标平移 `(E,3)` 及晶胞 `(B,3,3)` |
| edge_cell_shift | 可选笛卡尔边偏移 `(E,3)` |
| pbc | 现算图按实际周期轴使用 |

节点为 `(N,D,C)`，D=(L+1)^2，C=num_channels，每阶一个 SO(3) 基础副本。局部消息为 `(E,DM,C_local)`，DM=sum_l[2*min(l,M)+1]，频率 m 有 L-m+1 个阶副本。模型在传入工作字典原位写物理输出，key_mapping 解析所声明字段名。

完整模型在每次前向按 edge_index 生成 source_atomic_numbers 和 target_atomic_numbers，各为 `(E,)`。独立 EquivariantGraphAttention 接收这两组边行标签，几何、径向值与端点类型须沿同一边序匹配。

## 现算图、预构图与连续几何 {#geometry}

otf_graph=True 使用共享 radius_graph，根据 pos、batch、ptr、cell/pbc 生成图，并写 edge_index、unit_shifts、edge_cell_shift、edge_vectors、edge_lengths。当前半径图取完整邻居集合，max_neighbors 保存构造元数据。

预构图首先消费同时提供的 edge_vectors/edge_lengths。缺少向量缓存时，有 unit_shifts 和 cell 则按当前位置及晶胞重算；其余情况以 edge_cell_shift 或零偏移求位移与长度

$$
 v_e=r_{target(e)}-r_{source(e)}+s_eA_{batch(source(e))}.
$$

lattice_dtype 指定逐边晶格乘积精度，来源策略为 FP32，None 使用输入精度。应变计算图中的笛卡尔偏移按固定内部键 _displacement 进行相应修正。拓扑、整数平移与连续几何的行域关系见[图处理](../data/processing.md#displacements)。

## 坐标架、系数基与逆向缩放 {#frames}

smooth 采用规范位移和可微双图册，全局系数为规范实基。random_detached/random_masked 采用规范位移的负值，先形成来源随机 +Y 中间架，经循环基变换生成局部 +Z 表示矩阵，全局系数采用 cyclic 基。

random_detached 分离旋转梯度，random_masked 保留来源极轴掩码后的几何导数。直接来源预测和梯度来源预测分别按其实际策略构造，随机横向架每次前向求值。正/逆矩阵为 `(E,DM,D)`、`(E,D,DM)`，M<L 时逆向保留列包含 sqrt((2*l+1)/(2*M+1)) 缩放。

规范向量读出使用 ToEuc，cyclic 配置按其 l=1 系数坐标读出。直接应力头同样接收相应 coefficient_basis，详细约定见[边坐标架](../nn/edge_frames.md)。

## 径向包络与轴对称初始化 {#embedding}

GaussianSmearing 将物理距离展开为 num_radial_basis 个固定 Gaussian 值，PolynomialEnvelope 按 cutoff 计算 p=5 多项式，输出 `(E,1)`。模型先求包络，再展开径向值。

类型表初始化节点零阶。EdgeDegreeEmbedding 拼接可选两端类型嵌入，用 RadialFunction 生成 `(E,L+1,C)` 零频系数，乘包络、逆旋转、按 target 求和并除以 avg_degree，得到初始节点增量。

RadialFunction 使用隐藏 Linear/ScalarLayerNorm/SiLU 及末层线性。use_expand=True 时，degree 参数化要求 L=M，并把逐阶门复制至各 m；频率参数化按 m_block 副本复制同一频率对的门。use_expand=False 返回原始末轴权重，注意力及初始嵌入按各自计划组织这些值。

## 两端拼接、相加与径向参数域 {#merging}

注意力读取两端节点和径向权重。use_add_merge=False 时拼接为 2*C 通道，use_rad_l_parametrization=True 按全局 degree 先乘门再旋转，False 在对齐/截断后按局部频率副本乘门。

use_add_merge=True 要求 degree 参数化，两端分别乘各自径向权重后相加，得到 C 通道再旋转

$$
 u_e=P_MD_e[g_{e,s}\odot x_{source(e)}+g_{e,t}\odot x_{target(e)}].
$$

相加分支在初始化时将径向末层矩阵乘 1/sqrt(2)。各配置的径向门由纯 Gate 执行，SO2Linear 随后在 m=0 以带偏置实线性、在正频率以共享复矩阵混合阶副本与通道。

## 局部激活和额外零频标量 {#activation}

第一层 SO2Linear 返回局部系数与额外 m=0 标量。额外标量首先提供 `(E,H,A)` 注意力打分特征，其余部分按激活组合用于独立标量、门或网格条件。

| 配置族 | 数学作用和匹配 |
|---|---|
| gate | 每阶门为 `(E,L,C_hidden)`，标量另做激活 |
| s2 / sep_s2 | 球面 SiLU，sep 使用独立标量替换零阶 |
| s2_swiglu / sep_s2_swiglu | 通道二分的 SwiGLU，sep 组合独立零阶 |
| sep-merge_s2_swiglu | 独立标量与网格零阶相加 |
| sep_s2_square | 两半通道的逐点乘积及独立零阶 |
| sep-merge_gates2_swiglu | 网格乘积与独立标量条件门、零阶合并 |

SwiGLU/square 的生产者将局部隐藏通道加倍，激活后恢复声明的隐藏宽度。除 H*A 打分通道外，独立标量宽度在 sep_s2 中为 C_hidden，在 sep SwiGLU/square 中为 2*C_hidden，在 gates2 中为 3*C_hidden，在 gate 中为 L*C_hidden。第二层 SO2Linear 将激活结果映射到 H*V 个值通道。

_mem 后缀声明共享 checkpoint 策略，get_activation 将数学操作、独立标量位置与网格重计算分别配置。有限球面求积范围见[网格](../primitives/grid.md#quadrature)，各门与乘积公式见[非线性](../primitives/activations.md)。

## 带包络的注意力与随机位置 {#attention}

打分特征经声明的归一化、激活与 dropout 后，与 alpha_dot `(H,A)` 收缩。alpha_drop 非零时采用 SiLU 并配置标量 dropout，零时采用 SmoothLeakyReLU。RMS 来源预设在 Transformer 和直接力头中将打分归一化设置为 FP32 ScalarNorm。

softcap 对 logits 作 tanh 限幅。设 z 为限幅后对数权重，c_e 为包络，d_exp 为指数位置的 dropout，则稳定化归一化和实际值权重为

$$
 \begin{aligned}
 q_{eh}&=d_{exp}[c_e\exp(z_{eh}-m_{ih})],\\
 \alpha_{eh}&=q_{eh}/\left(\sum_{e':target(e')=i}q_{e'h}+\epsilon\right),\\
 \beta_{eh}&=d_{weight}[c_e\alpha_{eh}].
 \end{aligned}
$$

缺少包络时 c=1，稳定化最大值分离梯度。attn_mask_rate 控制指数 dropout，attn_weights_drop 控制归一化后权重 dropout，value_drop 作用于配置的局部标量/门/网格分支。局部值重塑为 `(E,DM,H,V)`，beta 广播至 DM/V，逆旋转、target 归约和逐阶投影返回 `(N,D,C_out)`。

## 全局前馈、零阶合并和残差 {#ffn}

FeedForwardNetwork 输入/输出为 `(N,D,C_in/C_out)`。use_grid_mlp=True 时，隐藏系数投影到完整 L 的球面网格，按激活配置执行 SiLU、SwiGLU、两半乘积或条件门乘积网络。含 sep 的配置从原输入零阶生成独立标量，含 -merge 时与回投影零阶相加，其余 sep 配置替换零阶。

全局网格 MLP 的 grid_resolution_list 使用 `(纬向数,经向数)` 二元组或 None。use_grid_mlp=False 的 FFN 接受 gate、s2、sep_s2、sep-merge_gates2_swiglu，在两层 SO(3) 线性之间应用对应共享组合。-merge 的第二层零阶输入矩阵在初始化时乘 1/sqrt(2)。

TransBlockV3 采用注意力和 FFN 的两次预归一化残差。图随机深度按图采样，投影 dropout 按 degree 共享表示分量。输入/输出通道改变时，残差捷径使用逐阶线性。

归一化名称 equivariant_layer_norm、sep_layer_norm、merge_layer_norm、merge_layer_norm_attn_rms_norm、merge_rms_norm 对应来源统计预设。合并统计采用声明的通道优先矩顺序，merge_rms_norm 按其预设使用零阶未中心化统计，详见[球面归一化](../primitives/normalization.md)。

## 能量、直接力与直接应力 {#direct-readout}

最终节点归一化后，零阶送入独立 ScalarFeedForward，按图求和并除以固定 avg_num_nodes，得到 total_energy `(B,)`。

direct_prediction=True 且 regress_forces=True 时，独立图注意力输出单通道 l=1，按所选全局基返回 forces `(N,3)`，该头的标量、指数及权重 dropout 均固定为零。直接力头消费 l=1，使用 L≥1。

direct_prediction=True 且 regress_stress=True 时，模型使用 gate FFN 应力头。FeedForwardNetworkStressHead 和可独立使用的 EquivariantGraphAttentionStressHead 要求 L≥2、单输出通道，先对 l≤2 系数按图均值归约，再以 l=0/l=2 重建 stress `(B,9)`。SymmetricTensorReadout 使用声明的 native/cyclic 固定矩阵。

## 能量导数模型与几何计算图 {#gradient-readout}

EquiformerV3GradientModel 注册能量网络于 force_out.func，构造时选择能量分支，由 ForceStressOutput 生成位置力。regress_stress 控制应变、应力及位力分支。

入口建立工作浅副本，对 pos 启用梯度并移除 edge_vectors，能量网络按当前几何重算。导数针对实际 total_energy，包括其固定 avg_num_nodes 缩放

$$
 F=-\frac{\partial\sum_bE_b}{\partial r},\qquad
 \mathcal V_b=-\frac{\partial E_b}{\partial\epsilon_b},\qquad
 \sigma_b=-\mathcal V_b/|\det A_b|.
$$

力为 `(N,3)`，应力/位力为 `(B,3,3)`，应变路线带 batch 时提供 ptr。有晶胞时按其体积求应力，缺少晶胞时应力为空张量。requires_grad 沿输入位置引用生效，已有非叶几何连接按实际图保留，图寿命由共享物理封装的训练/求值策略确定。

```python
import torch
from equitorch.convert.base.graphs import atomic_geometries
from equitorch.processing import ase_neighborlist
from equitorch.nn.models.equiformer_v3 import EquiformerV3EnergyModel,EquiformerV3GradientModel

graph = atomic_geometries({
    "pos":torch.tensor([[.1,.2,.3],[.9,-.1,.4],[-.3,.8,-.2]]),
    "atomic_numbers":torch.tensor([1,6,8]),
},r_max=3.,neighborlist=ase_neighborlist)
config = dict(
    lmax=2,mmax=1,num_channels=3,attn_hidden_channels=4,num_heads=1,
    attn_alpha_channels=2,attn_value_channels=2,ffn_hidden_channels=4,
    num_layers=1,max_num_elements=10,num_radial_basis=4,edge_channels=3,
    cutoff=3.,otf_graph=False,attn_activation="gate",ffn_activation="gate",
    use_grid_mlp=False,regress_stress=True,
)
direct = EquiformerV3EnergyModel(**config)(dict(graph))
assert direct["forces"].shape == (3,3)
assert direct["stress"].shape == (1,9)
gradient = EquiformerV3GradientModel(**config)(dict(graph))
assert gradient["forces"].shape == (3,3)
assert gradient["stress"].shape == (1,3,3)
```

## 重计算、来源状态与验证 {#conversion}

gradient_checkpointing_block_list 每块为整数 0/1，开启的完整块通过共享 checkpoint_call 执行，并以有效数学激活名配置该块。独立 FFN 的 _mem 可控制其网格 MLP 重计算，随机状态和当前连续几何按各执行契约重放。

equitorch.convert.models.equiformer_v3 的完整转换读取来源 direct_prediction、回归输出、实际架、晶格精度、平均节点数和初始归约尺度。来源直接配置对应 random_detached，来源梯度配置对应 random_masked，晶格乘积按来源 FP32 定义。

独立模块与完整模型的转换流程，以及来源纯能量回调如何连接位置和参数导数，见[球面模型转换](../conversion/spherical_models.md)。

激活分支、包络/softmax/dropout 位置和实际网格矩阵在转换中分别核对。来源特定 memory-grid 实现的无效调用由转换入口按实际有效分支识别，验证报告记录具体来源函数与可微观测。数值及参数/混合/高阶范围见[转换验证](../conversion/verification.md)。

## API {#api}

::: equitorch.nn.models.equiformer_v3.EquiformerV3EnergyModel
::: equitorch.nn.models.equiformer_v3.EquiformerV3GradientModel
::: equitorch.nn.models.equiformer_v3.EdgeDegreeEmbedding
::: equitorch.nn.models.equiformer_v3.EquivariantGraphAttention
::: equitorch.nn.models.equiformer_v3.FeedForwardNetwork
::: equitorch.nn.models.equiformer_v3.TransBlockV3
::: equitorch.nn.models.equiformer_v3.SO2Linear
::: equitorch.nn.models.equiformer_v3.SO2MLinear
::: equitorch.nn.models.equiformer_v3.SO3_Linear
::: equitorch.nn.models.equiformer_v3.RadialFunction
::: equitorch.nn.models.equiformer_v3.PolynomialEnvelope
::: equitorch.nn.models.equiformer_v3.get_normalization_layer
::: equitorch.nn.models.equiformer_v3.get_activation
::: equitorch.nn.models.equiformer_v3.has_scalars
::: equitorch.nn.models.equiformer_v3.check_activation_name
::: equitorch.nn.models.equiformer_v3.activation.add_dropout
::: equitorch.nn.models.equiformer_v3.activation.prepare_activation_forward_param
::: equitorch.nn.models.equiformer_v3.FeedForwardNetworkStressHead
::: equitorch.nn.models.equiformer_v3.EquivariantGraphAttentionStressHead
