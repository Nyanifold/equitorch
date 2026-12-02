# GGNN 的 EquFlash 消息与边导数

EquFlash 和 EquFlashV2 由原子类型嵌入、方向条件消息、节点非线性及原子能量读出组成。两者消费准备好的边位移，再对该位移求导形成力与应力。共享张量积处理方向与副本耦合，图组合处理边读取、节点归约和残差位置。

EquFlash 对应 [EquFlash 源码](https://github.com/SamsungDS/GGNN/tree/f57619d9f5d91bb703af573436ac71d66166d356/GGNN/model/EquFlash) 中的模型与网络组件。EquFlashV2 对应 [EquFlashV2 源码](https://github.com/SamsungDS/GGNN/tree/f57619d9f5d91bb703af573436ac71d66166d356/GGNN/model/EquFlashV2) 中的 equflash/nequip 交互分支和前馈模块。

## 图数据与物种编号 {#inputs}

两个模型的能量入口使用同一组字段。

| 字段 | 形状与含义 |
|---|---|
| atom_types | `(N,)`，模型全局物种表中的整数编号 |
| edge_index | `(2,E)`，第零行接收中心，第一行发送邻居 |
| edge_vec | `(E,3)`，发送端减接收端并加实际周期位移 |
| batch | 可选 `(N,)` 图编号 |
| natoms | 可选 `(B,)` 图节点数，长度确定显式图数 |

消息沿第 1 行发送到第 0 行，几何定义为

$$
 v_e=r_{edge[1,e]}-r_{edge[0,e]}+\mathrm{shift}_e.
$$

模型直接消费 edge_vec。位置更新后，数据准备方须同步更新边几何及其图连接。有 batch 时，AtomicReduce 优先使用 natoms 的长度保留空图，否则从非空 batch 推导图数。无 batch 时输出单图标量能量。

构造前通过显式 type_map 固定原子序数到零起始类型行的双射，各结构共享同一 SpeciesTable。OneHotNodeEmbedding 读取 atom_types，按模型参数的 dtype/device 生成 one-hot，再用块线性写节点字段 x。初始只有可达偶标量输出非零，其他表示由方向消息建立。

对力或应力的任一请求都会调用完整 ForceStressOutputFromEdge，因此还需 batch、natoms 和 cell `(B,3,3)`。完整模型在能量前向前对 edge_vec 原位启用梯度，在外部 no_grad 环境中也启用所需求导。独立 `forward_energy(graph)` 按调用方梯度上下文运行并返回工作字典。

## 表示与通道构造 {#representations}

各节点字段采用规范扁平 `(N,dim_irreps)`。配置中的普通 irreps 包含实际 multiplicity，卷积的独立 C 由 channels 声明，基础副本数为实际 multiplicity/C。该整除关系在构造期验证，前向按固定布局执行。

自动 generate_irreps 从 `channel` 个不变标量出发，逐层枚举最高阶内的 CG 可达标签，将最后输出固定为相同的标量表示，再反向筛选能通向读出的中间标签。手工 irreps_manual 直接声明每层节点表示，列表长度减一为交互层数。

`is_parity=True` 使用 O(3) 表示，边球谐的宇称为 $(-1)^l$，标量门使用 `0e`。`is_parity=False` 使用无宇称的 SO(3) 表示，边球谐与隐藏特征按角动量声明，标量门使用 `0`。转换该配置时，来源的全偶标签按角动量映射到目标 SO(3) 标签，再按实际副本顺序和耦合系数搬运权重。两种配置的门值都在同一高阶副本的全部 $m$ 分量上共享。

EquFlash 的 convolution_channels 默认为自动配置的 channel，手工 irreps 默认为 1。contraction_channels 独立声明多体收缩的 C，可为所有层共用的整数或逐层列表。EquFlashV2 的 conv_kwargs.channels 使用相同的自动/手工默认规则，显式值优先。

V2 另以 declaration_orders 保存各层原始块序和重复项，irreps_manual 保存合并后的规范表示。非线性的 irreps_scale 对每个原始 term 先取 `int(mul*scale)`，再合并同标签，因此缩放前的原始副本声明参与数学配置。

## 边嵌入与距离支持域 {#embedding}

EdgeEmbedding 读取 edge_vec，写入下列字段。

| 字段 | 形状 |
|---|---|
| edge_length | `(E,)` |
| edge_embedding | `(E,K)`，径向基乘包络 |
| edge_attr | `(E,(L+1)^2)`，单副本球谐 |

径向基的定义为

$$
 B_n(r)=\frac{2}{r_c}\frac{\sin(\omega_nr)}r,
 \qquad \omega_n^{init}=n\pi/r_c,
 \qquad R_n(r)=B_n(r)c(r).
$$

频率默认可训练，radial_basis.trainable_coeff=False 时为持久缓冲区。该包装采用 r=0 未定义的直接商，图准备应排除零长边。频率和消息分母初始使用 FP32，后续 dtype/device 由标准 Module.to 控制。

cutoff_function_name 支持 poly_cut 和 XPLOR。两种 GGNN 包装均保留相应多项式在截止半径之外的延拓，实际边支持域由输入邻居图控制。XPLOR 还读取 cutoff_on，需小于 cutoff。具体公式与标量核见[径向函数](../primitives/radials.md)。

SphericalEncoding 用 cartesian_order=(2,0,1) 连接物理 xyz 和参考 e3nn 系数基。normalize_sph=True 只保留方向，False 使用齐次球谐多项式。模型配置默认 True，独立 EdgeEmbedding 的参数默认 False。

## 带权卷积的两类输出副本 {#convolution}

IntegratedConv 和 V2 FullConv 为每条允许的 CG 路径保留独立输出副本

$$
 m_i=d^{-1}\sum_{e:edge[0,e]=i}
 \operatorname{TP}_{u1u}\!\left(x_{edge[1,e]},Y_e;
 \operatorname{MLP}(R_e)\right).
$$

两者使用 TensorProductMessage 和 VarianceScalarMLP。球谐保留单通道，路径与通道权重由径向网络产生。构造参数 irreps_out 在这两类卷积中指定保留标签，实际输出 multiplicity 由独立路径决定，后续 Linear 再混合到所需宽度。

EfficientConv 直接声明目标输出表示，并只保留输入基础副本编号与输出基础副本编号相同的路径。同一路径两端的实际 multiplicity 必须相同，多个合法角耦合在声明的输出副本上汇合。它使用同一带权消息原语及显式副本计划。

卷积统一在聚合后除以标量 denominator。分母以 Parameter 保存，train_denominator 决定训练标志。其数值须适合除法。V1 的 conv_type=e3nn/cueq/flashtp 作为来源配置保存，原生计算由共享原语执行。use_lammps_mliap=True 的通信前向会抛出 NotImplementedError，独立模型使用普通准备图入口。

## EquFlash 的交互和前馈 {#v1}

V1 每层先构造线性自连接，再执行卷积和非线性

$$
 u=\mathcal A\!\left[L_2\operatorname{Conv}(L_1x)+L_{sc}x\right].
$$

self_connection 使用 linear。gate 分支先生成高阶门槽，EquivariantGate 对标量及门分别应用二阶矩归一化激活，再以共享 Gate 缩放高阶分量。门槽属于卷积输出的平凡表示，非线性后被消费。

symmetric_contraction=True 时，非线性采用 storage=flat、basis_mode=recursive 的 SymmetricPolynomial，C 由 contraction_channels 明确给出，基础 multiplicity 可随表示块变化。次数、参数坐标与可达性见[多体缩并](../primitives/irreps_product.md)。

feed_forward=True 再接

$$
 y=u+L_{ff,2}\operatorname{Gate}(L_{ff,1}u).
$$

该前馈保持输入/输出节点表示。各层从同一字典读取 x、edge_index、edge_embedding、edge_attr，仅覆盖 x。独立组合的 key_mapping 作用于其直接访问字段。

## EquFlashV2 的残差位置与非线性 {#v2}

interaction_type=equflash 使用前置 RMS 归一化和后置残差

$$
 u=L_2\operatorname{Conv}\!\left[L_1\operatorname{Norm}(x)\right],
 \qquad y=L_3\mathcal A(u)+\operatorname{skip}(x).
$$

interaction_type=nequip 使用

$$
 y=\mathcal A\!\left[L_2\operatorname{Conv}(L_1x)+\operatorname{skip}(x)\right].
$$

完整 V2 构造器要求该分支实际非线性输出与声明层输出一致。sc_type 可选固定 IrrepsRoute 或可学习 Linear，固定路由按完整表示副本工作。equflash 的 after_nonlinear 可选 linear 或在表示完全匹配时用 identity。

nonlinear_type 支持 gate、bilinear_gate 和 symmetric_contraction，分别复用 IrrepsGatedActivation、BilinearGatedProduct 和 SymmetricPolynomial。后者要求原始 term 的实际 multiplicity 统一，以该值作 C，每个原始 term 一个基础副本，重复标签合并后可以有多个基础副本。非线性 options 中存在 irreps_scale 时采用逐原始 term 缩放，否则使用显式 irreps 或层输出声明。

feedforward_type=feedforward 时，各交互后接

$$
 y=L_{ff,2}\mathcal A\!\left[L_{ff,1}\operatorname{Norm}(x)\right]
 +\operatorname{skip}(x).
$$

identity 则直接传递。共享统计与非线性见[归一化](../primitives/normalization.md)和[相互作用](../nn/interactions.md)。

## 块线性、原子能量与图归约 {#readout}

GGNN Linear 以 PerIrrepLinear 混合同标签副本，再经 IrrepsRoute 放入完整输出。没有输入路径的输出块线性贡献为零，平凡表示仍可持有独立偏置。匹配块的偏置由块线性持有，缺失输入路径的标量偏置由 unmatched_bias 持有。

AtomicReduce 对节点执行两层偶标量线性读出与逐物种仿射

$$
 e_i=s_{z_i}L_2L_1x_i+b_{z_i},\qquad E_b=\sum_{i:b(i)=b}e_i.
$$

中间标量宽度由规范输入第一个块的维数整除二确定。常规末层以至少两个副本的 0e 连接该读出。两层之间直接做线性组合。

SpeciesWiseRescale 的标量配置使用 Python float，逐物种列表按原子序数索引，再依 type_map 排成模型行。scale/shift 是独立冻结或可训练 Parameter，初始 FP32。查表和仿射细节见[标量缩放](../nn/scalar_scaling.md)。

atomic_energy 形状 `(N,1)`，有 batch 时 total_energy 为 `(B,)`，无 batch 时为零维标量。完整 forward 新建输出字典，将 total_energy 以 energy 命名，并按配置返回物理量。内部 forward_energy 原位写入特征和能量字段。

## 边导数、应力与返回形状 {#derivatives}

令 $g_e=\partial E/\partial v_e$，边读出使用

$$
 F_i=\sum_{e:edge[0,e]=i}g_e-\sum_{e:edge[1,e]=i}g_e,
 \qquad S_b=\sum_{e\in b}v_e\otimes g_e.
$$

默认按发送节点、图归约。V1 应力为 $S_b/\det(cell_b)$，V2 先对 S 取对称部分。体积采用有符号行列式，输入方提供有限非零体积。独立读出 per_graph=False 使用所有节点的全局和，再对提供的晶胞广播。

| 完整 forward 输出 | 形状 |
|---|---|
| energy | 批模式 `(B,)`，无 batch 的纯能量模式为标量 |
| atomic_energy | `(N,1)` |
| forces | regress_forces=True 时为 `(N,3)` |
| stress | regress_stress=True 时为 `(B,9)`，笛卡尔行优先展平 |

训练时保留导数图用于后续能量、力和应力损失。评估读出 create_graph=False、retain_graph=False，后续再次反向需按实际图状态组织。能量与边张量未连接时，原生读出返回规范零，来源读出的这一情形会报错，转换验证据实际来源连接范围核对。

```python
import torch
from equitorch.nn.models.ggnn import EquFlash

model = EquFlash({
    "type_map": {1: 0, 6: 1}, "channel": 2, "lmax": 1,
    "num_convolution_layer": 2, "scale": 1., "shift": 0.,
    "cutoff_function": {"cutoff_function_name": "poly_cut"},
    "radial_basis": {"radial_basis_name": "bessel", "bessel_basis_num": 3},
    "weight_nn_hidden_neurons": [4],
    "act_scalar": {"e": "silu", "o": "tanh"},
    "act_gate": {"e": "silu", "o": "tanh"},
})
graph = {
    "atom_types": torch.tensor([0, 1]),
    "edge_index": torch.tensor([[0, 1], [1, 0]]),
    "edge_vec": torch.tensor([[1., 0., 0.], [-1., 0., 0.]]),
    "batch": torch.zeros(2, dtype=torch.long), "natoms": torch.tensor([2]),
    "cell": torch.eye(3).unsqueeze(0),
}
result = model(graph)
assert result["energy"].shape == (1,)
assert result["stress"].shape == (1, 9)
```

V2 将径向隐藏宽度放入交互的 conv_kwargs。下面在同一准备图上构造副本对齐的卷积，实际表示仍由各层声明决定。

```python
from equitorch.nn.models.ggnn import EquFlashV2

model_v2 = EquFlashV2({
    "type_map": {1: 0, 6: 1}, "channel": 2, "lmax": 1,
    "num_convolution_layer": 2,
    "cutoff_function": {"cutoff_function_name": "poly_cut"},
    "radial_basis": {"radial_basis_name": "bessel", "bessel_basis_num": 3},
    "interaction_kwargs": {
        "conv_type": "efficient", "conv_kwargs": {"weight_nn_layers": [4]},
    },
    "feedforward_type": "identity",
})
result_v2 = model_v2(graph)
assert result_v2["energy"].shape == (1,)
assert result_v2["stress"].shape == (1, 9)
```

## 来源转换与状态 {#conversion}

`equitorch.convert.models.ggnn.convert_atomic_data` 接收含 atomic_numbers、pos、edge_vec、edge_index、batch、natoms、cell 的完整来源图，用模型 SpeciesTable 写 atom_types。返回新字典并保留张量存储和 AD 连接，使用来源后端已经准备的实际 edge_vec。来源图生成器的周期偏移符号随后端定义，输入转换消费其完整几何结果。

convert_weights 将物种行、原始块序、实际 TP 路径及归一化、门副本顺序和缩并投影组织为 ConversionSession 映射。V1 投影缩并保留来源冗余参数坐标，V2 joint 参数化使用其相应计划。固定 SkipId 核对完整 m 分量和目标副本系数。所有映射及覆盖检查成功后提交目标状态，失败记录到报告。

转换还核对应力对称化、逐图/全局归约和参数训练标志。完整来源的数值能力受其 dtype、后端及高阶自动微分实现约束，验证范围通过 VerificationReport 声明。接口见[转换与验证](../conversion/index.md)。

## API {#api}

::: equitorch.nn.models.ggnn.EquFlash
::: equitorch.nn.models.ggnn.EquFlashV2
::: equitorch.nn.models.ggnn.generate_irreps
::: equitorch.nn.models.ggnn.OneHotNodeEmbedding
::: equitorch.nn.models.ggnn.EdgeEmbedding
::: equitorch.nn.models.ggnn.BesselBasis
::: equitorch.nn.models.ggnn.PolynomialCutoff
::: equitorch.nn.models.ggnn.XPLORCutoff
::: equitorch.nn.models.ggnn.SphericalEncoding
::: equitorch.nn.models.ggnn.IntegratedConv
::: equitorch.nn.models.ggnn.Linear
::: equitorch.nn.models.ggnn.EquivariantGate
::: equitorch.nn.models.ggnn.InteractionBlock
::: equitorch.nn.models.ggnn.FeedForward
::: equitorch.nn.models.ggnn.v2.FullConv
::: equitorch.nn.models.ggnn.v2.EfficientConv
::: equitorch.nn.models.ggnn.v2.nonlinearity
::: equitorch.nn.models.ggnn.v2.InteractionBlockV2
::: equitorch.nn.models.ggnn.v2.FeedForwardBlockV2
::: equitorch.nn.models.ggnn.AtomicReduce
::: equitorch.nn.models.ggnn.SpeciesWiseRescale
::: equitorch.nn.models.ggnn.ForceStressOutputFromEdge
