# MACE 的环境消息、多体收缩与能量读出

MACE 将方向条件消息聚合为原子环境，再以同一环境的对称幂表达多体相关，逐层读出原子贡献并求图能量。本包将这些步骤连接到共享张量积消息、条件收缩、标量网络和能量导数封装。

实现依据 [MACE 网络组件](https://github.com/ACEsuit/mace/tree/4d2da09413ac1407f37cdbb6b81fa28e4c15655e/mace/modules) 中的 models.py、blocks.py、irreps_tools.py、symmetric_contraction.py 与 gate.py。原生入口为 `equitorch.nn.models.mace.MACE` 和 `ScaleShiftMACE`，基础模块位于同一子包。

## 表示和层间匹配 {#representations}

常规 O(3) 配置的边方向为极向量，球谐使用 `0e+1o+2e+...`，球谐组合采用 cartesian_order=(2,0,1)，对物理 xyz 向量产生来源 e3nn 系数基。隐藏特征的旋转作用需与该基匹配，见[球谐基声明](../primitives/spherical_harmonics.md#embedding)。节点类型属性为 `num_elements x 0e`，初始节点嵌入为偶标量通道。

MACE 风格的普通 hidden_irreps 字符串将各块相同 multiplicity 作为独立 C。例如 `"32x0e+32x1o+32x2e"` 解析为基础 `1x0e+1x1o+1x2e` 和 C=32。该字符串入口要求各块 multiplicity 一致。显式 ChanneledIrreps 或 `(base,C)` 保留给定基础副本数及 C，仍需满足整网各投影与产品块的通道匹配。

特征在模块间使用扁平 `(m,base_copy,channel)` 存储，形状为 `(N,D_base*C)`。缩并入口通过 IrrepsReshape 暂时形成 `(N,D_base,C)`。独立模块的显式通道由构造声明，完整网络的嵌入宽度取隐藏偶标量的实际副本数。

首个交互的目标表示由边球谐确定。后续目标在隐藏包含 0o 时构造各阶双宇称，否则使用自然宇称球谐标签。每个产品块将交互环境映射到该层隐藏表示。单交互配置输出取隐藏首个规范块，多交互默认也只在末层保留首块，keep_last_layer_irreps 可保留多交互末层完整隐藏。

模块实际保存 `force_out.func.node_feats_segments`，记录每层产品输出的实际表示。拼接节点特征的宽度为这些分段维数之和，分段布局与单层最后特征分别定义。

## 输入字典与模型所有权 {#inputs}

完整模型的默认字段如下，可用 key_mapping 重映射受支持的逻辑字段。

| 字段 | 形状与含义 |
|---|---|
| pos | 浮点 `(N,3)` 笛卡尔位置 |
| node_attrs | `(N,S)` 元素标量属性，S=num_elements，常规为 one-hot |
| edge_index | INT64 `(2,E)`，source 在前、target 在后 |
| batch | `(N,)` 图编号 |
| ptr | `(B+1,)`，显式图数 B |
| cell | 共享或逐图 `(3,3)` / `(B,3,3)` 晶胞 |
| unit_shifts | `(E,3)` 整数晶格平移 |
| head | 可选固定键 `(B,)` 输出头编号，默认每图第零头 |
| conditions | 联合条件配置时必需的固定外层字典，内键来自 condition_specs |

位置、晶胞、偏移与边序须共同定义同一几何。类型通道顺序与 atomic_energies、atomic_numbers 及条件权重表一致。使用类型依赖距离变换或 ZBL 时，核电荷表需要覆盖全部元素。

入口建立浅副本，将共享位置张量启用梯度，并移除已有缓存边向量。能量子模块唯一注册在 `model.force_out.func`，导数封装通过该子模块前向计算。返回结果包含中间字段，输入映射保留原条目，位置张量的梯度属性与输入共享。

## 从节点类型到环境消息 {#interaction}

LinearNodeEmbeddingBlock 使用 PerIrrepLinear 将 `(N,S)` 类型属性映射为 `(N,C_embed)` 偶标量。AtomicEnergiesBlock 将属性与固定 `(H,S)` 基线表相乘，返回 `(N,H)`，按每个节点所属图的 head 选择基线。

边向量按位置与周期晶格平移重新计算，长度为 `(E,1)`。SphericalHarmonicEmbedding 生成 `(E,D_SH)`，其中每个声明阶一个方向副本。RadialEmbeddingBlock 生成 `(E,K_radial)`，距离基与包络见下一节。

RealAgnosticResidualInteractionBlock 使用

$$
 m_i=\bar d^{-1}L\sum_{e:t(e)=i}
 \operatorname{TP}_{u1u}[L_{up}h_{s(e)},Y_e;\operatorname{MLP}(R_e)c_e],
$$

$$
 sc_i=\operatorname{PerIrrepsBilinear}(h_i,a_i).
$$

输入升维和消息后投影使用逐表示线性，路径权重由 VarianceScalarMLP 生成，radial_MLP 给出隐藏宽度，输入径向基宽和输出路径权重宽由组合补齐。TensorProductMessage 按 source 读取并向 target 求和，单通道方向属性共享到各通道。归一化除以固定 avg_num_neighbors。

交互输出 `node_features` 为环境消息，`node_features_sc` 为独立自连接，后者交给产品块相加。交互块更新并返回同一字典，默认消费 node_attrs、node_features、edge_attrs、edge_embedding、edge_index 及可选 edge_cutoff。

## 径向基、距离变换与成对排斥 {#radial}

RadialEmbeddingBlock 支持 Bessel、高斯及 Chebyshev。包络在原始长度上计算，类型距离变换先作用于基函数输入。apply_cutoff=True 时返回 `basis*cutoff` 和 None，关闭时返回基与独立 `(E,1)` cutoff，后者在交互权重处相乘。

Bessel 使用直接 sin/r 表达式，零距离处属于其未定义域。高斯宽度为 `r_max/max(num_bessel-1,1)`。Chebyshev 使用实际距离、起始一阶的连续基，按来源行为分离基函数的距离梯度，包络仍可微。

AgnesiTransform 以两端共价半径平均值 r0 计算

$$
 T(r)=\left[1+a\frac{(r/r_0)^q}{1+(r/r_0)^{q-p}}\right]^{-1}.
$$

SoftTransform 以两端半径和确定内外过渡尺度，使用 tanh 将近场映回平滑距离。两者从 node_attrs 的 argmax 选择核电荷，类型输入按此离散策略解释。

ZBLBasis 在共享屏蔽 Coulomb 内核之外乘共价半径和对应的多项式包络，每条有向边贡献一半到接收原子。返回 `(N,)` 原子排斥能。参数、固定半径及源常量的状态由具体径向模块保存。

## 环境对称幂与自连接 {#products}

EquivariantProductBasisBlock 在显式 `(N,D_env,C)` 环境上调用 SymmetricContraction

$$
 w_i=\sum_z a_{iz}W_z,\qquad
 h_i^{next}=L\operatorname{SC}(m_i;w_i)+sc_i.
$$

条件权重由 ContractionWeights 按次数、输出标签和输出副本分段保存。普通条件模式需要正整数 num_elements，类型无关模式使用一行共享表。use_agnostic_product=True 使用单行共享参数，调用时可显式传入 node_attrs=None。普通条件路径按实际标量属性线性混合，支持软属性及其梯度。

correlation 可为共同最大次数或逐交互列表。use_reduced_cg=True 选择 per_irrep 约简基，关闭时为 recursive 路径参数。原始非零 CG 路径和相同输入的多项式可达性分别记录，详见[多体缩并](../primitives/irreps_product.md#basis)。

`mace_trainability(plan)` 根据来源的次数标记与降序参数列表生成每段训练标志。该配置可使原始零基段作为可训练坐标，或使非零段冻结，转换时还检查来源实际 requires_grad。数学基活跃性与来源参数冻结策略通过各自字段保留。

use_sc 控制有提供 sc 时是否相加。首层自连接使用与首交互类名称匹配的 Residual 配置，后续产品块启用自连接。最终输出恢复扁平节点布局。

## 联合条件与图基线 {#conditions}

提供非空 condition_specs 时，ScalarConditionEmbedding 将条件编码为初始节点标量并加到类型嵌入。use_embedding_readout=True 时，该表示还产生额外图基线，累加到 e0。节点基线 node_e0 保持原子能量表的值，atomic_energy 汇总该节点基线、排斥和逐层读出，额外嵌入项按图基线单独计入总图能量。总图能量与逐原子能量求和的对应关系需同时计入该项。

## 输出头、能量贡献与标定 {#readouts}

LinearReadoutBlock 将隐藏特征映射为 `(N,H)` 标量。NonLinearReadoutBlock 依次使用两级逐表示线性与采样二阶矩缩放的激活，多头且提供节点 head 编号时，在中间隐藏块使用 one-hot 掩码。整网按节点所属图选择最终 head 列。

默认各层设读出，多交互的最后读出为指定 readout_cls。use_last_readout_only 选择单个末层读出时，能量使用该层特征。模型能量由原子基线、可选排斥及读出和构成

$$
 E_b=E_b^0+E_b^{pair}+\sum_k\sum_{i:b(i)=b}e_i^{(k)}.
$$

ScaleShiftMACE 将排斥及各层读出先在原子域求和，再按 head 缩放和偏移，最后与未缩放基线相加。其 atomic_energy 将节点基线与缩放交互各转换为 FP64 后相加，图能量保持实际归约精度。


## 返回键和物理导数 {#outputs}

| 返回字段 | 形状 |
|---|---|
| total_energy | `(B,)` |
| atomic_energy | `(N,)`，ScaleShiftMACE 的该字段为 FP64 |
| contributions | 普通模型 `(B,2+K_readout)`，标定模型 `(B,2)` |
| interaction_energy | ScaleShiftMACE 的 `(B,)` 缩放交互和 |
| node_features | 最后一层 `(N,D_last*C)` |
| node_feats | `(N,sum_k D_k*C_k)` 分段拼接 |
| edge_vectors、edge_lengths | `(E,3)`、`(E,1)` |
| edge_attrs、edge_embedding | `(E,D_SH)`、`(E,K_radial)` |
| edge_cutoff | 独立包络分支的 `(E,1)` |
| forces | `(N,3)` |
| virial、stress | 应变路线 `(B,3,3)` |

各层的 node_features_sc 被产品消费并从能量流水线字典移除。固定内部键包括 atomic_energy、contributions、node_feats、head、conditions；可重映射字段由 key_mapping 传入几何、交互和导数封装。

ForceStressOutput 采用负位置梯度力、负应变导数位力及绝对体积应力，MACE 配置 allow_unused=True、stress_limit=1e10。关闭 compute_stress 时输出仅添加力，训练与求值图策略见[物理读出](../nn/physical_readout.md#strain)。

## 构造域与来源转换 {#domains}

默认交互与嵌入组合使用 O(3)。use_so3=True 在现实现中无法完成这组默认模块的构造，无宇称隐藏的偶标量计数和混合群声明分别触发构造错误。SO(3) 原语及独立自定义组合仍按各自表示契约使用。

num_interactions=1 且 use_last_readout_only=True 时，构造的 readouts 为空，能量仅含基线和可选排斥，导数封装还要求目标具有[可微能量图](../nn/physical_readout.md#strain)。多交互配置的该开关才生成指定的最后非线性读出。文档示例采用默认双交互 O(3) 路线。

原子能量表需提供实际数值，常规单头为长度 S 的数组，多头为 (H,S)。距离、类型、隐藏和产品通道须符合上述匹配，递归基的四次筛选范围见共享多体页。

MACE 转换模块提供 convert_atomic_data、model_input、reference_input、convert_weights 和 verify_conversion，独立交互及产品块可用对应模块转换。输入准备接收相同物种、heads 及条件规范。输出转换将 total_energy/atomic_energy/virial 映为 energy/node_energy/virials，node_feats 的来源布局需要从 node_feats_segments 预构造分段 TransposeIrrepsLayout。

输入准备按模型 heads 编码头名称，来源约定的未知名称选择最后一头。

权重映射核对来源路径与线性尺度、真实 U 基、输出副本和冻结状态。验证的能量、力、应力及参数导数范围按实际配置声明，完整流程见[转换与验证](../conversion/index.md)。

## MACE 的标量与高阶门组合 {#gated-block}

`GatedEquivariantBlock` 保留来源标量、门与受门控块的原始分组，输入输出均为规范扁平 `(...,D)`。合并平凡块内，门先于实际标量特征。其标量激活列表的首项作用于整个标量段，门激活列表的首项作用于全部门，并使用二阶矩缩放。来源块序由 `IrrepsOrderPlan` 保存，乘法由纯 `Gate` 执行。

标量输出宇称按每块激活声明推导。混合奇偶标量时，共享首项激活可能与部分块声明的输出宇称冲突，此类配置需要同时核对数值行为和声明的反演作用。门值仍限定为偶标量或 SO(3) 标量。

## 最小构造与数据匹配 {#example}

```python
import torch
from equitorch.nn.models.mace import MACE

model = MACE(
    r_max=4.0, num_bessel=3, num_polynomial_cutoff=6, max_ell=1,
    num_interactions=2, num_elements=2, hidden_irreps="2x0e+2x1o",
    MLP_irreps="2x0e", atomic_energies=[0., 0.], atomic_numbers=[1, 6],
    correlation=2, radial_MLP=[4], avg_num_neighbors=1.0,
)
data = {
    "pos": torch.tensor([[0., 0., 0.], [1., 0., 0.]]),
    "node_attrs": torch.eye(2), "edge_index": torch.tensor([[0, 1], [1, 0]]),
    "batch": torch.zeros(2, dtype=torch.long), "ptr": torch.tensor([0, 2]),
    "cell": torch.eye(3).unsqueeze(0), "unit_shifts": torch.zeros(2, 3),
}
result = model(data)
assert result["total_energy"].shape == (1,)
assert result["forces"].shape == (2, 3)
```

## API {#api}

::: equitorch.nn.models.mace.MACE
::: equitorch.nn.models.mace.ScaleShiftMACE
::: equitorch.nn.models.mace.LinearNodeEmbeddingBlock
::: equitorch.nn.models.mace.LinearReadoutBlock
::: equitorch.nn.models.mace.NonLinearReadoutBlock
::: equitorch.nn.models.mace.GatedEquivariantBlock
::: equitorch.nn.models.mace.AtomicEnergiesBlock
::: equitorch.nn.models.mace.RadialEmbeddingBlock
::: equitorch.nn.models.mace.RealAgnosticResidualInteractionBlock
::: equitorch.nn.models.mace.EquivariantProductBasisBlock
::: equitorch.nn.models.mace.ScaleShiftBlock
::: equitorch.nn.models.mace.AgnesiTransform
::: equitorch.nn.models.mace.SoftTransform
::: equitorch.nn.models.mace.ZBLBasis
::: equitorch.nn.contraction.mace_trainability
