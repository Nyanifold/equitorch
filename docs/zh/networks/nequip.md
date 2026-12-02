# NequIP 的图流水线与方向消息

NequIP 以原子类型标量和边球谐建立图特征，在逐层方向条件卷积后读出原子能量。共享组合分别承担字段路由、标量网络、带权 u1u 消息、非线性、类型标定和能量导数。

实现对应 [NequIP 模型工厂](https://github.com/mir-group/nequip/blob/0cb886607c20c22c17a4ab7703d8eba7a13b4ad2/nequip/model/nequip_models.py) 及 [NequIP 图网络组件](https://github.com/mir-group/nequip/tree/0cb886607c20c22c17a4ab7703d8eba7a13b4ad2/nequip/nn) 中的图模型、嵌入、交互和读出。完整构建器对应 FullNequIPGNNModel，便捷构建器对应 NequIPGNNModel，二者均为该参考包提供的模型工厂。

## 构造器与实际表示链 {#construction}

`build_simple_nequip_model` 从层数、最高阶、宇称选项和宽度生成逐层声明，再调用 `build_nequip_model`。整数 num_features 表示共享 C，每块一个基础副本。逐阶宽度列表用 C=1 及各阶实际副本数表示。

parity=True 的候选隐藏包含各阶两种宇称，False 使用自然宇称 $(-1)^l$。边球谐也采用自然宇称。首层及后续层会根据实际输入与边属性的 CG 可达性筛选隐藏标签，实际输出由每个 ConvNetLayer.irreps_out 声明。最后一层和能量读出需要匹配偶标量输入。

完整构建器接收逐层 ChanneledIrreps，可以分别声明基础 multiplicity 和独立 C，径向宽度/深度列表须与层数匹配。初始节点标量 C 为类型嵌入和附加类别嵌入的总宽度，各层输出可使用不同 C。

图字段采用规范扁平 `(N,D_base*C)`，消息内部按固定声明展开为 `(E,D_base,C)`。例如可以依次请求 `(0e+1o,C=16)`、`(2x0e+1o,C=8)` 和 `(0e,C=4)`，以实际可达输出连接下一层。

## GraphModel、过滤与模块所有权 {#graph-model}

构造结果的注册层次为 GraphModel.model → ForceStressOutput.func → SequentialGraphNetwork。后者按模块名注册 type_embed、spharm、edge_norm、bessel_encode、factor、各 `layer{i}_convnet`，例如 layer0_convnet 和能量读出模块。转换通过这些实际模块和参数元数据映射。

GraphModel 以 model_input_fields 选择输入中存在的键，建立新字典后调用内部模型，返回内部结果。白名单可为键序列或字典，字典值不参与运行校验。None 优先使用内部 model.irreps_in 的键，最终空集合回退到默认图字段集。缺失字段由消费模块处理。

默认字段集包含几何缓存以及条件和隐藏字段。过滤保留张量引用，具体张量状态和后续写入由内层模块声明。SequentialGraphNetwork 按注册次序传递工作字典，各默认图模块更新并返回该字典。

## 输入几何、类型与条件 {#inputs}

正常位置导数入口使用下列数据。

| 字段 | 形状与含义 |
|---|---|
| pos | 浮点 `(N,3)`，位置导数模式须在前向前设置 requires_grad=True |
| atom_types | N 个模型类型编号，常规 `(N,)` |
| edge_index | `(2,E)`，第零行接收中心，第一行发送邻居 |
| batch、ptr | `(N,)` 图编号与 `(B+1,)` 显式图界 |
| cell、unit_shifts | 晶胞及对应边的整数值晶格平移 |
| conditions | 可选固定外层字典，图类别按准备后的名称和 `(B,)` 编号存储 |

类型顺序由 type_names 决定，完整构建器要求名称为字母数字字符。avg_num_neighbors 需显式提供标量或完整逐类型表，配置的平均邻居数须使归一化合法。

边向量按给定索引计算

$$
 \mathbf v_e=\mathbf r_{edge[1,e]}-\mathbf r_{edge[0,e]}+\mathrm{shift}_e.
$$

消息从第 1 行发送到第 0 行，向量指向该邻居。此处源/目标语义与一般 `[source,target]` 排列须按模块约定连接，已有网络方向见[边方向](../nn/edge_frames.md)。

with_edge_vectors_ 优先读取已有向量，只在缺少向量时由位置和周期字段生成。需要长度时，只有重算向量或缺少长度才更新 `(E,1)` 长度。缓存张量的数值和图依赖由准备方维护。

`equitorch.convert.models.nequip.model_input` 从准备后的数据中移除几何缓存，位置导数封装随后基于当前几何执行。若直接传入 edge_vectors，ForceStressOutput 会选择正边梯度输出分支，具体接口见[物理读出](../nn/physical_readout.md#strain)。

## 类型、球谐与径向流水线 {#embedding}

NodeTypeEmbed 对模型类型查表，写入 node_attrs，默认同时写入 node_features。两字段初始共享嵌入张量，后续节点特征更新保留初始属性。附加图类别各有独立表，按 batch 收集并拼接，condition_specs 公开原始 min/max 对应的类别准备规则。

SphericalHarmonicEdgeAttrs 使用共享 SphericalHarmonicEmbedding，支持稀疏阶数及重复基础副本。cartesian_order=(2,0,1) 对物理 xyz 产生参考 e3nn 系数基，输出为规范 `(m,copy)`。构造期 `_output_dtype` 是固定输出策略，模块 dtype 迁移保留该选择，输入和后续算子需匹配这一策略。

EdgeLengthNormalizer 生成 `(E,1)` norm_length。全局配置为 $x=r/r_{max}$，逐类型配置则从两端类型读取截止表。已有 edge_type 按缓存规则优先消费，缺失时由共享 edge_type_pairs 验证并生成 `(2,E)` 类型对。

BesselEdgeLengthEncoding 以初始频率编号 $b_n=n$ 计算

$$
 R_n(x)=b_n\operatorname{sinc}(\pi xb_n)\,c(x),\qquad
 \operatorname{sinc}(u)=\sin(u)/u.
$$

频率可学习或作为缓冲区。cutoff 接收恢复的物理尺度输入 `x*cutoff.r_max`，写入 edge_cutoff，并乘入 edge_embedding。ApplyFactor 再将径向特征乘以固定 $2\pi/r_{max}^2$。低阶函数和原点延拓见[径向原语](../primitives/radials.md)。

## 卷积、自连接与外层残差 {#convolution}

InteractionBlock 按输入/输出 ChanneledIrreps 构造线性和消息。归一化系数 $n_z=1/\sqrt{\overline N_z}$ 在带权消息之前作用于节点

$$
 u_i=L_2\sum_{e:edge[0,e]=i}\operatorname{TP}_{u1u}
 [n_{z_{edge[1,e]}}L_1h_{edge[1,e]},Y_e;\operatorname{MLP}(R_e)]
 +\delta_{sc}\operatorname{sc}(h_i,a_i).
$$

TensorProductMessage 保留单通道球谐，径向 ScalarMLPFunction 输出真实路径与通道顺序的权重。PerIrrepsBilinear 以初始节点标量属性生成自连接。默认完整构建器在首层关闭该自连接，后续由 convnet_sc 控制。

AvgNumNeighborsNorm 使用全局或逐类型固定系数，写 feature_norm_factor。已有缓存首轴行数与当前节点数匹配时直接复用，缓存的类型与内容仍须对应当前模型和输入。

ConvNetLayer 在卷积后应用非线性，再按有效 resnet 加回原节点值

$$
 h^{next}=\mathcal A(u)+\delta_{resnet}h.
$$

resnet 只有输入与实际非线性输出表示一致时启用，完整构建器首层关闭该分支。该开关与卷积内部 sc 分别控制两个计算位置。

## 标量门与范数非线性 {#nonlinearity}

门分支先为高阶输出生成独立偶标量门，卷积输出包括标量、门和受门特征。标量与门激活按声明的奇偶性和采样二阶矩系数计算，门由共享 Gate 展开。O(3) 门为 0e，奇标量特征可以由其缩放。

norm 分支对每个副本计算

$$
 n=\sqrt{\max(\sum_mx_m^2,\epsilon^2)},\qquad
 y_m=x_m\phi(n)/n.
$$

完整层配置使用 epsilon=1e-8 和无偏置范数激活，按实际 clamp 分支计算导数。非线性的输出表示与输入门槽消费关系在构造时固定，独立输入/输出张量仍为扁平节点字段。

## 原子能量、类型标定与归约 {#readout}

ScalarMLP 对最后偶标量节点特征生成 atomic_energy `(N,1)`。AtomwiseAffine 按类型应用实际 scale 与 shift，默认使用 FP64 计算。可选 pair_potential 在该仿射之后执行，再由 AtomwiseReduce 写 total_energy `(B,1)`。

独立 AtomwiseReduce 支持 sum、mean 与 normalized_sum。批模式按 ptr 的长度保留空图，normalized_sum 使用固定 avg_num_atoms 的平方根倒数。无 batch 时按单图执行，输出首轴长度一。

ZBL 使用模型类型对应的核电荷表、屏蔽 Coulomb 标量和归一化多项式包络。每条有向边在第零端点累加半个对势，已有多个原子能量通道接收同一标量。units 支持 metal/real，距离为 Å，包络指数可为至少二的实数。AddRadialCutoffToData 对已有 edge_cutoff 直接透传，weight 方法提供同一标量公式。

## 返回字段与导数图 {#outputs}

| 字段 | 常规形状 |
|---|---|
| node_attrs | `(N,C_embed_total)` |
| node_features | 最后标量 `(N,D_last*C_last)` |
| edge_vectors、edge_lengths | `(E,3)`、`(E,1)` |
| edge_attrs、edge_embedding | `(E,D_SH)`、`(E,num_bessels)` |
| edge_cutoff、norm_length | `(E,1)` |
| feature_norm_factor | `(N,1)` |
| atomic_energy、total_energy | `(N,1)`、`(B,1)`，默认标定后为 FP64 |
| forces | 位置导数路线 `(N,3)` |
| virial、stress | virial 为 `(B,3,3)`，有 cell 时 stress 同形，无 cell 时 stress 为空张量 |

do_derivatives=False 时返回能量流水线结果。默认物理封装使用严格几何连接和对称应变，位置输入需预先启用梯度。cell 为可选输入，提供时其体积须有限且非零。有 batch 的应力与图归约路径需要 ptr，晶胞和体积规则见[物理读出](../nn/physical_readout.md)。

```python
import torch
from equitorch.nn.models.nequip import build_simple_nequip_model

model = build_simple_nequip_model(
    num_layers=2, l_max=1, parity=False, num_features=2,
    type_names=["H", "C"], type_embed_num_features=2,
    radial_mlp_width=4, num_bessels=3, r_max=4., avg_num_neighbors=1.,
)
data = {
    "pos": torch.tensor([[0., 0., 0.], [1., 0., 0.]], requires_grad=True),
    "atom_types": torch.tensor([0, 1]), "edge_index": torch.tensor([[0, 1], [1, 0]]),
    "batch": torch.zeros(2, dtype=torch.long), "ptr": torch.tensor([0, 2]),
    "cell": torch.eye(3).unsqueeze(0), "unit_shifts": torch.zeros(2, 3),
}
output = model(data)
assert output["total_energy"].shape == (1, 1)
assert output["forces"].shape == (2, 3)
```

## 来源转换与验证范围 {#conversion}

数据准备以 SpeciesTable 固定类型顺序，附加条件通过 condition_specs 编码。reference_input 由 ptr 生成参考 num_atoms，并将 unit_shifts 写入参考的晶格 edge_cell_shift。规范数据中的 edge_cell_shift 为笛卡尔偏移，同名字段的格式由各入口明确解释。

convert_weights 检查实际有效 resnet/sc、路径与输出副本、线性和径向尺度、固定常量及参数化状态。verify_conversion 的检查范围通过报告给出，参数梯度与高阶目标使用来源实际坐标。具体方法见[转换与验证](../conversion/index.md)。

外层 key_mapping 作用于该模块直接访问的键。ConvNetLayer 的子卷积映射由 convolution_kwargs 单独配置，InteractionBlock 的 avg_num_neighbors_norm 则保留其自身默认键。这些组合需要保持各层字段名相互匹配。

## API {#api}

::: equitorch.nn.models.nequip.build_nequip_model
::: equitorch.nn.models.nequip.build_simple_nequip_model
::: equitorch.nn.graph_model.GraphModel
::: equitorch.nn.graph_model.SequentialGraphNetwork
::: equitorch.nn.models.nequip.NodeTypeEmbed
::: equitorch.nn.models.nequip.EdgeLengthNormalizer
::: equitorch.nn.models.nequip.BesselEdgeLengthEncoding
::: equitorch.nn.models.nequip.SphericalHarmonicEdgeAttrs
::: equitorch.nn.models.nequip.ApplyFactor
::: equitorch.nn.models.nequip.InteractionBlock
::: equitorch.nn.models.nequip.ConvNetLayer
::: equitorch.nn.models.nequip.AvgNumNeighborsNorm
::: equitorch.nn.models.nequip.ScalarMLP
::: equitorch.nn.models.nequip.AtomwiseReduce
::: equitorch.nn.models.nequip.ZBL
::: equitorch.nn.models.nequip.AddRadialCutoffToData

::: equitorch.nn.models.nequip.embedding.with_edge_vectors_
::: equitorch.nn.models.nequip.interaction_block.tp_path_exists
