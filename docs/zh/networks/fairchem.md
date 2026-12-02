# UMA 的条件球面主干、专家路由与物理头

UMA 在全局球面系数中保存节点特征，通过边对齐的 SO(2) 卷积交换信息，图级电荷、自旋及数据集条件参与初始化与逐块更新。可选专家在权重空间按系统混合，物理读出在同一主干结果上生成能量、向量、应力和能量 Hessian。

来源为 [FAIR-Chem UMA 源码](https://github.com/FAIR-Chem/fairchem/tree/125140562d1a4e1ec90e159729515145c7ed0871/src/fairchem/core/models/uma) 中的 eSCNMDBackbone、eSCNMDMoeBackbone、nn 下的数学组件及对应输出头。共享表示、旋转、SO(2) 线性、门、网格、聚合、标量网络、专家与张量重建分别承担这些运算，equitorch.nn.models.fairchem 负责该来源的结构与数值配置。

## 图字段、条件和系数空间 {#inputs}

| 输入 | 形状与消费 |
|---|---|
| pos、atomic_numbers | `(N,3)`、`(N,)`，几何与直接原子序数查表 |
| batch、natoms | `(N,)`、`(B,)`，节点图归属及显式计数 |
| charge、spin | `(B,)`，条件嵌入与物理通道约束 |
| edge_index、unit_shifts、cell | 预构图时为 `(2,E)`、`(E,3)`、`(B,3,3)` |
| cell、pbc | 现算图时按输入周期标志使用 |
| conditions | rand_emb 类别编码时提供内部整数 charge/spin `(B,)` |
| dataset_embedding_route | 启用数据集嵌入时提供准备后的 LabelRoute |
| graph_partition | 预构图的活跃专家使用节点/边分段计划 |

全局状态为 `(N,(L+1)^2,C)`，每阶一个 SO(3) 基础副本，独立通道数 C=sphere_channels。电荷/自旋编码要求 C 为偶数，三种编码配置均受此构造条件约束。局部状态采用 m_block，频率 m 有 L-m+1 个阶副本

$$
 D=(L+1)^2,\qquad D_M=\sum_{l=0}^L[2\min(M,l)+1].
$$

key_mapping 映射主干声明的物理输入键。conditions、dataset_embedding_route、graph_partition 以及写入的 node_embedding、batch 使用固定名。主干原位更新输入字典并返回该字典，局部几何保持在内部工作对象。物种、标签和条件准备见[输入字段](../conversion/input_fields.md)与[标量条件](../nn/scalar_conditions.md#uma-dataset)。

## 周期方向、平滑边架和初始状态 {#geometry}

edge_index 的第零行为 source、第一行为 target，消息按 target 聚合。主干重新计算当前位置及晶胞对应的边几何，实际消息方向为

$$
 v_e=r_{source(e)}-r_{target(e)}-s_eA_{batch(source(e))}.
$$

otf_graph=True 使用共享 radius_graph 及输入 pbc，生成完整半径邻居集合。邻居截断策略可通过显式预构图提供。周期字段及 OCP 的 cell_offsets=-unit_shifts 关系由输入转换确定。

EdgeFrame 使用 smooth 双图册四元数及逐边随机 roll，在 train/eval 均按声明采样。旋转正向矩阵为 `(E,D_M,D)`，逆向为 `(E,D,D_M)`。inverse_rescale=False，M<L 时逆向直接保留相应列。全局规范系数与来源循环基通过声明的固定变换连接，有限网格的实际矩阵也包含这一基。

初始 l=0 系数为原子嵌入加图条件。charge/spin 使用声明的连续正弦/线性或类别编码，可选数据集向量经拼接线性和 SiLU 混合。Gaussian 距离基与两端类型嵌入形成宽度 num_distance_basis+2*edge_channels 的边标量。

EdgeDegreeEmbedding 将径向网络生成的 m=0 系数逆旋转并按接收端求和，以 rescale_factor=5 缩放后加到节点。PolynomialEnvelope 对归一化距离 r/cutoff 使用 p=5 多项式，包络吸收入逆矩阵，初始化与每层消息使用相同几何权重。几何求值域及随机架的导数约定见[边坐标架](../nn/edge_frames.md)。

## 双残差与局部非线性 {#blocks}

一个 eSCNMD_Block 先在归一化节点的零阶注入系统条件，再执行边更新和节点前馈

$$
 \begin{aligned}
 u&=x+\operatorname{Edgewise}\!\left(\operatorname{Norm}_1(x)+\operatorname{Lift}_0c\right),\\
 y&=u+\operatorname{Atomwise}\!\left(\operatorname{Norm}_2(u)\right).
 \end{aligned}
$$

Edgewise 同时读取 source/target，拼接为 2*C 通道，经正向对齐与 M 截断后进入两层 SO(2) 卷积。第一层以径向标量调制输入，再映射到 hidden_channels；第二层映射回 C。包络加权逆对齐与 ScatterSum 返回节点更新。

SO2_Convolution 在 m=0 使用带偏置线性并可输出独立额外标量，在正频率复用 SO2Linear 进行阶副本与通道混合

$$
 \begin{pmatrix}y_c^{(m)}\\y_s^{(m)}\end{pmatrix}
 =\begin{pmatrix}A_m&-B_m\\B_m&A_m\end{pmatrix}
   \begin{pmatrix}x_c^{(m)}\\x_s^{(m)}\end{pmatrix}.
$$

径向门对同一频率对共享。SO2_Linear 是分离的实权重组合，其 cos/sin 使用同一矩阵，频率间分块，局部布局由 coefficient_layout 声明。

act_type=gate 使用额外 L*hidden_channels 标量生成各阶门，act_type=s2 使用 hidden_channels 个独立零阶标量替换网格非线性的零阶。局部非线性直接消费 m_block。

ff_type=spectral 使用全局逐阶线性、标量 MLP 生成的门和第二层逐阶线性。ff_type=grid 将完整全局系数投影到球面网格，执行三层无偏置通道 MLP 与两次 SiLU，再回投影。固定来源基吸收入网格矩阵。归一化预设的 layer_norm、layer_norm_sh、rms_norm_sh 对应共享 SphericalNorm 的 degree、higher、all 统计。

## 电荷和自旋的通道总和 {#balancing}

每块之后，声明的连续 l=0 通道分别校正到图目标。电荷目标为 charge，自旋目标为 spin-1。对通道 c 的校正为

$$
 x_{ic}'=x_{ic}-\frac{\sum_{j\in b}x_{jc}-(t_b-t_0)}{n_b}.
$$

balance_channels_batched 返回嵌入 clone，选定通道逐图按同一标量修正，其余分量沿该副本传递。validate_contiguous_channels 将连续通道列表解析为半开区间，空列表对应空区间。全部残差及平衡后再应用最终球面归一化。

```python
import torch
from equitorch.convert.base.graphs import atomic_geometries
from equitorch.processing import ase_neighborlist
from equitorch.nn.models.fairchem import eSCNMDBackbone,FairchemGradientModel

graph = atomic_geometries({
    "pos":torch.tensor([[.1,.2,.3],[.9,-.1,.4],[-.3,.8,-.2]]),
    "atomic_numbers":torch.tensor([1,6,8]),
},r_max=3.,neighborlist=ase_neighborlist)
graph["charge"] = torch.tensor([0.])
graph["spin"] = torch.tensor([1.])
backbone = eSCNMDBackbone(
    max_num_elements=10,sphere_channels=2,hidden_channels=3,
    lmax=1,mmax=1,edge_channels=3,num_distance_basis=4,num_layers=1,
    use_dataset_embedding=False,ff_type="spectral",
    direct_forces=False,regress_forces=True,regress_stress=True,
)
model = FairchemGradientModel(backbone)
result = model(graph)
assert result["total_energy"].shape == (1,)
assert result["forces"].shape == (3,3)
assert result["stress"].shape == (1,9)
```

## 当前权重、径向批量与固定快照 {#execution}

radial_execution=serial 在各块内计算径向 MLP。batched 将各块当前首层矩阵合成一次 GEMM，再分别执行各自 tail，参数注册、共享与可微坐标保持其实际所有权。configure_radial_execution 在检查结构后切换这两个执行选择，batched 要求首层为普通或已合并 nn.Linear。

radial_execution=snapshot 使用构造时声明的 ScalarMLPSnapshot 持久缓冲区。来源 UnifiedRadialMLP 的十个实际缓冲区通过快照计划转换，原始径向参数仍按实际角色注册。来源已经准备好的数值状态与当前学习参数的导数范围分别记录。

so2_weight_state=live 使用当前参数；snapshot 的正频率 SO2_m_Conv_Block 读取分离梯度的非持久 cached_weights。refresh_cache 显式复制当前权重，首次即时执行可准备尚未 ready 的快照。参数更新和 ready 模块的 load_state_dict 按该快照契约使用已有缓存，compile/export 前显式准备。

这些状态由构造和准备接口选择。来源 umas_fast_pytorch 的整网转换要求 radial_execution=snapshot 与 so2_weight_state=snapshot，实际缓存值、ready 状态和原始参数分别覆盖，见[标量快照](../conversion/parameter_state.md#scalar-snapshot)及[SO(2)快照](../conversion/parameter_state.md#so2-snapshot)。

## 对齐执行与重计算 {#aligned-execution}

aligned_execution=torch 使用共享对齐原语，triton_l2 融合端点读取、旋转、L→M 及逆向 M→L。后者要求 L=M=2、每阶一个基础副本、稠密 m_block、二的幂通道数、CUDA 和匹配 FP32/FP64。内核边界按其要求组织连续存储，节点归约使用共享设施。

融合前向保留原始特征及旋转输入，普通即时一阶使用内核 VJP，需要导数图时采用当前输入的可微规则。反向、JVP、编译及空边按各自已验证执行域记录，参考 fast GPU 的转换也要求这一明确策略。

activation_checkpointing 将边初始化及消息按来源块大小组织重计算。Edgewise 捕获本次前向的专家路由和几何输入，各边块聚合后相加，checkpoint_call 负责执行及随机状态重放。更改拓扑或路由分段时准备新的离散计划。

## 逐系统专家权重和节点分段 {#experts}

eSCNMDMoeBackbone 将标量系统条件及可选组成嵌入送入路由 MLP。组成以保留原子的嵌入和除以计数，composition_include_self 决定分母是否额外计入初始零样本。组成与路由随机失活在训练中按各自位置应用，路由在随机边架采样之前求值。

专家矩阵按系统混合

$$
 W_b=\sum_{p=1}^P a_{bp}W_p.
$$

softmax 系数为 softmax+0.005，pnorm 为对 abs(logits)+2/B 做 L1 归一化。moe_type 选择 so2、so2m0、notso2 或 all，all 同时覆盖 SO(2) 卷积中的径向 MLP。layers_moe 选择块，moe_single 保留所声明的共享专家参数。

MOLE、MOLEDGL、MOLE_SO2Linear 分别将来源运行上下文连接到共享 ExpertLinear/ExpertSO2Linear。节点投影与边投影使用各自的分段域，共享系数及可共享参数。MoLE 预构图在数据准备时写 graph_partition，节点和边行均需按图连续，OTF 分支内部准备其计划，见[图分段](../data/index.md#routes-and-partitions)。

node_partition=nodes 按真实节点计数路由节点层；edges 在节点层使用来源的边前缀函数，精确来源转换要求显式声明该策略。后者具有来源批图置换缺陷，正确节点函数及来源函数的对照范围分别记录。

活跃专家使用 live 权重。all 的动态专家径向首层采用其逐系统执行，导出为普通矩阵后可选择 batched。共享参数跨 SO(2) 与标量矩阵的存储视图时保持同一个优化坐标，权重公式与导出契约见[专家模块](../nn/experts.md)。

结构工具 convert_model_to_MOLE_model 在所选块原位注册路由网络、上下文及新专家投影，按 mole_type 选择线性位置。replace_linear_with_MOLE 和 replace_so2linear_with_mole 依据输入/输出宽度与表示创建新参数，可用 cache 共享相应专家坐标。实际来源权重由转换会话填充，前向路由由专家主干管理。

## 独立物理头和导数图 {#readout}

Linear_Energy_Head 读取 l=0 并按图 sum/mean；Linear_Force_Head 通过逐阶线性和 ToEuc 读取 l=1；MLP_Stress_Head 从标量 MLP 与 l=2 线性得到迹及无迹系数，由 SymmetricTensorReadout(native,factorized) 重建 `(B,9)` 对称张量，要求相应角阶存在。

MLP_EFS_Head 始终返回 energy 和分离计算图的 embeddings，依据 GradRegressConfig 生成几何导数。图归约使用 FP64，mean 只归一化报告能量，物理导数使用未除 natoms 的 energy_part。

$$
 F=-\partial E_{part}/\partial r,\qquad
 H=-\partial F/\partial r.
$$

应力同时消费位置和晶胞梯度。设 P=∂(sum_b E_part,b)/∂r、G=∂(sum_b E_part,b)/∂A，则

$$
 \sigma_b=\frac{\operatorname{sym}\!\left(
      \sum_{i\in b}P_i\otimes r_i+A_b^{\mathsf T}G_b\right)}{|\det A_b|}.
$$

返回 energy `(B,)`、forces `(N,3)`、stress `(B,9)`，Hessian 仅接受单系统，为 `(1,3*N,3*N)`。Hessian 配置需要实际力导数分支。训练及请求 Hessian 时保留所需导数图，其他求值按实际图寿命组织。

prefix 改变物理属性外层键，embeddings 保持固定名。wrap_property=True 将各值封装为 `{property_name:tensor}`，False 返回平坦张量映射。单独调用读出头时，主干结果须已连接到位置及所需晶胞。

FairchemEnergyModel 原位组合主干、可选能量网络与直接力头。FairchemGradientModel 通过 run_physical_model 在主干之前启用几何 AD，并验证 batch_full 与 batch 的单节点域，支持外层 no_grad 的物理导数调用，返回输入浅副本及 total_energy、配置的物理量和 embeddings。主干和模型各自的 key_mapping 按对应边界配置。

## 数据集参数、输出掩码与命名 {#datasets}

DatasetSharedHead 对同一份头参数应用数据集输出掩码。DatasetExpertHead 将头内 nn.Linear 替换为共享专家投影，数据集到专家编号由 dataset_mapping 显式声明，别名可共用编号，全部注册专家槽仍属于实际参数空间。

内部物理头要求 wrap_property=False。output_domains 的键集合必须与内部输出相同，每个值为 graph 或 node，据此验证 B/N 首轴及广播标签掩码。各外层键为 dataset_name+'_'+property_name，未选行置零，外层 wrap_property 决定是否再按原物理名封装。

专家头在未合并时消费 graph_partition 的节点域，独立头可由 prepare_node_partition 准备，完整模型使用 prepare_graph_partition。共享头按自身操作读取标签及节点归属。DatasetExpertModel 在一次主干求值与物理图准备后执行声明的读出头，返回头的具名输出字典。

```python
from equitorch.nn.models.fairchem import MLP_EFS_Head,DatasetSharedHead,DatasetExpertModel

head = DatasetSharedHead(
    MLP_EFS_Head(backbone,wrap_property=False),
    dataset_names=["a","b"],
    output_domains={"energy":"graph","embeddings":"node","forces":"node","stress":"graph"},
    wrap_property=False,
)
dataset_model = DatasetExpertModel(backbone,head)
graph["dataset"] = ["a"]
outputs = dataset_model(graph)
assert outputs["a_forces"].shape == (3,3)
```

这里复用上例的主干及图，输出域包含其实际启用的应力。数据集嵌入路由与读出标签分别按各自声明准备。

## 选定系统与数据集的导出 {#merge}

merge_experts(data,system=...) 在求值模式下导出指定系统的混合矩阵，保留共享关系、精度与合并参数可训练性。ExpertMergeGuard 保存物理电荷/自旋、规范类别、数据集以及所用组成的约束，后续输入满足这些固定路由条件。pnorm 还固定原图数，include-self 组成策略检查实际计数，其余组成策略检查比例。

头的 merge_dataset(dataset=...) 固定输出命名空间，原本相同专家的另一别名仍具有独立输出名。非选定命名空间使用 NaN unavailable 标记。完整模型的 merge_experts(...,system=...,dataset=...) 共同导出主干与头，选定行的数据集须一致。

导出得到独立求值副本，参数坐标及导数按导出后的矩阵声明。来源坐标的完整参数映射与选定预测字段的数值验证分别使用各自报告。

## 转换与验证范围 {#conversion}

equitorch.convert.models.fairchem 的 convert_weights、convert_gradient_model、convert_dataset_model 在单一会话中覆盖所转换结构的参数与固定状态，转换根据实际主干、专家、输出配置和准备状态核对。convert_atomic_data 组织规范周期图、条件及可选图分区，物理能量/力/应力使用 XYZ，节点系数的来源基按声明转换。

实时与已准备主干的目标选择、实际AtomicData输入、数据集读出以及梯度物理模型的能量回调示例见[条件主干与数据集读出转换](../conversion/uma_models.md)。

有限 SiLU 网格的旋转近似、Triton 的特定布局域、来源节点边前缀缺陷及高阶 AD 有效性按实际配置记录。来源 LayerNorm 高阶缺陷影响相应 Hessian-loss 观测时，可使用保留参数连接并检查收敛的参考力有限差分。编译执行中零梯度与 None 的物化差别单独记录，BF16、通信及各高阶域分别验收。

转换方法及表示 L2、参数/混合/HVP 比较见[数值验证](../conversion/verification.md)。完整来源数学、状态提交和固定矩阵定义见[转换会话](../conversion/index.md)与[网格映射](../conversion/grid_fields.md)。

## API {#api}

::: equitorch.nn.models.fairchem.GradRegressConfig
::: equitorch.nn.models.fairchem.eSCNMDBackbone
::: equitorch.nn.models.fairchem.escn_md.validate_contiguous_channels
::: equitorch.nn.models.fairchem.escn_md.balance_channels_batched
::: equitorch.nn.models.fairchem.common.global_basis_matrix
::: equitorch.nn.models.fairchem.EdgeDegreeEmbedding
::: equitorch.nn.models.fairchem.Edgewise
::: equitorch.nn.models.fairchem.SpectralAtomwise
::: equitorch.nn.models.fairchem.GridAtomwise
::: equitorch.nn.models.fairchem.eSCNMD_Block
::: equitorch.nn.models.fairchem.SO3_Linear
::: equitorch.nn.models.fairchem.SO2_m_Conv
::: equitorch.nn.models.fairchem.SO2_m_Conv_Block
::: equitorch.nn.models.fairchem.SO2_Convolution
::: equitorch.nn.models.fairchem.SO2_Linear
::: equitorch.nn.models.fairchem.PolynomialEnvelope
::: equitorch.nn.models.fairchem.GaussianSmearing
::: equitorch.nn.models.fairchem.RadialMLP
::: equitorch.nn.models.fairchem.make_grid_activation
::: equitorch.nn.models.fairchem.layer_norm.get_normalization_layer
::: equitorch.nn.models.fairchem.EquivariantDegreeLayerScale
::: equitorch.nn.models.fairchem.eSCNMDMoeBackbone
::: equitorch.nn.models.fairchem.MOLEGlobals
::: equitorch.nn.models.fairchem.MOLE
::: equitorch.nn.models.fairchem.MOLEDGL
::: equitorch.nn.models.fairchem.MOLE_SO2Linear
::: equitorch.nn.models.fairchem.mole.MOLERouting
::: equitorch.nn.models.fairchem.mole.capture_mole_routing
::: equitorch.nn.models.fairchem.mole.mole_routing_scope
::: equitorch.nn.models.fairchem.mole.norm_str_to_fn
::: equitorch.nn.models.fairchem.mole_utils.replace_linear_with_MOLE
::: equitorch.nn.models.fairchem.mole_utils.replace_so2linear_with_mole
::: equitorch.nn.models.fairchem.mole_utils.convert_model_to_MOLE_model
::: equitorch.nn.models.fairchem.expert_merge.ExpertMergeGuard
::: equitorch.nn.models.fairchem.Linear_Energy_Head
::: equitorch.nn.models.fairchem.Linear_Force_Head
::: equitorch.nn.models.fairchem.MLP_Stress_Head
::: equitorch.nn.models.fairchem.MLP_EFS_Head
::: equitorch.nn.models.fairchem.FairchemEnergyModel
::: equitorch.nn.models.fairchem.FairchemGradientModel
::: equitorch.nn.models.fairchem.DatasetExpertHead
::: equitorch.nn.models.fairchem.DatasetSharedHead
::: equitorch.nn.models.fairchem.DatasetExpertModel
::: equitorch.nn.models.fairchem.outputs.get_l_component_range
::: equitorch.nn.models.fairchem.outputs.reduce_node_to_system
::: equitorch.nn.models.fairchem.outputs.compute_energy
::: equitorch.nn.models.fairchem.outputs.compute_energy_and_part
::: equitorch.nn.models.fairchem.outputs.compute_forces
::: equitorch.nn.models.fairchem.outputs.compute_forces_and_stress
::: equitorch.nn.models.fairchem.outputs.compute_hessian
::: equitorch.nn.models.fairchem.outputs.compute_hessian_vmap
::: equitorch.nn.models.fairchem.physical_model.run_physical_model
