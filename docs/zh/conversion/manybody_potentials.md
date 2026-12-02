# MACE 与 GGNN 的多体基、物种和物理输出转换

多体网络的参数同时依赖类型行、表示副本、CG 路径及对称耦合基。转换从真实来源模块读取这些坐标，将消息生产者、非线性和后继线性连接到同一个参数计划，再按各模型的几何与能量读出验证物理量。

MACE 来源为 [MACE 网络组件](https://github.com/ACEsuit/mace/tree/4d2da09413ac1407f37cdbb6b81fa28e4c15655e/mace/modules) 中的 models、blocks 及 symmetric_contraction。GGNN 来源为 [EquFlash 源码](https://github.com/SamsungDS/GGNN/tree/f57619d9f5d91bb703af573436ac71d66166d356/GGNN/model/EquFlash) 与 [EquFlashV2 源码](https://github.com/SamsungDS/GGNN/tree/f57619d9f5d91bb703af573436ac71d66166d356/GGNN/model/EquFlashV2)。入口分别为 equitorch.convert.models.mace、equitorch.convert.models.ggnn 和 equitorch.convert.models.ggnn_v2。

## MACE 的图、条件和输出头 {#mace-input}

MACE 的 convert_atomic_data 以显式 SpeciesTable 准备几何和 one-hot node_attrs，附加条件按 ConditionSpec 写入 conditions。condition_specs_from_mace 将来源 embedding_specs 的 atom/graph、continuous/categorical、宽度、offset、use_bias 和原始字段名转换为有序 schema。

heads 是模型级唯一名称序列。帧内原始 head 为字符串，缺省 Default；未知名称按来源规则选最后一头，规范 head 为整数 `(B,)`。物种和 head 顺序按来源模型声明准备。

build_neighborlist 以 FP64 几何执行 ASE 搜索，非周期方向使用实际搜索辅助晶胞，移除同节点且零平移的真实自环。输出边为 `[sender,receiver]`，连续模型位移为

$$
 v_e=r_{receiver(e)}-r_{sender(e)}+s_eA_{batch(sender(e))}.
$$

model_input 选择 pos、node_attrs、cell、pbc、batch、edge_index、unit_shifts、edge_cell_shift、head、ptr、conditions 建立新工作字典。

reference_input 将 pos 映为 positions，按当前 cell 求笛卡尔 shifts，同时传来源 unit_shifts。图数取 cell 首轴，节点计数由 batch 的 bincount 重新生成 ptr。条件类别减去 offset，图连续单标量从 `(B,1)` 恢复为 `(B,)`，连续张量保留其实际图连接。

```python
import torch
from equitorch.data import SpeciesTable
from equitorch.convert.models.mace import condition_specs_from_mace,convert_atomic_data,reference_input

specs = condition_specs_from_mace({
    "temperature":{"type":"continuous","per":"graph","emb_dim":2,"in_dim":1},
})
data = convert_atomic_data([
    {"pos":torch.tensor([[0.,0.,0.],[.8,.2,.1]]),
     "atomic_numbers":torch.tensor([1,6]),"temperature":300.,"head":"mol"},
    {"pos":torch.tensor([[0.,0.,0.]]),
     "atomic_numbers":torch.tensor([1]),"temperature":600.,"head":"unlisted"},
],r_max=2.,species=SpeciesTable((6,1)),condition_specs=specs,heads=["mol","bulk"])
source_input = reference_input(data,condition_specs=specs)
assert data["head"].tolist() == [0,1]
assert data["atom_types"].tolist() == [1,0,1]
assert source_input["temperature"].shape == (2,)
assert source_input["shifts"].shape == (2,3)
```

## MACE 交互的路径与矩阵坐标 {#mace-interaction}

convert_interaction 对接实际 RealAgnosticResidualInteractionBlock，核对平均邻居归一化，登记 linear_up、linear、skip_tp 和径向网络。ChannelwiseTPConversionPlan 定义卷积路径及输出副本，径向末层输出列吸收该计划，后继 linear 的输入副本与其对应。

逐表示矩阵使用 LinearConversionPlan，标量 FCTP 自连接使用 ScalarBilinearConversionPlan。完整 convert_weights 对接目标 force_out.func 能量链，核对 head 顺序、交互/产品数量、条件/嵌入读出拓扑和类型标定配置。

目标物理封装的 MACE 契约包含 stress_limit=1e10 和 allow_unused=True。来源实际 scale_shift 缓冲区、原子序数表、原子能量基线、径向频率/中心、距离变换与排斥状态按各自角色转移。构造与物理尺度见[MACE 网络](../networks/mace.md)。

## 对称产品的逐次数权重与真实 U 基 {#product-basis}

map_product_basis 核对 use_agnostic_product 和 use_sc，登记产品输出线性，再按每个输出表示与 degree 找到来源对称收缩参数。最高次数使用 weights_max，其余从对应 weights 段读取，由 MaceContractionConversionPlan 转为目标 contraction_weights.segments。

设来源与目标的耦合基分别为 U_s、U_t，参数变换满足相应多项式系数一致

$$
 U_t\theta_t=U_s\theta_s.
$$

实际计划按来源 U 值、次数、输入坐标、目标归一化与参数零空间组织各段，参数类型和冻结状态由会话保留。convert_product_basis 为独立产品块提交同一数学映射，详细基定义见[多体参数基](contractions.md)。

convert_joint_embedding 对接来源 GenericJointEmbedding 与 ScalarConditionEmbedding，核对有序 schema、输出宽度及实际子模块结构。来源图连续向量条件维数大于 1 的无效 singleton 路径在该检查中抛出 ConversionError。完整模型还按实际有效的 embedding readout/head 选择检查来源适用域。

## GGNN 接收已完成的来源图 {#ggnn-input}

GGNN convert_atomic_data 要求 atomic_numbers、pos、edge_index、edge_vec、batch、natoms、cell 已存在。edge_vec 包含来源后端的实际周期几何，转换建立外层浅副本，以显式 SpeciesTable 写 atom_types，并保留其他张量及图计数。

边表第零行为接收端，第一行为发送端，位移为发送减接收加该来源实际平移。完整 edge_vec 给出其明确几何含义，后端单独的 cell_offsets 按各自约定使用。

```python
import torch
from equitorch.data import SpeciesTable
from equitorch.convert.models.ggnn import convert_atomic_data

pos = torch.tensor([[.1,.2,.3],[.8,-.2,.5]],requires_grad=True)
edges = torch.tensor([[0,1],[1,0]])
prepared = dict(
    pos=pos,atomic_numbers=torch.tensor([1,6]),edge_index=edges,
    edge_vec=pos[edges[1]]-pos[edges[0]],batch=torch.zeros(2,dtype=torch.long),
    natoms=torch.tensor([2]),cell=torch.eye(3).unsqueeze(0),
)
data = convert_atomic_data(prepared,species=SpeciesTable((6,1)))
assert data["atom_types"].tolist() == [1,0]
assert data["edge_vec"] is prepared["edge_vec"]
```

species_row_order 从来源原子序数查表读取目标声明的物种行，验证元素集合一致且形成双射。该行排列用于节点 one-hot 输入线性以及原子能量 shift/scale 表。GGNN 支持显式目标类型顺序，所有图按同一表编码。

## 两套 EquFlash 结构的实际参数计划 {#ggnn-weights}

equitorch.convert.models.ggnn.convert_weights 按目标 EquFlash/EquFlashV2 的实际类型分派完整会话，ggnn_v2.convert_weights 为 V2 直接入口。V1 要求来源应力不对称化，V2 要求对称化，两者都核对来源逐图/全局归约策略。

V1 卷积根据来源执行结构读取 e3nn TP 指令或 cueq polynomial。显式 uvu 元数据分支核对通道、单副本角输入及路径双射，适用的 flashtp 来源还需实际后端可用。径向末层映射到核心路径权重，后继 self_interaction_2 的副本顺序同步登记。

map_linear 按实际来源线性指令映射矩阵及独立标量偏置，输入/输出 copy_order 由非线性或消息计划给出。门值槽在生产者参数列上对应，输出块在后继消费者参数列上对应。

V1 投影缩并将来源 weight 和 projection 通过 ProjectedContractionConversionPlan 映射，保留冗余参数坐标。V2 使用对应 SymmetricPolynomial 或 cueq polynomial 计划连接多体/双线性分支，相关数学见[对称与投影基](contractions.md)。

V2 还核对径向参数、包络、球谐归一化、交互/FFN 数量和实际架构。RMS 的 epsilon、中心化、平衡统计和仿射存在性逐项匹配，固定统计系数及逐副本仿射参数按实际分量顺序转移。SkipId 的升/降投影检查完整 m 成分和目标副本路由，实际线性 ParameterList 则按来源指令拼接后转换。

## 输出字典与两种物理读出 {#output}

| 来源输出 | MACE 连接 | GGNN 连接 |
|---|---|---|
| 图能量 | total_energy → energy，`(B,)` | energy，批模式 `(B,)` |
| 原子能量 | atomic_energy → node_energy，`(N,)` | atomic_energy，`(N,1)` |
| 力 | forces，`(N,3)` | forces，`(N,3)` |
| 应力 | stress，`(B,3,3)` | stress，行优先 `(B,9)` |
| 位力 | virial → virials，`(B,3,3)` | 按该模型输出配置 |

MACE convert_output 建立新字典并检查重命名冲突，可选 node_feats_layout 转换各隐藏段的 mul_ir/ir_mul 次序。需要比较 node_feats 时，verify_conversion 要求预先构造并移到输出设备的分段布局。GGNN convert_output 直接返回传入映射对象。

MACE 按位置/应变求导并用绝对体积计算应力。GGNN 对 edge_vec 求导，按发送减接收几何组装力，应力的边向量/梯度外积用有符号晶胞行列式归一化，V2 先取对称部分。字段、符号及图寿命见[物理读出](../nn/physical_readout.md#source-conventions)。

## 验证端点和参数目标 {#verification}

图/原子能量为不变量，位置、边位移及力为极向量，应力/位力携带两个笛卡尔轴。GGNN 的 9 分量展平轴覆盖完整笛卡尔矩阵，L2 等于该矩阵 Frobenius 范数。输入梯度/HVP 按各实际独立端点的对偶轴解释。

MACE verify_conversion 默认要求 energy、node_energy 和目标启用的全部导数，包括 stress/virials 的两个表示轴。每个位置探针清理几何缓存，通过目标注册的字段命名空间调用模型，来源按必需字段设置 compute_force/compute_stress/compute_virials。纯能量回调分别用于位置梯度与单方向 HVP。

GGNN verify_conversion 的独立变量是 edge_vec。默认要求 energy、atomic_energy 及目标启用的 forces/stress，纯能量回调按节点嵌入、边嵌入、交互及 V2 FFN、原子归约重建该能量函数。

本地 GGNN V1 来源的节点 one-hot 显式转换为 FP32，实际来源验证需匹配这一输入精度及其线性权重精度。V2 将 one-hot 转到输入线性权重的 dtype，可按来源参数配置使用 FP64。两套来源的数值对照分别记录实际有效精度。

两者传入 conversion 时，自动检查来源能量参数梯度及输入–参数混合导数，默认参数 HVP 方向数为零；自定义目标使用 parameter_check，二者互斥。详细范围和实际失败处理见[验证报告](verification.md)。

## API {#api}

::: equitorch.convert.models.mace.build_neighborlist
::: equitorch.convert.models.mace.condition_specs_from_mace
::: equitorch.convert.models.mace.convert_atomic_data
::: equitorch.convert.models.mace.model_input
::: equitorch.convert.models.mace.reference_input
::: equitorch.convert.models.mace.convert_joint_embedding
::: equitorch.convert.models.mace.map_product_basis
::: equitorch.convert.models.mace.convert_product_basis
::: equitorch.convert.models.mace.convert_interaction
::: equitorch.convert.models.mace.convert_weights
::: equitorch.convert.models.mace.convert_output
::: equitorch.convert.models.mace.verify_conversion
::: equitorch.convert.models.ggnn.convert_atomic_data
::: equitorch.convert.models.ggnn.convert_output
::: equitorch.convert.models.ggnn.species_row_order
::: equitorch.convert.models.ggnn.map_linear
::: equitorch.convert.models.ggnn.convert_weights
::: equitorch.convert.models.ggnn.verify_conversion
::: equitorch.convert.models.ggnn_v2.convert_weights
