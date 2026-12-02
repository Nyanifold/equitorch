# NequIP 与 Allegro 的完整势函数转换

完整势函数转换把物种表、周期边、表示布局和参数坐标连接到同一个能量函数，再由该能量检查位置导数。NequIP 的逐节点方向卷积与 Allegro 的边张量环境使用共同的 NequIP 图字段及物理封装，线性/张量积和标量读出则按各自实际模块结构映射。

来源入口分别为 [NequIP 模型工厂](https://github.com/mir-group/nequip/blob/0cb886607c20c22c17a4ab7703d8eba7a13b4ad2/nequip/model/nequip_models.py)、[Allegro 模型工厂](https://github.com/mir-group/allegro/blob/8bd074c87645b3f0c3c0cd45c73db3fea4eb270f/allegro/model/allegro_models.py) 及其网络组件。转换模块为 equitorch.convert.models.nequip、equitorch.convert.models.allegro，独立跨步收缩映射位于 equitorch.convert.modules.strided。

## 固定模型物种后准备图 {#input}

两套 convert_atomic_data 接收单帧或帧序列，使用显式 SpeciesTable 和 r_max 调用 atomic_graphs。输出包含 pos `(N,3)`、atom_types `(N,)`、node_attrs `(N,T)`、batch/ptr/natoms，以及 edge_index、unit_shifts 和当前几何。物种次序与参数表共同定义，准备过程中逐帧验证全局表覆盖。

build_neighborlist 使用 ASE primitive_neighbor_list，排除零平移自环，晶胞由 complete_cell 处理。周期输入提供实际 cell/pbc，返回边表 `(2,E)` 和位置 dtype/device 的整数值晶格平移 `(E,3)`。

这两个网络把 edge_index[0] 解释为接收中心、[1] 解释为发送邻居，边向量指向邻居

$$
 v_e=r_{edge[1,e]}-r_{edge[0,e]}+s_eA_{batch(edge[0,e])}.
$$

规范 unit_shifts 保存晶格坐标，edge_cell_shift 保存笛卡尔偏移。NequIP 可通过 condition_specs 同时准备图条件，规范类别写入 conditions；Allegro 的该入口生成几何和物种字段。

## 同一图连接来源与 equitorch {#schema}

model_input 建立字段子集的新字典，保留 pos、atom_types、edge_index、cell、pbc、batch、ptr、unit_shifts、edge_cell_shift。NequIP 另保留 conditions。连续张量沿原引用进入模型，几何由当前坐标重建。

reference_input 同样建立工作副本，移除已有向量/长度缓存，ptr 差分生成来源 num_atoms。带 batch 的输入提供 ptr；两者均缺省时按单图节点数处理。有 cell 时将 unit_shifts 作为来源 edge_cell_shift，来源随后自行计算晶格乘积。

NequIP 的 reference_input 按 condition_specs 将规范类别减去 offset，恢复来源同名字段。来源标签、规范类别与实际嵌入行的关系由该 schema 明确。字段的设备、计数及连续连接规则见[输入图与来源字段](input_fields.md#source-schema)。

## NequIP 的路径与生产者/消费者 {#nequip}

NequIP 的 convert_weights 按来源和目标实际 named_modules 路径规划。完整网络按 GraphModel.model → ForceStressOutput.func → 顺序能量网络连接，源/目标同名模块提供真实表示、路径、条件及残差元数据。

公共会话处理标量网络和相应数学状态。转换进一步核对 NodeTypeEmbed 的类别名、offset、表大小、宽度及编码顺序，以及 ConvNetLayer 的有效 resnet 分支。

带权 u1u 消息由 ChannelwiseTPConversionPlan 根据来源 TP 指令组织路径列和归一化比例。计划作用于径向 edge_mlp 的末层权重输出轴，同时给后继 linear_2 提供输入副本对应关系。门的输出副本排列作用于 linear_2 和自连接 sc 的输出参数坐标。

逐表示线性使用 LinearConversionPlan，自连接的标量 FCTP 使用 ScalarBilinearConversionPlan。类型能量 scale/shift 按实际乘加坐标映射，标量归一化常数、固定角向状态及参数共享由会话分类和覆盖检查连接。

$$
 \theta_{eqt}=T(\theta_{source}),\qquad
 f_{eqt}(\mathcal G;T\theta)=f_{source}(\mathcal G_{source};\theta).
$$

具体路径比例与副本列的数学定义见[线性/张量积映射](tensor_maps.md)，网络表示链见[NequIP](../networks/nequip.md)。

## Allegro 的边状态与跨步参数 {#allegro}

Allegro 的 convert_weights 读取来源实际包装层，定位其 func 能量链，目标使用 model.func。转换检查解析 pair 模块是否同时存在，公共会话核对标量网络、两体嵌入及球谐布局，再逐个 Contracter 登记显式路径映射，最后映射类型能量仿射。

check_invariant_embedding 核对实际 ProductTypeEmbedding 或 TwoBodySphericalHarmonicTensorEmbed 的不变输入宽度及扁平标量布局。张量嵌入的 SH 输出次序与标量投影列通过对应计划连接，见[球谐权重列](input_fields.md#tensor-embedding)。

ContracterConversionPlan 要求独立通道数、逐通道路径共享选项和归一化声明匹配，将来源基础块转为规范副本。instructions=None 时枚举有效路径，重复指令使用各自出现位置匹配，全部独立来源参数各有对应列。

设 π(p) 为目标规范参数第 p 列读取的来源列，f_o 是核心输出副本的独立数学路径数，则参数变换为

$$
 w_{c,p}^{eqt}=\sqrt{f_{o(p)}}\,w_{c,\pi(p)}^{source}.
$$

通道共享时去掉 c 轴，实际目标形状为 `(P,)`，其余为 `(C,P)`。重复指令保留独立参数坐标，执行时汇入对应数学路径。固定 CG 按已声明的来源/核心计划分类，数值比较检查实际模块输出。

map_contracter 将该映射登记到已有 ConversionSession；convert_contracter 为独立模块创建会话并提交。路径与张量行域见[Allegro](../networks/allegro.md#tensor-track)。

## 图输入与完整验证示例 {#example}

下例使用实际 NequIP 模型工厂和匹配的 equitorch 构建器，来源包按其公开接口初始化全局精度配置。

```python
import torch
from nequip.model import NequIPGNNModel
from nequip.utils import torch_default_dtype
from nequip.utils.global_state import set_global_state
from equitorch.data import SpeciesTable
from equitorch.nn.models.nequip import build_simple_nequip_model
from equitorch.convert.models.nequip import convert_atomic_data,convert_weights,verify_conversion

set_global_state(allow_tf32=False)
config = dict(
    num_layers=1,l_max=1,parity=False,num_features=2,type_embed_num_features=2,
    r_max=3.,type_names=["H","C"],num_bessels=3,
    radial_mlp_depth=1,radial_mlp_width=4,avg_num_neighbors=2.,
    per_type_energy_scales=1.,per_type_energy_shifts=0.,
)
with torch_default_dtype(torch.float64):
    reference = NequIPGNNModel(seed=29,model_dtype="float64",**config)
    model = build_simple_nequip_model(**config)
conversion = convert_weights(reference,model)
data = convert_atomic_data({
    "pos":torch.tensor([[.1,.2,.3],[.9,-.1,.4],[-.3,.8,-.2]],dtype=torch.float64),
    "atomic_numbers":torch.tensor([1,6,1]),
},r_max=3.,species=SpeciesTable((1,6)))
verification = verify_conversion(reference,model,data,conversion=conversion)
assert conversion.complete
assert verification.fully_verified
```

来源与目标按同一精度构造，物种和配置先确定，状态转换后才执行数值验证。独立收缩可以按同一流程求值。

```python
import torch
from e3nn import o3
from nequip.utils import torch_default_dtype
from allegro.nn._strided._contract import Contracter as SourceContracter
from equitorch.nn.models.allegro import Contracter
from equitorch.convert.modules.strided import convert_contracter
from equitorch.convert.base.verification import compare_tensor

irreps = o3.Irreps("1x0e+1x1o")
with torch_default_dtype(torch.float64):
    source = SourceContracter(irreps,irreps,irreps,mul=2)
    target = Contracter("1x0e+1x1o","1x0e+1x1o","1x0e+1x1o",mul=2)
report = convert_contracter(source,target)
x = torch.randn(4,4,2,dtype=torch.float64)
y = torch.randn(3,4,2,dtype=torch.float64)
indices = torch.tensor([0,2,1,0])
metric = compare_tensor(
    source(x.transpose(1,2),y.transpose(1,2),indices).transpose(1,2),
    target(x,y,indices),representation_axes=(-2,),atol=1e-11,rtol=1e-10,
)
assert report.complete
```

收缩例的参考特征为 `(E,C,D)`，目标为 `(E,D,C)`，边/节点两端通过同一 indices 读取。两端固定 CG 和参数均在显式 FP64 构造上下文中生成。

## 物理输出与验证目标 {#verification}

物理能量和原子能量为不变量，位置/力按极向量变换，应力和位力携带两个笛卡尔轴。位置梯度与 HVP 沿对应对偶轴比较，标量损失和参数坐标按所声明的表示及参数映射连接。张量收缩例在其 D 轴携带所声明的 O(3) 表示，C 为独立通道。

两套 convert_output 返回外层字典浅副本，能量、原子能量、力、应力和位力沿原张量引用保存。中间表示特征按实际块序、副本和 mul_ir/ir_mul 存储分别声明布局变换。

verify_conversion 默认要求 total_energy、atomic_energy、forces。每次位置探针克隆输入并清理向量/长度缓存，必需前向调用完整物理模型，输入梯度及单方向 HVP 调用 func 的纯能量链，以 sum(total_energy) 为目标。

传入 conversion 时，自动参数检查在来源参数坐标下核对能量目标的参数梯度及参数–位置混合导数。参数 HVP 数默认由该回调配置为零。需要其他标量目标或参数 Hessian 方向时，可显式传 parameter_check，与 conversion 参数二选一。额外应力/位力通过 outputs 声明其两个物理表示轴，验证范围与预算见[数值验证](verification.md)。

## API {#api}

::: equitorch.convert.models.nequip.build_neighborlist
::: equitorch.convert.models.nequip.convert_atomic_data
::: equitorch.convert.models.nequip.model_input
::: equitorch.convert.models.nequip.reference_input
::: equitorch.convert.models.nequip.convert_weights
::: equitorch.convert.models.nequip.convert_output
::: equitorch.convert.models.nequip.verify_conversion
::: equitorch.convert.models.allegro.build_neighborlist
::: equitorch.convert.models.allegro.convert_atomic_data
::: equitorch.convert.models.allegro.model_input
::: equitorch.convert.models.allegro.reference_input
::: equitorch.convert.models.allegro.check_invariant_embedding
::: equitorch.convert.models.allegro.convert_weights
::: equitorch.convert.models.allegro.convert_output
::: equitorch.convert.models.allegro.verify_conversion
::: equitorch.convert.modules.strided.ContracterConversionPlan
::: equitorch.convert.modules.strided.map_contracter
::: equitorch.convert.modules.strided.convert_contracter
