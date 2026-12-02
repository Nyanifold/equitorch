# 条件主干、快照与数据集物理读出的转换

UMA的转换先确定主干的参数状态，再准备图和条件路由，最后连接所需物理读出。实时矩阵、已准备快照和专家系数具有不同的参数及导数连接，目标构造需与实际来源对象相符。各层状态可在同一ConversionSession登记，完整会话与数值观测分别记录其范围。

来源为 [FAIR-Chem UMA 源码](https://github.com/FAIR-Chem/fairchem/tree/125140562d1a4e1ec90e159729515145c7ed0871/src/fairchem/core/models/uma) 中的主干、嵌入、专家和输出头。下文从项目根目录运行，在独立Python进程中把该树的src目录放入搜索路径。eSEN的固定来源配置及模型工厂见[径向与多头模型转换](esen_models.md)。

## 先确定实际参数状态 {#state}

主干节点为 `(N,D,C)`，$D=(L+1)^2$，每阶一个SO(3)基础副本，C为偶数。局部消息为 `(E,D_M,C_{\rm local})`，$D_M=\sum_l[2\min(l,M)+1]$。源/目标的层、通道、非线性和物理配置由调用方按同一数学模型构造。

`convert_weights` 按目标实际类型转换UMA主干或独立SO3_Linear。更大的组合以 `map_backbone` 登记主干，再在外围会话连接读出。来源backend决定目标状态策略。

| 来源backend | 来源准备与目标配置 |
|---|---|
| ExecutionBackend | 使用实时矩阵，目标so2_weight_state=live，径向执行为serial或batched |
| UMASFastPytorchBackend | 来源已prepare_for_inference并持有_unified_radial_mlp，目标radial_execution=snapshot、so2_weight_state=snapshot |
| UMASFastGPUBackend | 上述快照条件，以及target.aligned_execution=triton_l2、L=M=2 |

实时参数参与其当前前向计算。snapshot消费来源保存的实际径向和SO(2)值，输入梯度沿保存矩阵继续传播，原始fc参数的连接按该分支定义。原始参数、缓存值和ready状态在转换中分别登记。各缓冲区和刷新规则见[参数化与快照](parameter_state.md#scalar-snapshot)，融合对齐的设备/精度/通道域见[执行说明](../nn/execution.md#aligned)。

普通标量矩阵使用实际 `(O,I)` 参数。频率m的副本数为L-m+1，正频复矩阵按实/虚输出块存为 `(2*mu_m*C_out,mu_m*C_in)`，会话按频率组织目标扁平权重。专家矩阵保存 `(P,O,I)`，P为专家数。其参数身份与固定状态分别随报告核对。

## 图、物理条件与离散路由 {#inputs}

`convert_atomic_data` 返回来源映射的外层浅副本，连续张量保持原引用。它把cell_offsets取负组织为unit_shifts，缺batch时生成单图归属，缺natoms或nedges时按现有节点/边归属计数。调用方提供的natoms声明完整图数，包括需要保留的空图。

| 输入或准备结果 | 形状与消费 |
|---|---|
| pos、atomic_numbers | `(N,3)`与 `(N,)`，位置及模型表域内原子序数 |
| batch、natoms、nedges | `(N,)`、`(B,)`、`(B,)`，图行域及节点/边计数 |
| edge_index、cell_offsets | `(2,E)`和 `(E,3)`，来源边及其晶格镜像系数 |
| cell、pbc | `(B,3,3)`与 `(B,3)`，晶格行向量及周期轴 |
| charge、spin | 各 `(B,)`，保留实际物理条件 |
| conditions | 按condition_specs准备的条件字典，类别行与编码表对应 |
| dataset_embedding_route | dataset_mapping声明的LabelRoute |
| graph_partition | prepare_partition=True时准备的连续节点/边行域计划 |

otf_graph=True且缺边时使用共享radius_graph构图。对照来源特定邻居上限或距离并列政策时，输入采用该来源实际边表。普通图准备、物种及条件语义见[数据](../data/index.md)与[输入字段](input_fields.md)。

`to_reference_data` 建立支持来源 `get(key,default=...)` 的映射，有边时写 `cell_offsets=-unit_shifts`。来源消息方向是规范位移的负值，两端沿各自声明的方向和表示基求值。

当来源数据集头还使用属性式字段读取时，可以用实际AtomicData.from_dict组织该映射。该来源类型要求pbc、fixed和tags等字段，并要求pos、cell和cell_offsets采用同一FP32或FP64几何dtype。后文数据集例使用这一实际输入对象。

## 实时主干到完整输入观测 {#backbone}

以下构造真实来源eSCNMDBackbone及匹配目标，在同一预计算图上转换参数并检查节点系数。原生节点使用规范实基，来源节点的坐标关系通过固定基计划连接。

```python
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path("references/fairchem/src").resolve()))
from fairchem.core.models.uma.escn_md import eSCNMDBackbone as SourceBackbone
from equitorch.nn.models.fairchem import eSCNMDBackbone
from equitorch.convert.models.fairchem import convert_atomic_data,convert_weights,verify_conversion

configuration = dict(
    max_num_elements=10,sphere_channels=4,hidden_channels=5,lmax=2,mmax=2,
    cutoff=5.,edge_channels=3,num_distance_basis=4,num_layers=1,
    use_dataset_embedding=False,otf_graph=False,ff_type="spectral",
    regress_forces=False,direct_forces=False,
)
previous_dtype = torch.get_default_dtype()
try:
    torch.set_default_dtype(torch.float64)
    source = SourceBackbone(**configuration,radius_pbc_version=1,max_neighbors=20)
    target = eSCNMDBackbone(**configuration)
    conversion = convert_weights(source,target)
    raw = dict(
        pos=torch.tensor([[.1,-.2,.3],[.8,.2,-.1],[-.3,.9,.4]]),
        atomic_numbers=torch.tensor([1,6,8]),batch=torch.zeros(3,dtype=torch.long),
        edge_index=torch.tensor([[0,1,1,2,0,2],[1,0,2,1,2,0]]),
        cell=10*torch.eye(3)[None],cell_offsets=torch.zeros(6,3),
        natoms=torch.tensor([3]),nedges=torch.tensor([6]),
        charge=torch.tensor([0.]),spin=torch.tensor([0.]),
        pbc=torch.ones(1,3,dtype=torch.bool),fixed=torch.zeros(3,dtype=torch.long),
        tags=torch.zeros(3,dtype=torch.long),
    )
    graph = convert_atomic_data(raw,5.,condition_specs=target.condition_specs)
    verification = verify_conversion(source,target,graph,conversion=conversion)
    assert conversion.complete and verification.fully_verified
finally:
    torch.set_default_dtype(previous_dtype)
```

`verify_conversion` 默认比较node_embedding，表示轴为1，输入变量为pos。它为原生输出构造FixedBasisRotation，并通过to_reference_data准备来源周期字段。报告记录前向、位置梯度/HVP及提供conversion时的来源参数梯度和混合项。

独立使用 `convert_output` 时，调用方传入与节点布局匹配的basis_change。该入口只按准确字段node_embedding处理系数，物理XYZ字段按各头定义返回。其他嵌入字段通过 `convert_dataset_output(embedding_keys=...,basis_change=...)` 指定，支持Tensor及单字段包装形式。

## 准备后的推理状态 {#prepared}

下面沿用前例的configuration与graph，将来源准备为fast PyTorch状态，再由目标快照消费实际保存的矩阵和径向参数。

```python
from fairchem.core.units.mlip_unit.api.inference import InferenceSettings

previous_dtype = torch.get_default_dtype()
try:
    torch.set_default_dtype(torch.float64)
    prepared_source = SourceBackbone(
        **configuration,execution_mode="umas_fast_pytorch",
        radius_pbc_version=1,max_neighbors=20,
    )
    prepared_source.prepare_for_inference(
        None,InferenceSettings(
            activation_checkpointing=False,merge_mole=True,
            base_precision_dtype=torch.float64,
        ),
    )
    prepared_target = eSCNMDBackbone(
        **configuration,radial_execution="snapshot",so2_weight_state="snapshot",
    )
    prepared_conversion = convert_weights(prepared_source,prepared_target)
    prepared_verification = verify_conversion(
        prepared_source,prepared_target,graph,conversion=prepared_conversion,
    )
    assert prepared_verification.fully_verified
finally:
    torch.set_default_dtype(previous_dtype)
```

独立SO(2)状态可通过本模块重导出的convert_so2_module转换。快照中的固定保存值与仍注册的原始参数分别参加状态报告。参数更新、state_dict加载和显式刷新各自按模块生命周期处理，其具体语义见[SO(2)状态转换](parameter_state.md#so2-snapshot)。

## 数据集别名、条件表和专家头 {#datasets}

主干数据集嵌入与输出头路由分别声明各自的映射。`map_dataset_embedding` 和 `convert_dataset_embedding` 保留每个来源表名的独立 `(1,C)` 参数，包括当前前向未使用的别名键坐标。标签在数据准备期通过LabelRoute解析，Alias与实际参数表的关系见[标量条件](../nn/scalar_conditions.md)。

电荷/自旋编码由 `check_charge_spin_embedding` 核对数学类型和rand条件schema，独立提交使用 `convert_charge_spin_embedding`。原始charge/spin仍由物理平衡约束消费，准备后的类别索引放在conditions。lin模式按来源FP32输入算术执行，来源与目标参数精度需匹配这一分支。

专家矩阵以不变系数组合

$$
 W_b=\sum_pa_{bp}W_p.
$$

活跃专家主干的all/notso2节点投影按来源边分段消费，精确来源转换目标声明node_partition=edges。专家数、组成池化、组成均值是否计入初始零样本、系数归一化及随机位置均按实际来源策略核对。composition_include_self对应这一均值分母中的初始零样本。分段与专家参数的共同定义见[专家模块](../nn/experts.md)。

### 把主干与数据集读出放入一个会话

`convert_dataset_head` 同时支持共享和专家包装，外围模型以 `convert_dataset_model` 登记主干与头。output_domains准确声明每个头字段属于graph的B行或node的N行。源/目标使用未合并坐标，别名编号、未活跃专家槽、前缀、归约及输出包装共同匹配。

下例沿用首例的configuration、raw及主干导入，使用来源Linear_Energy_Head建立一个专家数据集读出。SourceDatasetModel顺序调用原始主干和原始头，输入由来源AtomicData组织。原生模型复用DatasetExpertModel。

```python
from torch import nn
from fairchem.core.datasets.atomic_data import AtomicData
from fairchem.core.common.registry import registry
from fairchem.core.models.uma.escn_md import Linear_Energy_Head as SourceEnergyHead
from fairchem.core.models.uma.escn_moe import DatasetSpecificMoEWrapper
from equitorch.nn.models.fairchem import Linear_Energy_Head,DatasetExpertHead,DatasetExpertModel
from equitorch.convert.models.fairchem import convert_dataset_model,to_reference_data

class SourceDatasetModel(nn.Module):
    def __init__(self,backbone,head):
        super().__init__()
        self.backbone,self.head = backbone,head

    def forward(self,data):
        current = AtomicData.from_dict(dict(data))
        return self.head(current,self.backbone(current))

registry.register_model("eqt_documentation_linear_energy")(SourceEnergyHead)
mapping = {"mol":"mol","mol_subset":"mol","solid":"solid"}
previous_dtype = torch.get_default_dtype()
try:
    torch.set_default_dtype(torch.float64)
    source_backbone = SourceBackbone(**configuration,radius_pbc_version=1,max_neighbors=20)
    target_backbone = eSCNMDBackbone(**configuration)
    source_head = DatasetSpecificMoEWrapper(
        source_backbone,"eqt_documentation_linear_energy",wrap_property=False,
        head_kwargs={"reduce":"sum"},dataset_mapping=mapping,
    )
    target_head = DatasetExpertHead(
        Linear_Energy_Head(target_backbone),
        dataset_mapping=mapping,output_domains={"energy":"graph"},wrap_property=False,
    )
    dataset_source = SourceDatasetModel(source_backbone,source_head)
    dataset_target = DatasetExpertModel(target_backbone,target_head)
    dataset_conversion = convert_dataset_model(dataset_source,dataset_target)
    dataset_graph = convert_atomic_data(
        dict(raw,dataset=["mol"]),5.,prepare_partition=True,
        condition_specs=target_backbone.condition_specs,
    )
    dataset_verification = verify_conversion(
        dataset_source,dataset_target,dataset_graph,conversion=dataset_conversion,
        outputs={name+"_energy": () for name in mapping},
        loss_key="mol_energy",energy_is_scalar=True,
    )
    assert dataset_verification.fully_verified
finally:
    torch.set_default_dtype(previous_dtype)
```

mol与mol_subset可共享同一参数专家，输出键仍按数据集名称分别组织。共享权重包装使用DatasetSharedHead接续相同的输出域契约。完整来源状态与合并后的导出参数坐标分别由对应模型配置声明，导出规则见[专家合并](../nn/experts.md)。

## 独立物理头与梯度模型 {#physical}

`convert_energy_block` 转换实际能量头中的标量子模块，图sum/mean与完整头字段由外围声明。`convert_linear_force_head` 的target为目标SO3_Linear子层，包含linear的原生力头包装调用时传其linear成员。l=1的物理XYZ读出由该头的基声明完成。

`convert_stress_head` 登记标量网络和l2_linear，目标以固定张量重建产生 `(B,9)` 对称应力。来源头及重建的含义见[物理输出](../networks/fairchem.md)。

### 保留能量图与物理参数目标

`convert_gradient_model` 接收暴露backbone/head的来源组合和匹配FairchemGradientModel。来源head是无prefix、wrap_property=False的MLP_EFS_Head。两端各自的head和backbone共享同一regress_config对象，reduce、回归标志及实际标量层结构一致。

MLP_EFS_Head的报告能量可以按mean归约，力/应力来自其未除原子数的energy_part。来源评估态的求力调用使用能量图，随后对同一图继续求导时需要独立能量回调。下面使用原始compute_energy及相应原生函数重建这条能量图，前向物理量仍来自原始头。

参数目标投影声明的能量和力。为取得实际来源的参数导数，回调在求值期间启用物理头的training以保留导数图，并在结束后恢复。来源二阶参数观测通过已收敛有限差分，原生侧按解析AD计算。以下沿用首例的主干配置、raw及来源导入环境。

```python
from fairchem.core.models.uma.escn_md import MLP_EFS_Head as SourceEFSHead
from torch import nn
from equitorch.nn.models.fairchem import FairchemGradientModel
from equitorch.convert.models.fairchem import convert_gradient_model,to_reference_data

class SourcePhysicalModel(nn.Module):
    def __init__(self,backbone,head):
        super().__init__()
        self.backbone,self.head = backbone,head

    def forward(self,data):
        result = dict(self.head(data,self.backbone(data)))
        result["total_energy"] = result.pop("energy")
        return result

previous_dtype = torch.get_default_dtype()
try:
    torch.set_default_dtype(torch.float64)
    physical_configuration = dict(configuration,regress_forces=True,direct_forces=False)
    physical_backbone = SourceBackbone(
        **physical_configuration,radius_pbc_version=1,max_neighbors=20,
    )
    source_physical = SourcePhysicalModel(
        physical_backbone,SourceEFSHead(physical_backbone,wrap_property=False),
    )
    target_physical = FairchemGradientModel(eSCNMDBackbone(**physical_configuration))
    physical_conversion = convert_gradient_model(source_physical,target_physical)
    physical_graph = convert_atomic_data(raw,5.)
    from equitorch.convert.base.verification import (
        clone_data,parameter_gradient_check,required_output_objective,verify_pair,
    )
    from fairchem.core.models.uma.outputs import compute_energy as source_energy
    from equitorch.nn.models.fairchem.outputs import compute_energy as native_energy

    schema = {"total_energy": (), "forces": (-1,)}

    def prepare(positions,native):
        current = clone_data(physical_graph)
        current["pos"] = positions
        return current if native else to_reference_data(current)

    def energy_graph(module,positions,native):
        current = prepare(positions,native)
        embeddings = module.backbone(current)
        value = (native_energy if native else source_energy)(
            embeddings,module.head.energy_block,current["batch"],
            len(current["natoms"]),natoms=current["natoms"],reduce=module.head.reduce,
        )
        return {"total_energy":value if native else value[0]}

    def observable_objective(module,positions,native):
        previous = module.head.training
        try:
            module.head.training = True
            return required_output_objective(module(prepare(positions,native)),schema)
        finally:
            module.head.training = previous

    parameter_check = parameter_gradient_check(
        physical_conversion,source_physical,target_physical,
        variable=physical_graph["pos"],seed=819,
        reference_objective=lambda model,p: observable_objective(model,p,False),
        target_objective=lambda model,p: observable_objective(model,p,True),
        reference_second_order="finite_difference",
        reference_fd_dtype=torch.float64,parameter_hvp_projections=1,
    )
    physical_verification = verify_pair(
        source_physical,target_physical,variable=physical_graph["pos"],
        reference_call=lambda p: source_physical(prepare(p,False)),
        target_call=lambda p: target_physical(prepare(p,True)),
        reference_energy=lambda p: energy_graph(source_physical,p,False),
        target_energy=lambda p: energy_graph(target_physical,p,True),
        outputs=schema,loss_key="total_energy",energy_is_scalar=True,
        parameter_check=parameter_check,seed=819,
    )
    assert physical_verification.fully_verified
finally:
    torch.set_default_dtype(previous_dtype)
```

此例把来源头的energy字段组织为与原生模型相同的total_energy。需要比较其他数据集命名或嵌入字段时，先明确相应schema及固定基，再接入通用verify_pair。该接口的独立能量回调、参数目标及有限差分配置见[数值验证](verification.md)。

## 验证入口的选择 {#verification}

主干使用fairchem.verify_conversion的默认node_embedding观测。物理输出显式给出outputs、loss_key及energy_is_scalar，参数检查由conversion或显式parameter_check择一提供。具有独立能量图、具名嵌入适配或来源高阶差分的模型，按上述通用回调组合声明。

一个完整状态报告描述参数及固定数值覆盖，数值报告描述实际观测和导数方向。训练时的路由、随机边架、条件字段及输入精度参与两端共同求值，更多结构与行域定义可沿[UMA主干及多任务网络](../networks/fairchem.md)接续。

## API {#api}

::: equitorch.convert.models.fairchem.build_neighborlist
::: equitorch.convert.models.fairchem.convert_atomic_data
::: equitorch.convert.models.fairchem.to_reference_data
::: equitorch.convert.models.fairchem.convert_output
::: equitorch.convert.models.fairchem.convert_dataset_output
::: equitorch.convert.models.fairchem.convert_weights
::: equitorch.convert.models.fairchem.map_backbone
::: equitorch.convert.models.fairchem.verify_conversion
::: equitorch.convert.models.fairchem.map_dataset_embedding
::: equitorch.convert.models.fairchem.convert_dataset_embedding
::: equitorch.convert.models.fairchem.check_charge_spin_embedding
::: equitorch.convert.models.fairchem.convert_charge_spin_embedding
::: equitorch.convert.models.fairchem.convert_energy_block
::: equitorch.convert.models.fairchem.convert_dataset_head
::: equitorch.convert.models.fairchem.map_dataset_head
::: equitorch.convert.models.fairchem.convert_dataset_model
::: equitorch.convert.models.fairchem.convert_gradient_model
::: equitorch.convert.models.fairchem.convert_linear_force_head
::: equitorch.convert.models.fairchem.convert_stress_head
