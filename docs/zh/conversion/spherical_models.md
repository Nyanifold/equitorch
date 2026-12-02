# 球面矩阵、局部注意力与物理模型的转换

球面网络的转换需要连接三种坐标。全局特征按角动量和通道存储，局部特征按频率及来源角阶副本存储，完整物理模型还声明图方向、几何导数和输出头。转换从逐阶矩阵开始，沿局部注意力、全局前馈和物理读出逐层组织同一参数会话。

来源为 [EquiformerV2 源码](https://github.com/atomicarchitects/equiformer_v2/tree/d5ad4be729b56f74012ebb7f097f77c5b00a1004/nets/equiformer_v2) 与 [EquiformerV3 源码](https://github.com/atomicarchitects/equiformer_v3/tree/a7300c58df683dc99cb48027d5bfd4c887486c48/experimental/models/equiformer_v3)。完整模型分别为 EquiformerV2_OC20 和 EquiformerV3_OC，前者使用 [OCP BaseModel](https://github.com/FAIR-Chem/fairchem/blob/f83d150b5fcb940b814f25043fb00914945b8708/ocpmodels/models/base.py)，后者使用其来源树中的 Fairchem 图接口。代码从项目根目录运行，来源依赖和模块搜索路径按各示例设置。

## 从球面表示确定矩阵坐标 {#matrices}

设完整最高角阶为 L，保留局部频率上界为 M。全局节点为 `(N,D,C)`，每阶一个基础副本时 $D=(L+1)^2$。局部频率 m 从所有包含该频率的角阶取得副本，单分辨率时 $\mu_m=L-m+1$，多分辨率时

$$
 \mu_m=\sum_r\mathbf1_{m\le M_r}\max(L_r-m+1,0),\qquad
 D_M=\mu_0+2\sum_{m>0}\mu_m.
$$

独立通道 C 与这些角阶副本分别声明。各来源矩阵到原生参数的关系如下。

| 作用 | 来源与目标坐标 |
|---|---|
| SO(3)逐阶线性 | 来源 `(L+1,C_out,C_in)`，expand_index指定各表示分量读取的矩阵行，会话按实际角阶行排列后展平至PerIrrepLinear |
| SO(2)零频 | 实矩阵 `(mu_0*C_out+S,mu_0*C_in)`，S为额外标量输出总宽度 |
| SO(2)正频复线性 | 矩阵 `(2*mu_m*C_out,mu_m*C_in)`，沿输出轴先存实矩阵A，再存虚矩阵B |
| SO(2)正频实线性 | 矩阵 `(mu_m*C_out,mu_m*C_in)`，余弦和正弦共享同一实矩阵 |

副本与通道以 `copy*C+channel` 合成矩阵指标。正频算术为 $\widetilde y_m=(A_m+iB_m)\widetilde x_m$，零频可含偏置。一般表示线性及外部权重条件见[逐表示线性](../primitives/linears.md)，本页处理这些矩阵在实际来源组合中的状态坐标。

### 选择转换入口

`convert_equiformer_module(reference,target,generation=...,kind=...)` 为共享独立入口。generation取架构类别2或3，kind取 so3、so2、attention、ffn、transformer，单正频so2_m使用类别3。各架构的 `convert_weights` 按目标实际类型选择独立线性或完整模型，复合块分别使用 `convert_attention`、`convert_ffn`、`convert_transformer`。

调用方先构造匹配目标，转换返回 ConversionReport。报告覆盖实际来源参数和固定状态，并保存可微坐标映射。会话、标准提交及共享参数规则见[转换总览](index.md#planning)。

下面直接从来源文件加载单正频矩阵。输入 `(E,2,mu_m*C_in)` 的第二轴为余弦/正弦，输出为 `(E,2,mu_m*C_out)`。示例中的m=1、L=2，因此mu_m=2。

```python
from pathlib import Path
import importlib.util
import torch
from equitorch.nn.models.equiformer_v3 import SO2MLinear
from equitorch.convert.models.equiformer_v3 import convert_weights
from equitorch.convert.base.verification import compare_tensor
path = Path("references/equiformer_v3/experimental/models/equiformer_v3/so2_ops.py")
spec = importlib.util.spec_from_file_location("source_ev3_so2", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
source = module.SO2MLinear(1, 2, 3, 2, 2).double()
target = SO2MLinear(1, 2, 3, 2).double()
conversion = convert_weights(source, target)
x = torch.randn(4, 2, 4, dtype=torch.float64)
metric = compare_tensor(source(x), target(x), representation_axes=(-2,), atol=1e-12, rtol=1e-10)
assert conversion.complete

from equitorch.convert.base.verification import verify_module_conversion
verification = verify_module_conversion(
    source,target,x,conversion=conversion,
    reference_forward=lambda module,value: {"features": module(value)},
    target_forward=lambda module,value: {"features": module(value)},
    outputs={"features": (-2,)},loss_key="features",
    energy_is_scalar=False,input_axes=(-2,),
)
assert verification.fully_verified
```

`concat_outputs=False` 返回两个 `(E,1,mu_m*C_out)` 张量。完整SO2Linear使用 `(E,D_M,C)`，声明extra_m0时返回系数和额外标量二元组，宽度为零的额外输出仍有 `(E,0)` 形状。基础副本和表示轴共同确定输入梯度的比较方式，示例沿完整实频率对记录最大表示L2。

## 将局部坐标差异吸收入参数边界 {#coordinates}

设来源局部输入为 $x_s=T_{\rm in}x_n$，目标输出为 $y_n=T_{\rm out}y_s$。T为此处实际声明的固定副本排列与常数尺度，则相应线性坐标满足

$$
 W_n=T_{\rm out}W_sT_{\rm in},\qquad b_n=T_{\rm out}b_s.
$$

这项关系同时连接前一层生产的径向权重和后一层消费的局部值，输出行与后继输入列按同一副本含义组织。

`map_ev2_so2` 读取实际 `mappingReduced.to_m` 和 `m_size`。来源映射须完整选择声明系数，余弦与正弦的副本序成对匹配。该映射作用于零频矩阵行列、正频实/复矩阵及径向末层输出行，额外零频槽保留其位置。独立SO(2)组合支持多分辨率，完整EquiformerV2EnergyModel使用单分辨率节点链。

`map_ev3_frame_coordinates` 读取每个来源旋转对象的 `wigner_index_to_m_array` 与 `wigner_inv_rescale`。其形状分别为 `(D_M,D)` 和 `(1,D,D_M)`，逆因子须有限、非零且在同一频率对内共享。输入局部矩阵重排列，输出局部矩阵重排行并吸收来源/原生逆因子比。初始零频径向生产者及非degree参数化的径向门同步相应行序。

V3完整模型转换在外围会话中组合这些边界映射。独立局部矩阵转换按其自身输入坐标求值，调用方准备的表示矩阵仍须与该局部布局对应。矩阵生成、截断和回升的数学关系见[边坐标架](../nn/edge_frames.md)。

## 从矩阵接到注意力与前馈 {#blocks}

局部注意力的两次SO(2)映射之间包含打分、标量门或网格非线性，第二次映射之后再逆旋转、按target归约和逐阶投影。转换把径向网络、两次局部矩阵及输出投影放入同一会话，并核对额外零频槽如何被打分和门分支消费。

| 独立组合 | 原生前向的多输入匹配 |
|---|---|
| V2注意力 | x `(N,D,C_in)`、原子序数 `(N,)`、径向 `(E,I)`、边 `(2,E)`、矩阵 `(E,D_M,D)` 与 `(E,D,D_M)` |
| V3注意力 | 两端原子序数各为 `(E,)`，与径向和几何同边序，其他球面输入同上，可附包络 `(E,1)` |
| Transformer | 相应注意力输入，以及节点batch `(N,)`、显式图数和残差配置 |
| 全局FFN | `(N,D,C_in)` 到 `(N,D,C_out)`，两次逐阶矩阵之间使用所选非线性 |

V2来源的球面子模块通过SO3_Embedding持有系数，原生模块直接接收张量。V3的FFN直接消费球面张量。独立模块比较需要按来源入口组织对象，并沿相同矩阵和边行连接两个前向。

`convert_ffn` 核对有效的标量/网格分支并映射两次逐阶线性。以下例子采用门分支，来源与原生共享 `(N,4,C)` 球面布局。

```python
import torch
from references.equiformer_v3.experimental.models.equiformer_v3.transformer_block import FeedForwardNetwork as SourceFFN
from equitorch.nn.models.equiformer_v3 import FeedForwardNetwork
from equitorch.convert.models.equiformer_v3 import convert_ffn
from equitorch.convert.base.verification import verify_module_conversion

configuration = dict(
    num_in_channels=2, num_hidden_channels=3, num_out_channels=2,
    lmax=1, mmax=1, grid_resolution_list=None,
    activation="gate", use_grid_mlp=False, dropout=0.,
)
source_ffn = SourceFFN(**configuration).double()
target_ffn = FeedForwardNetwork(**configuration).double()
conversion = convert_ffn(source_ffn, target_ffn)
verification = verify_module_conversion(
    source_ffn, target_ffn, torch.randn(3,4,2,dtype=torch.float64),
    reference_forward=lambda module,x: {"features": module(x)},
    target_forward=lambda module,x: {"features": module(x)},
    outputs={"features": (-2,)}, loss_key="features", conversion=conversion,
    energy_is_scalar=False, input_axes=(-2,),
)
assert conversion.complete and verification.fully_verified
```

`convert_transformer` 在这些子块之外连接残差捷径和随机失活。概率、实际调用位置、余弦/正弦共享及标量槽由[随机组合检查](stochastic.md)定义，训练数值比较重放同一随机路径。网格固定矩阵及采样归一化复用[网格映射](grid_fields.md)。

V3的非grid sep_s2 FFN来源分支在隐藏通道大于1时存在实际reshape错误，转换按该有效域检查。两个来源SwiGLU memory激活若由非grid父级调用，也按来源实际运算拒绝。有效grid_mlp分支的memory配置由其数学激活和标量子树核对。来源配置的检查范围与数值报告分别记录。

## 图、方向及连续几何 {#geometry}

完整模型使用同一规范图。`convert_atomic_data` 先将结构帧交给共享原子图准备，再按实际OCP的FP32晶格乘法构造连续位移。

| 规范字段 | 形状与含义 |
|---|---|
| pos、atomic_numbers | `(N,3)`与 `(N,)`，全局原子序数须在模型查表域内 |
| batch、ptr | `(N,)`与 `(B+1,)`，图归属及显式图边界 |
| cell、pbc | `(B,3,3)`与 `(B,3)`，晶格行向量及周期轴 |
| edge_index、unit_shifts | `(2,E)`的[source,target]，及 `(E,3)`整数值晶格平移 |
| edge_cell_shift、edge_vectors、edge_lengths | `(E,3)`笛卡尔偏移、`(E,3)`规范位移和 `(E,1)`距离 |

规范位移为

$$
 \mathbf v_e=\mathbf r_{t(e)}-\mathbf r_{s(e)}
       +\mathbf n_e A_{b(s(e))}.
$$

位置精度可为FP64，来源定义中的晶格乘积仍按FP32求值，再转换到位置精度。位置探针每次按当前变量重新求这些连续字段。帧拼接、晶胞与周期输入规则见[输入图准备](input_fields.md#geometry)。

`to_reference_data` 构造实际来源的PyG Data。pos、atomic_numbers、batch、ptr、edge_index和cell引用规范张量，`natoms=diff(ptr)`、`cell_offsets=-unit_shifts`，neighbors按第一端点所属图计数。来源OCP图接口返回规范位移的反方向，原生来源坐标架策略在模型中处理这一方向。

V2完整来源使用random_detached。V3直接输出来源使用random_detached，梯度来源使用random_masked，并匹配 `lattice_dtype=torch.float32`。两端最高阶、保留频率、层数、平均节点数和初始degree缩放均须按实际模型构造。V2还读取来源实际固定Gaussian的宽度系数及输出数，目标可通过distance_expansion_factory声明相应径向模块。

## 完整来源模型与物理输出 {#models}

以下两个例子分别构造实际来源完整类和匹配原生模型。V2示例将 `ocpmodels.models` 的搜索路径设为来源models目录，再由常规import加载实际BaseModel、图构造器和网络。V3示例将其来源Fairchem的src目录放入模块搜索路径。每个示例适合在独立Python进程中运行。

### 能量和直接力

V2来源完整模型返回能量或能量/力元组，`run_reference_model` 将其组织为规范输出。来源Wigner分配使用Torch默认dtype，FP64比较在匹配默认精度的构造及求值上下文中执行。

```python
import importlib
from functools import partial
from pathlib import Path
import sys
import types
import torch
from equitorch.nn import GaussianSmearing
from equitorch.nn.models.equiformer_v2 import EquiformerV2EnergyModel
from equitorch.convert.models.equiformer_v2 import (
    convert_atomic_data, convert_weights, run_reference_model, verify_conversion,
)

ocp_root = Path("references/ocp").resolve()
sys.path.insert(0, str(ocp_root))
model_package = types.ModuleType("ocpmodels.models")
model_package.__path__ = [str(ocp_root / "ocpmodels/models")]
sys.modules.setdefault("ocpmodels.models", model_package)
source_module = importlib.import_module(
    "references.equiformer_v2.nets.equiformer_v2.equiformer_v2_oc20"
)
configuration = dict(
    num_layers=1, sphere_channels=3, attn_hidden_channels=4, num_heads=1,
    attn_alpha_channels=2, attn_value_channels=2, ffn_hidden_channels=4,
    max_num_elements=10, edge_channels=3, use_gate_act=True,
    alpha_drop=0., drop_path_rate=0., proj_drop=0.,
)
previous_dtype = torch.get_default_dtype()
try:
    torch.set_default_dtype(torch.float64)
    source_model = source_module.EquiformerV2_OC20(
        None,None,1,**configuration,lmax_list=[2],mmax_list=[1],
        max_radius=2.5,use_pbc=True,otf_graph=False,
    )
    native_configuration = {k:v for k,v in configuration.items() if k!="alpha_drop"}
    target_model = EquiformerV2EnergyModel(
        **native_configuration,lmax=2,mmax=1,cutoff=2.5,num_distance_basis=600,
        avg_num_nodes=source_module._AVG_NUM_NODES,
        avg_degree=source_module._AVG_DEGREE,
        s2_grid_scale=1,frame_policy="random_detached",
        distance_expansion_factory=partial(GaussianSmearing,0.,2.5,600,2.),
    )
    conversion = convert_weights(source_model,target_model)
    graph = convert_atomic_data({
        "pos":torch.tensor([[0.,0.,0.],[.8,.1,.2],[.1,.9,-.2]]),
        "atomic_numbers":torch.tensor([1,6,8]),
        "cell":4*torch.eye(3),"pbc":True,
    },2.5,torch.float64)
    verification = verify_conversion(
        source_model,target_model,graph,conversion=conversion,
        reference_forward=run_reference_model,
    )
    assert conversion.complete and verification.fully_verified
finally:
    torch.set_default_dtype(previous_dtype)
```

V2的 `convert_output(data,regress_forces=True)` 返回(total_energy,forces)，False返回能量张量，元素引用原生结果。默认验证schema要求能量和力，纯能量来源显式声明 `outputs={"total_energy": ()}`。

### 能量的位置导数

V3直接预测使用EquiformerV3EnergyModel，来源声明位置梯度预测时使用EquiformerV3GradientModel。后者由 `force_out.func` 持有能量链，转换核对导数开关、应力分支及读出配置。来源regress_stress与目标compute_stress对应，完整来源梯度配置使用 `stress_limit=None`、`allow_unused=False`。

```python
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path("references/equiformer_v3/src").resolve()))
from references.equiformer_v3.experimental.models.equiformer_v3.equiformer_v3 import EquiformerV3_OC
from equitorch.nn.models.equiformer_v3 import EquiformerV3GradientModel
from equitorch.convert.models.equiformer_v3 import (
    convert_atomic_data, convert_weights, run_reference_model,
    run_reference_energy, verify_conversion,
)

configuration = dict(
    lmax=2,mmax=1,num_channels=3,attn_hidden_channels=4,num_heads=1,
    attn_alpha_channels=2,attn_value_channels=2,ffn_hidden_channels=4,
    num_layers=1,max_num_elements=10,num_radial_basis=4,edge_channels=3,
    attn_activation="gate",ffn_activation="gate",use_grid_mlp=False,
    norm_type="sep_layer_norm",alpha_drop=0.,attn_mask_rate=0.,
    attn_weights_drop=0.,value_drop=0.,drop_path_rate=0.,proj_drop=0.,
    ffn_drop=0.,avg_num_nodes=1.,avg_degree=1.,regress_stress=False,
)
previous_dtype = torch.get_default_dtype()
try:
    torch.set_default_dtype(torch.float64)
    source_model = EquiformerV3_OC(
        **configuration,max_radius=2.5,otf_graph=False,use_pbc=True,
        direct_prediction=False,
    )
    target_model = EquiformerV3GradientModel(
        **configuration,cutoff=2.5,otf_graph=False,frame_policy="random_masked",
    )
    conversion = convert_weights(source_model,target_model)
    graph = convert_atomic_data({
        "pos":torch.tensor([[0.,0.,0.],[.8,.1,.2],[.1,.9,-.2]]),
        "atomic_numbers":torch.tensor([1,6,8]),
        "cell":4*torch.eye(3),"pbc":True,
    },2.5,torch.float64)
    verification = verify_conversion(
        source_model,target_model,graph,conversion=conversion,
        reference_forward=run_reference_model,
        reference_energy=run_reference_energy,
    )
    assert conversion.complete and verification.fully_verified
finally:
    torch.set_default_dtype(previous_dtype)
```

`run_reference_energy` 在调用期间将来源根training设为True以保留其能量导数图，结束时恢复根标志，子模块使用调用方声明的随机模式。它为位置梯度/HVP及参数目标提供实际来源能量图，物理输出的前向比较仍由run_reference_model组织。

| 输出或适配 | 形状及对象 |
|---|---|
| V3 convert_output | 返回外层浅副本，将total_energy重命名energy，其他字段与张量引用保留 |
| 直接物理头 | 能量 `(B,)`，按配置含力 `(N,3)`和展平应力 `(B,9)` |
| 梯度物理头 | 能量 `(B,)`、力 `(N,3)`，应变分支含应力和virial `(B,3,3)` |
| 来源梯度应力适配 | stress恢复两个笛卡尔轴，virial按 `-stress*abs(det(cell))` 生成 |

独立应力头使用 `convert_stress_head`。除注意力或FFN参数外，该入口还转换来源 `zero_padded_change_matrix`。cyclic系数基保存实际来源表，native系数基将相应固定换基作用于该表。其输出是 `(B,9)` 对称张量，来源构造的实际epsilon、dropout和激活值也参与核对。重建数学见[张量读出](../nn/tensor_readout.md#symmetric)。

## 解释验证报告的范围 {#verification}

完整来源的预计算图入口使用 `otf_graph=False`，并向verify_conversion显式传 `reference_forward=run_reference_model`。V3默认schema由原生直接/梯度配置推导，其他目标类型通过outputs声明。输出表示轴使力按三维向量比较，应力按完整九维或两个笛卡尔轴比较，均保存最大样本/通道表示L2。

提供conversion后，验证自动在来源参数坐标上检查梯度和输入–参数混合导数。V3若提供reference_energy，参数标量目标为 `sum(total_energy)`，其余情况投影全部声明输出。位置导数使用报告声明的能量目标，额外晶胞方向及参数HVP的范围由具体检查配置记录。详细目标、训练状态与随机数管理见[数值验证](verification.md)。

完整模型转换与上述验证覆盖各自声明的配置。更多模块组合、网格和随机行为可沿[V2网络](../networks/equiformer_v2.md)与[V3网络](../networks/equiformer_v3.md)的输入、局部作用和物理头说明构造，再接入相同会话。

## API {#api}

::: equitorch.convert.models.equiformer.angular_constant
::: equitorch.convert.models.equiformer.convert_equiformer_stress
::: equitorch.convert.models.equiformer.convert_equiformer_module
::: equitorch.convert.models.equiformer.convert_equiformer
::: equitorch.convert.models.equiformer_so2.map_ev3_frame_coordinates
::: equitorch.convert.models.equiformer_so2.map_ev2_so2
::: equitorch.convert.models.equiformer_v2.build_neighborlist
::: equitorch.convert.models.equiformer_v2.convert_atomic_data
::: equitorch.convert.models.equiformer_v2.convert_output
::: equitorch.convert.models.equiformer_v2.to_reference_data
::: equitorch.convert.models.equiformer_v2.run_reference_model
::: equitorch.convert.models.equiformer_v2.convert_weights
::: equitorch.convert.models.equiformer_v2.verify_conversion
::: equitorch.convert.models.equiformer_v2.convert_attention
::: equitorch.convert.models.equiformer_v2.convert_ffn
::: equitorch.convert.models.equiformer_v2.convert_transformer
::: equitorch.convert.models.equiformer_v3.build_neighborlist
::: equitorch.convert.models.equiformer_v3.convert_atomic_data
::: equitorch.convert.models.equiformer_v3.convert_output
::: equitorch.convert.models.equiformer_v3.to_reference_data
::: equitorch.convert.models.equiformer_v3.run_reference_model
::: equitorch.convert.models.equiformer_v3.run_reference_energy
::: equitorch.convert.models.equiformer_v3.convert_stress_head
::: equitorch.convert.models.equiformer_v3.convert_weights
::: equitorch.convert.models.equiformer_v3.verify_conversion
::: equitorch.convert.models.equiformer_v3.convert_attention
::: equitorch.convert.models.equiformer_v3.convert_ffn
::: equitorch.convert.models.equiformer_v3.convert_transformer
