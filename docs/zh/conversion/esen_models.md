# 径向局部卷积与多头物理模型的转换

eSEN的状态转换从实际主干和输出头配置建立目标，再连接同一显式图、球面系数基和物理输出。径向基与局部卷积的独立入口可以在相同会话中复用，完整模型工厂则组织其上层的能量、直接力、梯度读出及具名多头。

本文来源为固定提交中的 [FAIR-Chem eSEN 源码](https://github.com/FAIR-Chem/fairchem/tree/977a80328f2be44649b414a9907a1d6ef2f81e95/src/fairchem/core/models/esen)。参考比较在独立Python进程中使用该树的src目录。UMA的来源也使用fairchem命名空间，各来源环境按相应目录分别加载。代码从项目根目录运行。

## 来源图与球面坐标 {#inputs}

`convert_atomic_data(source,reference=...)` 接收来源Mapping或PyG Data，返回外层浅副本。预计算图保留边行顺序，并以 `unit_shifts=-cell_offsets` 连接规范晶格系数。连续pos与cell沿原张量引用参与计算。

| 来源字段 | 形状及消费 |
|---|---|
| pos、atomic_numbers | `(N,3)`和 `(N,)`，浮点坐标及模型表域内原子序数 |
| batch、natoms | `(N,)`和 `(B,)`，图归属及显式节点计数 |
| edge_index、cell_offsets | `(2,E)`和 `(E,3)`，来源端点及同行周期镜像系数 |
| cell、nedges | `(B,3,3)`和 `(B,)`，晶胞及来源图计数 |
| atomic_numbers_full、batch_full | 来源图接口使用的元素与图归属字段，按来源节点顺序保留 |

来源启用otf_graph时，reference参数使输入准备调用其真实generate_graph，并更新edge_index、cell_offsets、atomic_numbers_full和batch_full。图计数及其他任务字段按来源输入准备，原生主干消费由此形成的显式图，邻居上限及距离并列政策由该来源构图器决定。

主干全局特征为 `(N,D,C)`，$D=(L+1)^2$，每阶一个基础副本。局部值为 `(E,D_M,C)`，$D_M=\sum_l[2\min(l,M)+1]$。来源实际消息方向为规范位移的负值，两种主干均使用 sampled_cartesian 基础架。直接力采用 detached 梯度模式，保守梯度采用 masked 梯度模式。

原生完整主干采用构造声明的全局基。令B为目标coefficient_basis，则来源系数按

$$
 x_{\rm source}=B x_{\rm native}
$$

比较，B在基础副本和通道上按声明作用。独立主干的 `convert_output` 实施这一节点系数换基。物理XYZ读出在对应头中形成，来源schema的组织另由输出入口处理。几何、全局基和导数策略见[eSEN网络](../networks/esen.md)。

## 径向频率和局部矩阵的参数坐标 {#components}

带包络Bessel基使用正距离r、物理截断r_c和当前无量纲频率参数omega

$$
 R_n(r)=f_{\rm envelope}(r)\sqrt{2/r_c^3}
        \frac{\sin(\omega_n r/r_c)}{r/r_c}.
$$

`map_bessel_basis` 核对inv_cutoff、固定幅值、p=5和频率形状，登记当前frequencies。`convert_bessel_basis` 为同一映射提供独立提交入口。下面在实际来源与原生组件之间比较前向、输入导数及来源参数导数。

```python
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path("references/fairchem1/src").resolve()))
from fairchem.core.models.esen.nn.radial import EnvelopedBesselBasis as SourceBasis
from equitorch.nn.models.esen import EnvelopedBesselBasis
from equitorch.convert.models.esen import convert_bessel_basis
from equitorch.convert.base.verification import verify_module_conversion

source_basis = SourceBasis(4,5.).double()
target_basis = EnvelopedBesselBasis(4,5.).double()
conversion = convert_bessel_basis(source_basis,target_basis)
distance = torch.tensor([.3,.8,1.2],dtype=torch.float64)
verification = verify_module_conversion(
    source_basis,target_basis,distance,conversion=conversion,
    reference_forward=lambda module,r: {"features": module(r)},
    target_forward=lambda module,r: {"features": module(r)},
    outputs={"features": ()},loss_key="features",
    energy_is_scalar=False,input_axes=(),
)
assert conversion.complete and verification.fully_verified
```

来源频率以FP32初值构造，后续dtype转换保存其实际数值。工厂对频率单独继承来源dtype和训练标志。Gaussian分支保留来源Python精度的指数系数，固定中心、角向表及网格矩阵按相应角色核对，构造舍入属于实际数值状态。

### 从频率矩阵到双残差块

`map_so2_convolution` 接收真实来源SO2_Convolution和原生ESENSO2Convolution。它核对L/M、C_in/C_out、internal_weights、额外零频宽度及径向层宽。来源mappingReduced须与声明的 `l_major→m_block` 置换及各频率副本数一致。

| 组件输入或输出 | 形状与匹配 |
|---|---|
| 局部特征 | `(E,D_M,C_in)`，来源为保留域l_major，原生为m_block，每个正频率含L-m+1个角阶副本 |
| 径向或边数输入 | `(E,I)`，外部径向模式消费其数值，来源内部权重模式也用首轴取得E |
| 卷积系数输出 | `(E,D_M,C_out)`，余弦/正弦组成完整实频率对 |
| 额外零频输出 | 按配置另返回 `(E,S)`，S为实际标量总宽度 |

零频矩阵、正频实/虚权重及径向生产者在同一会话登记。独立使用 `convert_so2_convolution` 提交完整组件状态，参数矩阵的副本/通道含义见[逐频率线性](../primitives/o2_ops.md#linear)。

独立前向以来源 `mappingReduced.to_m` 作为保留域中的置换矩阵P，其形状为 `(D_M,D_M)`。两端的局部输入与系数输出按

$$
 x_{\rm native}^{\rm local}=P x_{\rm source}^{\rm local},\qquad
 y_{\rm source}^{\rm local}=P^{\mathsf T}y_{\rm native}^{\rm local}
$$

连接，额外零频输出保持其自身槽位。来源forward的x_edge同时提供边数，内部权重模式也传入首轴为E的张量，下面使用零宽张量提供这一元数据。原生内部权重模式可省略该输入。

```python
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path("references/fairchem1/src").resolve()))
from equitorch.convert.base.verification import verify_module_conversion
from fairchem.core.models.esen.common.so3 import CoefficientMapping
from fairchem.core.models.esen.nn.so2_layers import SO2_Convolution as SourceConvolution
from equitorch.nn.models.esen import ESENSO2Convolution
from equitorch.convert.models.esen import convert_so2_convolution

mapping = CoefficientMapping(2,1).double()
source_conv = SourceConvolution(
    2,3,2,1,mapping,internal_weights=True,extra_m0_output_channels=1,
).double()
target_conv = ESENSO2Convolution(
    2,3,2,1,internal_weights=True,extra_m0_output_channels=1,
).double()
local_conversion = convert_so2_convolution(source_conv,target_conv)
permutation = mapping.to_m
local_input = torch.randn(3,7,2,dtype=torch.float64)
edge_count_input = local_input.new_empty(3,0)

def source_call(module,value):
    features,extra = module(value,edge_count_input)
    return {"features":features,"extra":extra}

def target_call(module,value):
    local = torch.einsum("ab,nbc->nac",permutation,value)
    features,extra = module(local)
    return {
        "features":torch.einsum("ba,nbc->nac",permutation,features),
        "extra":extra,
    }

local_verification = verify_module_conversion(
    source_conv,target_conv,local_input,conversion=local_conversion,
    reference_forward=source_call,target_forward=target_call,
    outputs={"features": (-2,), "extra": ()},loss_key="features",
    energy_is_scalar=False,input_axes=(-2,),
)
assert local_conversion.complete and local_verification.fully_verified
```

`map_block` 进一步连接前置归一化、两次局部卷积、门或S²激活、包络与全局前馈。局部网格和全局网格按来源integral规范转移实际矩阵，全局网格还连接目标声明的固定系数基。独立 `convert_block` 返回该块的ConversionReport，前向中的节点、边、径向和矩阵仍按两端的表示与图域契约准备。网格及随机几何细节分别见[网格映射](grid_fields.md)和[边坐标架](../nn/edge_frames.md)。

## 从实际配置构造完整目标 {#factory}

`from_reference(reference)` 返回 `(target,conversion)`。工厂读取来源主干构造字段、DeNS分支和各输出头，使用来源首参数的dtype/device构造目标，再继承每个参数的冻结标志及相关头的training状态。来源局部矩阵、径向和读出复用上述映射。

| 来源结构 | 原生构造结果 |
|---|---|
| 独立主干或DeNS主干 | ESENBackbone或ESENDeNSBackbone |
| 单一能量链，按配置可带直接力 | ESENModel或ESENDeNSModel，保留对应归约和物理模式 |
| 多能量、纯力、二阶或独立头模式 | ESENHydraModel，保留具名头及顺序 |
| 头的training与父模型不同 | 具名Hydra组合保留其独立头模式 |

已按实际配置构造目标时，`convert_weights(source,target)` 负责完整状态映射。更大的外围组合使用 `map_backbone` 或 `map_model` 登记同一会话，提交边界由外围持有。来源主干的固定Jd按数学定义单独检查，头的标量层结构、归一化、归约和DeNS拓扑也参与核对。

### 能量与直接力

以下来源Hydra具有一个mean能量头和一个直接力头。工厂把它们组织为简单物理模型，并记录来源头schema。示例同时展示原生输出如何恢复为来源的具名结构。

```python
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path("references/fairchem1/src").resolve()))
from fairchem.core.models.esen.esen import eSEN_Backbone
from fairchem.core.models.base import HydraModel
from torch_geometric.data import Data
from equitorch.convert.models.esen import (
    from_reference,convert_atomic_data,convert_output,verify_conversion,
)

previous_dtype = torch.get_default_dtype()
try:
    torch.set_default_dtype(torch.float64)
    source_model = HydraModel(
        backbone=dict(
            model="esen_backbone",max_num_elements=10,sphere_channels=3,
            hidden_channels=4,lmax=2,mmax=1,edge_channels=3,
            num_distance_basis=4,num_layers=1,grid_resolution=12,
            norm_type="rms_norm_sh",act_type="gate",mlp_type="spectral",
            use_envelope=True,regress_stress=False,otf_graph=False,
        ),
        heads={
            "e":{"module":"esen_mlp_energy_head","reduce":"mean"},
            "f":{"module":"esen_linear_force_head"},
        },
        pass_through_head_outputs=False,
    ).double()
    target_model,conversion = from_reference(source_model)
    raw = dict(
        pos=torch.tensor([[.1,.2,.3],[.8,-.1,.4],[-.2,.8,-.3]],requires_grad=True),
        atomic_numbers=torch.tensor([1,6,8]),atomic_numbers_full=torch.tensor([1,6,8]),
        batch=torch.zeros(3,dtype=torch.long),batch_full=torch.zeros(3,dtype=torch.long),
        natoms=torch.tensor([3]),nedges=torch.tensor([6]),
        edge_index=torch.tensor([[0,1,1,2,0,2],[1,0,2,1,2,0]]),
        cell=2.8*torch.eye(3)[None],
        cell_offsets=torch.tensor([[1,0,0],[-1,0,0],[0,0,0],[0,0,0],[0,0,0],[0,0,0]]),
    )
    prepared = convert_atomic_data(raw,reference=source_model)
    torch.manual_seed(172)
    native_result = target_model(prepared)
    source_schema = convert_output(native_result,target_model)
    assert set(source_schema)=={"e","f"}
    verification = verify_conversion(
        source_model,target_model,Data(**raw),conversion=conversion,
        parameter_hvp_projections=1,seed=172,
    )
    assert conversion.complete and verification.fully_verified
finally:
    torch.set_default_dtype(previous_dtype)
```

简单物理模型的原生能量键为total_energy，`convert_output` 将其组织为来源energy，并按记录的头名或展开形式返回新结果。输出schema元数据随构造的目标实例记录。

### 一个主干连接多个具名头

多个独立读出使用ESENHydraModel共享一次主干求值。下面沿用前例的输入与导入，分别保留mean和sum能量头。

```python
previous_dtype = torch.get_default_dtype()
try:
    torch.set_default_dtype(torch.float64)
    multi_source = HydraModel(
        backbone=dict(
            model="esen_backbone",max_num_elements=10,sphere_channels=3,
            hidden_channels=4,lmax=2,mmax=1,edge_channels=3,
            num_distance_basis=4,num_layers=1,grid_resolution=12,
            norm_type="rms_norm_sh",act_type="gate",mlp_type="spectral",
            use_envelope=True,regress_stress=False,otf_graph=False,
        ),
        heads={
            "mean":{"module":"esen_mlp_energy_head","reduce":"mean"},
            "sum":{"module":"esen_mlp_energy_head","reduce":"sum"},
        },
        pass_through_head_outputs=False,
    ).double()
    multi_target,multi_conversion = from_reference(multi_source)
    result = multi_target(convert_atomic_data(raw,reference=multi_source))
    assert set(result)=={"mean","sum"}
    assert convert_output(result,multi_target) is result
    multi_verification = verify_conversion(
        multi_source,multi_target,Data(**raw),conversion=multi_conversion,
        parameter_hvp_projections=1,seed=172,
    )
    assert multi_verification.fully_verified
finally:
    torch.set_default_dtype(previous_dtype)
```

此目标已输出来源schema，`convert_output` 直接返回结果对象。头名、顺序和pass_through_head_outputs共同定义外层字段结构，节点或图行域由各头的作用决定。多头的数学结构见[eSEN读出](../networks/esen.md)。

## 梯度、DeNS与二阶张量头 {#heads}

来源MLP_EFS_Head声明由能量生成力和应力。简单模型中的梯度链由相应物理封装持有，多头组合为各具名头保留独立读出。物理输出及归约按来源实际配置形成，输入位置、晶胞及应变的依赖见[物理读出](../nn/physical_readout.md)。

eSEN_DeNS_Backbone和相应头由本模块的工厂及map_model识别，噪声模式标志、力条件和干净/去噪输出沿该来源定义。SeZM的去噪组件由其描述符转换工作流组织，数学输入与物理统计见[SeZM去噪](../networks/dpa4.md#denoising)。

独立Rank2SymmetricTensorHead使用 `convert_rank2_head`，外围多头使用 `map_rank2_head`。转换匹配decompose、端点嵌入、edge-level MLP、extensive及avg_num_nodes，登记相应标量和五分量或九分量网络。

| 二阶来源分支 | 实际输出布局 |
|---|---|
| decompose=True | isotropic为 `(B,1)` 标量，anisotropic为 `(B,5)` 五分量系数，合成张量为 `(B,9)` |
| decompose=False | 保留来源 `(3*B,3)` 结构，验证时可按完整矩阵重塑 |

逐分量非线性与角向计算图由该头的实现定义。来源数值等价和旋转作用律各自按其契约检查，表示重建及此头的具体性质见[二阶输出](../networks/esen.md#rank2)。

## 选择观测并解释导数范围 {#verification}

`verify_conversion` 按独立主干、简单物理模型或具名头生成必需输出schema。节点系数经来源基适配后沿表示轴比较，能量按不变量比较，力和二阶量按相应笛卡尔轴比较。多头报告按头组织比较项，合并共同scope及未检查原因。

提供conversion时，参数检查在实际来源参数坐标上执行，parameter_hvp_projections缺省为3。示例显式选择一个参数方向。位置梯度/HVP使用声明的输出目标，来源梯度头所需的参数二阶观测由实际一阶结果的收敛有限差分形成，其余支路采用解析AD。

随机边坐标架使用共同seed，求值期间保存并恢复模块训练状态。报告描述具体前向、输入及参数范围，验证方法、协向量和误差预算见[数值验证](verification.md)。训练/推理状态、头配置和实际参数精度均按相应来源实例解释。

## API {#api}

::: equitorch.convert.models.esen.convert_rank2_head
::: equitorch.convert.models.esen.map_rank2_head
::: equitorch.convert.models.esen.map_backbone
::: equitorch.convert.models.esen.convert_weights
::: equitorch.convert.models.esen.map_model
::: equitorch.convert.models.esen.from_reference
::: equitorch.convert.models.esen.convert_atomic_data
::: equitorch.convert.models.esen.convert_output
::: equitorch.convert.models.esen.verify_conversion
::: equitorch.convert.models.esen.map_bessel_basis
::: equitorch.convert.models.esen.convert_bessel_basis
::: equitorch.convert.models.esen.map_block
::: equitorch.convert.models.esen.convert_block
::: equitorch.convert.models.esen.map_so2_convolution
::: equitorch.convert.models.esen.convert_so2_convolution
