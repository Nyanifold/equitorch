# 条件描述符、性质拟合与去噪模型的转换

SeZM将单域等变描述符、不变性质拟合和物理读出分为三个边界。转换先确定节点及边的行域，再连接球面参数坐标、标量条件与统计量，最后按实际模式组装保守或去噪读出。这一路径也适用于需要复用局部消息主干、另行搭建标量任务头的网络。

来源为 DeepMD-kit 的 [DescrptSeZM](https://github.com/deepmodeling/deepmd-kit/blob/dbdc9a3eaadf4f2242b5cb6fb8f64ca84ddc4f01/deepmd/pt/model/descriptor/sezm.py)、[SeZMEnergyFittingNet](https://github.com/deepmodeling/deepmd-kit/blob/dbdc9a3eaadf4f2242b5cb6fb8f64ca84ddc4f01/deepmd/pt/model/task/sezm_ener.py) 和 [SeZMModel](https://github.com/deepmodeling/deepmd-kit/blob/dbdc9a3eaadf4f2242b5cb6fb8f64ca84ddc4f01/deepmd/pt/model/model/sezm_model.py)。数学组合、隐藏表示和各初始化分支见[SeZM网络](../networks/dpa4.md)，拟合及读出分别见[标量条件](../nn/scalar_conditions.md#property)和[物理读出](../nn/physical_readout.md)。本文示例从项目根目录运行，依次复用前文对象；来源依赖须在当前uv环境中可导入，线程配置可在进程启动时显式设置：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
DP_INTRA_OP_PARALLELISM_THREADS=1 DP_INTER_OP_PARALLELISM_THREADS=1 \
uv run python your_conversion.py
```

## 先声明本地节点、镜像与散射域 {#domains}

设B为帧数，每帧有N_local个本地节点、N_all个含镜像的节点，以及N_scatter个力散射位置。描述符的消息索引始终指向本地节点，镜像坐标只决定该条边的位移。完整保守模型可以把同一消息边的几何导数散射到另一个位置域。

| 入口 | 来源输入与匹配 | 原生结果 |
|---|---|---|
| convert_inputs | extended_coord为 `(B,N,3)` 或 `(B,3*N)`；types为 `(B,N)`；edge_index为 `(2,E)`，位移/掩码逐边同行 | 单域pos `(B*N,3)`、atom_types `(B*N,)`，消息边仍为发送方/接收方 |
| convert_neighbor_inputs | nlist `(B,N_local,K)`，-1填充；extended_atype `(B,N_all)`；可选mapping `(B,N_all)` | 索引映射到本地owner，位移使用原镜像坐标 |
| convert_model_inputs | coord `(B,N_scatter,3)`，atype `(B,N_local)`；edge_index和edge_scatter_index同为 `(2,E)` | 描述符pos取每帧前N_local行；另写scatter_positions、scatter_batch和edge_scatter_index |
| convert_denoising_inputs | 扩展坐标/类型及邻居槽；可选输入力 `(B,N_local,3)` 或 `(B,3*N_local)` | 本地单域图，附force_input、noise_mask及连续条件 |

来源稀疏位移为接收方向发送方，规范位移为其负值。对edge_index中同一条消息边，

$$
 \mathbf v_e=-\mathbf r_e^{\rm source},\qquad
 \mathbf s_e=\mathbf v_e-(\mathbf x_{\rm receiver}-\mathbf x_{\rm sender}).
$$

准备函数把第二项差值写入笛卡尔edge_cell_shift，以保留周期几何。单域准备同时写batch、ptr、num_nodes和edge_mask；有电荷/自旋时写准备后的conditions，有已生成初始力种子时写node_seed_features。类型使用整个模型的表行，来源填充行ntypes仍是合法输入；不会对每帧重新编号。

邻居槽描述符删除填充、来源排除类型对和owner越界槽，并验证镜像类型与其owner相同。它保留超截断半径的合法槽，包络由描述符计算。DeNS准备另按来源计算精度、get_sel/get_rcut及排序策略筛选，删除平方距离不大于1e-10的槽，最后加入两条索引合法、mask=False的占位边。两种准备路径因此具有各自明确的选邻语义。

## 按来源执行策略构造描述符 {#descriptor}

`from_reference(source,input_mode="sparse")` 对应forward_with_edges；`input_mode="neighbors"` 对应邻居路径。sparse无边时仍经过交互，neighbors无边时跳过环境/几何初始化和交互，隐藏角阶保留初始调度。调用方需要在构造阶段选择相应策略。

设节点最终最高角阶为L_final，隐藏球面表示为每阶一个基础副本、C个独立通道，即直和 `0+1+...+L_final` 配合C。输出字典为输入的浅副本，加入不变描述符 `(B*N_local,C)` 及node_features `(B*N_local,(L_final+1)^2,1,C)`；其中1为全局单特征组轴，m轴按来源固定实基变换。邻居无边分支使用上一段声明的初始角阶。

下面直接构造真实来源。为让几何导数观测非零，示例给部分末端矩阵设置非零值；转换保留这份实际状态。来源/目标都返回同名descriptor及latent，后者的完整表示轴为-3。输入梯度使用描述符的共同固定协向量，参数目标则覆盖两个声明输出。

```python
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path("references/deepmd-kit").resolve()))
from deepmd.pt.model.descriptor.sezm import DescrptSeZM
from equitorch.convert.models.dpa4 import (
    from_reference,convert_inputs,convert_neighbor_inputs,verify_conversion,
)

def make_descriptor():
    module=DescrptSeZM(
        ntypes=2,sel=4,channels=3,lmax=2,n_blocks=1,so2_layers=1,
        ffn_neurons=4,s2_activation=[False,False],n_radial=4,
        radial_mlp=[4],use_amp=False,random_gamma=False,precision="float64",
    ).cpu().eval()
    # 使用非零末端矩阵，使示例实际观察到几何梯度。
    with torch.no_grad():
        for name,parameter in module.named_parameters():
            if any(key in name for key in (
                "so3_linear_2.weight","post_focus_mix.weight","output_proj.matrix",
            )):
                parameter.normal_(std=.08)
    return module

torch.manual_seed(172)
source_descriptor=make_descriptor()
native_descriptor,conversion=from_reference(source_descriptor)
positions=torch.tensor([[0.,.1,0.],[.7,-.2,.3],[.2,.8,-.3]],dtype=torch.float64)
types=torch.tensor([[0,1,0]])
edges=torch.tensor([[1,2,0,2,0,1],[0,0,1,1,2,2]])
mask=torch.ones(6,dtype=torch.bool)

def source_call(module,x):
    descriptor,latent=module.forward_with_edges(
        extended_coord=x[None],extended_atype=types,edge_index=edges,
        edge_vec=x[edges[0]]-x[edges[1]],edge_mask=mask,
    )
    return {"descriptor":descriptor.reshape(3,3),"latent":latent}

def native_call(module,x):
    graph=convert_inputs(
        source_descriptor,extended_coord=x[None],extended_atype=types,
        edge_index=edges,edge_vec=x[edges[0]]-x[edges[1]],edge_mask=mask,
    )
    output=module(graph)
    return {"descriptor":output["descriptor"],"latent":output["node_features"]}

descriptor_verification=verify_conversion(
    source_descriptor,native_descriptor,positions,
    reference_forward=source_call,target_forward=native_call,
    outputs={"descriptor":(),"latent":(-3,)},loss_key="descriptor",
    energy_is_scalar=False,conversion=conversion,parameter_hvp_projections=1,
)
assert conversion.complete and descriptor_verification.fully_verified

# 邻居槽路径须构造对应策略的目标，不能混用稀疏路径的空边语义。
native_neighbors,neighbor_conversion=from_reference(source_descriptor,input_mode="neighbors")
nlist=torch.tensor([[[1,2,-1],[0,2,-1],[0,1,-1]]])
neighbor_graph=convert_neighbor_inputs(
    source_descriptor,extended_coord=positions[None],extended_atype=types,nlist=nlist,
)
neighbor_output=native_neighbors(neighbor_graph)
assert neighbor_conversion.complete and neighbor_output["descriptor"].shape==(3,3)
```

邻居示例演示另一策略的准备、构造与输出形状；导数验证对应上面的稀疏来源调用。连续坐标和边位移在准备阶段保持连接，离散邻居、类型及owner不求导。初始力种子若存在，必须与D_initial、单特征组和C同时匹配。

## 将不变描述符连接到性质拟合 {#fitting}

拟合输入是描述符d、图级fparam和原子级aparam，全部为不变标量。图条件按batch广播到本地节点，原子条件逐行对应同一节点。若来源定义了均值和逆标准差，实际网络输入含

$$
 \widetilde f=(f-\mu_f)\odot s_f^{-1},\qquad
 \widetilde a=(a-\mu_a)\odot s_a^{-1}.
$$

转换保留实际注册的统计值、case条件、默认图参数和类型偏置。共享类型网络、逐类型网络、film_first_network、原子屏蔽及真空扣除按来源配置核对。case FiLM调制目标的两个对数强度独立保存，投影矩阵由来源 `(input,output)` 转为nn.Linear的 `(output,input)`；辅助列和描述符切片的匹配见[拟合组合](../nn/scalar_conditions.md#property)。

以下继续使用上例类型。来源描述符张量为 `(B,N_local,3)`，原生为 `(B*N_local,3)`；frame仍为 `(B,2)`，atomic在原生接口中展平为 `(B*N_local,1)`。参数和特征均为标量，故表示轴声明为空。

```python
from deepmd.pt.model.task.sezm_ener import SeZMEnergyFittingNet

source_fitting=SeZMEnergyFittingNet(
    ntypes=2,dim_descrpt=3,neuron=[4,4],numb_fparam=2,numb_aparam=1,
    precision="float64",
).cpu().eval()
native_fitting,fitting_conversion=from_reference(source_fitting)
frame=torch.tensor([[.2,.4]],dtype=torch.float64)
atomic=torch.tensor([[[.1],[.2],[.3]]],dtype=torch.float64)
batch=torch.zeros(3,dtype=torch.long)

def source_fitting_call(module,x):
    result=module(x[None],types,fparam=frame,aparam=atomic,return_atomic_feature=True)
    return {"energy":result["energy"].reshape(3,1),
            "hidden":result["atomic_feature"].reshape(3,-1)}

def native_fitting_call(module,x):
    energy,hidden=module(x,types.flatten(),batch,1,frame=frame,atomic=atomic.reshape(3,1))
    return {"energy":energy,"hidden":hidden}

fitting_verification=verify_conversion(
    source_fitting,native_fitting,torch.randn(3,3,dtype=torch.float64),
    reference_forward=source_fitting_call,target_forward=native_fitting_call,
    outputs={"energy":(),"hidden":()},loss_key="energy",input_axes=(),
    conversion=fitting_conversion,parameter_hvp_projections=1,
)
assert fitting_conversion.complete and fitting_verification.fully_verified
```

## 保守模型的物理输出与导数端点 {#conservative}

完整转换读取atomic_model.descriptor和fitting_net，保留存在的dens_fitting_net及当前模式。两类拟合共享type_bias；ener将来源out_bias的energy切片相加，不乘out_std。DeNS另使用type_std和force_scale。类型掩码决定实际能量贡献，解析ZBL分支由ScreenedPairEnergy承担，常量、核电荷、真实类型边界及距离下限都由转换核对。

令N_owned=B*N_local、N_force=B*N_scatter。保守模型输出的基本坐标为：

| 输出 | 形状与作用 |
|---|---|
| atomic_energy、total_energy | `(N_owned,1)`、`(B,)`，不变量 |
| atom_mask | `(N_owned,)`，有效贡献标志 |
| atomic_features、structural_features | `(N_owned,H)`、`(B,H)`，不变拟合隐藏量 |
| forces | `(N_force,3)`，物理XYZ向量 |
| atomic_virial、virial | `(N_force,3,3)`、`(B,3,3)`，按R W R^T变换 |

来源lower保守入口创建独立的边位移叶张量；原生默认derivatives=True具有相同边导数边界。指定pos为验证变量不能恢复已经切断的图。需要检查外部几何连接时，原生energy(graph)或derivatives=False保留该调用上下文，应另行声明相应来源端点。

下面验证前向能量、力和virial，输入端点选择真实可微的fparam。来源eval力图不保留供参数再次求导，因此参数目标明确取sum(total_energy)；参数梯度、混合导数和参数HVP均针对这个能量目标。fully_verified只表示全部声明范围通过。

```python
from deepmd.pt.model.model.sezm_model import SeZMModel as SourceSeZMModel
from equitorch.convert.models.dpa4 import convert_model_inputs

source_model=SourceSeZMModel(
    descriptor=make_descriptor(),fitting=source_fitting,type_map=["H","O"],
    use_compile=False,enable_tf32=False,
).cpu().eval()
native_model,model_conversion=from_reference(source_model)
model_inputs=dict(
    coord=positions[None],atype=types,edge_index=edges,
    edge_vec=positions[edges[0]]-positions[edges[1]],
    edge_scatter_index=edges,edge_mask=mask,fparam=frame,aparam=atomic,
)

def source_model_call(module,value):
    result=module.forward_lower(**dict(model_inputs,fparam=value),do_atomic_virial=True)
    return {
        "total_energy":result["energy"].reshape(-1),
        "atomic_energy":result["atom_energy"].reshape(-1,1),
        "forces":result["extended_force"].reshape(-1,3),
        "virial":result["virial"].reshape(-1,3,3),
        "atomic_virial":result["extended_virial"].reshape(-1,3,3),
    }

def native_model_call(module,value):
    result=module(convert_model_inputs(source_model,**dict(model_inputs,fparam=value)))
    return {key:result[key] for key in (
        "total_energy","atomic_energy","forces","virial","atomic_virial",
    )}

model_verification=verify_conversion(
    source_model,native_model,frame,
    reference_forward=source_model_call,target_forward=native_model_call,
    outputs={"total_energy":(),"atomic_energy":(),"forces":(-1,),
             "virial":(-2,-1),"atomic_virial":(-2,-1)},
    loss_key="total_energy",input_axes=(),conversion=model_conversion,
    reference_parameter_objective=lambda m,v:source_model_call(m,v)["total_energy"].sum(),
    target_parameter_objective=lambda m,v:native_model_call(m,v)["total_energy"].sum(),
    parameter_objective_description="sum(total_energy); source eval force graph is not retained",
    parameter_hvp_projections=1,
)
assert model_conversion.complete and model_verification.fully_verified
```

此例采用同一消息域和散射域。周期镜像情况下保留edge_index的本地行号，另以edge_scatter_index指向实际力域位置；两组索引的第e列仍描述同一条物理边。

## 去噪模式的力坐标与统计读出 {#denoising}

完整SeZM的力嵌入/矢量头与主干角基通过固定笛卡尔符号连接。设S=diag(1,-1,1)，来源lower输入和输出边界使用

$$
 f_{\rm source}=Sf_{\rm physical},\qquad
 f_{\rm physical}=Sf_{\rm source},\qquad S^2=I.
$$

`to_reference_denoising_inputs` 返回浅副本，仅反射存在的force_input。`from_reference_denoising_outputs` 仅反射dforce、dforce_norm、clean_dforce_norm、denoising_dforce_norm；其余值引用不变。两步都保留连续张量的自动微分。完整原生模型内部采用同一符号边界，输入输出直接使用物理XYZ。独立头转换默认恒等符号，遵循其自身声明的坐标。

DeNS准备可接收fparam/aparam，分别写frame_parameters与atomic_parameters；noise_mask展平为本地节点布尔标志。完整模型入口主动detach位置、边位移及其平移，仍保留force_input和连续条件的连接。来源ForceEmbedding的原位Legendre求值限制了其输入力的高阶自动微分；下面以连续图条件验证完整链。

来源模式切换会创建新头，因此切换后再次把整个来源放到CPU，再执行新的完整转换。前文保守目标仍是其构造时的独立对象。

```python
from equitorch.convert.models.dpa4 import convert_denoising_inputs
from equitorch.convert.modules.denoising import (
    to_reference_denoising_inputs,from_reference_denoising_outputs,
)

source_model.set_active_mode("dens")
source_model.cpu().eval()  # 新创建的头也放到同一设备。
native_dens,dens_conversion=from_reference(source_model)
dens_inputs=dict(
    extended_coord=positions[None],extended_atype=types,nlist=nlist,
    force_input=torch.randn(1,3,3,dtype=torch.float64),
    noise_mask=torch.tensor([[True,False,True]]),fparam=frame,aparam=atomic,
)
field_pairs=(
    ("energy","atomic_energy",False),("energy_redu","total_energy",False),
    ("dforce","forces",True),("energy_norm","normalized_total_energy",False),
    ("atom_energy_norm","normalized_atomic_energy",False),
    ("dforce_norm","normalized_forces",True),
    ("clean_dforce_norm","normalized_clean_forces",True),
    ("denoising_dforce_norm","normalized_denoising_forces",True),
)

def source_dens_call(module,value):
    args=to_reference_denoising_inputs(dict(dens_inputs,fparam=value))
    raw=args["extended_coord"]
    result=module.forward_common_lower_dens(
        raw.to(module.global_pt_float_precision),args["extended_atype"],None,
        args["nlist"],args["extended_atype"][:,:3],args["fparam"],args["aparam"],
        module.reverse_precision_dict[raw.dtype],force_input=args["force_input"],
        noise_mask=args["noise_mask"],
    )
    result=from_reference_denoising_outputs(result)
    outputs={new:result[old].reshape(-1,3 if vector else 1)
             for old,new,vector in field_pairs}
    outputs["atom_mask"]=result["mask"].reshape(-1)
    return outputs

def native_dens_call(module,value):
    result=module(convert_denoising_inputs(source_model,**dict(dens_inputs,fparam=value)))
    outputs={new:result[new].reshape(-1,3 if vector else 1)
             for _,new,vector in field_pairs}
    outputs["atom_mask"]=result["atom_mask"].reshape(-1)
    return outputs

dens_schema={new:(-1,) if vector else () for _,new,vector in field_pairs}
dens_schema["atom_mask"]=()
dens_verification=verify_conversion(
    source_model,native_dens,frame,
    reference_forward=source_dens_call,target_forward=native_dens_call,
    outputs=dens_schema,loss_key="total_energy",input_axes=(),
    conversion=dens_conversion,parameter_hvp_projections=1,
)
assert dens_conversion.complete and dens_verification.fully_verified
```

forces是物理clean分支。normalized_forces依据noise_mask选择clean或denoising归一化分支；normalized_clean_forces和normalized_denoising_forces同时保留。原子能量为 `(N_owned,1)`、图能量为 `(B,)`，矢量均为 `(N_owned,3)`，比较回调将标量显式重排到共同二维存储。DeNS与解析pair桥接同时启用的边界会抛出NotImplementedError。

这里输入端点仍是fparam，参数目标为全部声明输出的共同协向量。它与保守示例的能量专用参数目标分别记录，不能从一者推断另一者。误差按[数值验证](verification.md)使用最大样本/通道的完整表示L2。

## 在组合层使用转换设施 {#composition}

正常入口为from_reference或对已构造目标使用convert_weights。直接组合其他模型时，build_fitting、build_model、build_denoising只构造目标；对应map函数在调用方ConversionSession内登记参数、固定状态和已核对配置，由finish统一检查与加载。这样局部消息、标量拟合和物理读出可以在同一事务中复用。

球面参数从逐degree/focus线性开始，连接同频SO(2)线性和不变径向核，再进入消息注意力、前馈及交互。固定索引和逆旋转尺度读取实际来源状态；门生成器有参数，纯Gate没有。局部权重、激活、频率截断和可选投影都需要一致，合法张量形状本身不能替代这些配置条件。

自建网络可以从[任务索引](../guide.md)进入，按[局部消息组合](../nn/interactions.md)、[标量条件与拟合](../nn/scalar_conditions.md)、[物理读出](../nn/physical_readout.md)顺序选择模块。数据域先由[图准备](../data/processing.md)声明，权重坐标再由转换计划连接；网络主体无需消费来源字段或推断来源布局。

## API

::: equitorch.convert.models.dpa4.from_reference

::: equitorch.convert.models.dpa4.convert_weights

::: equitorch.convert.models.dpa4.convert_inputs

::: equitorch.convert.models.dpa4.convert_neighbor_inputs

::: equitorch.convert.models.dpa4.convert_model_inputs

::: equitorch.convert.models.dpa4.verify_conversion

::: equitorch.convert.models.dpa4.map_spherical_linear

::: equitorch.convert.models.dpa4.map_focus_gate

::: equitorch.convert.models.dpa4.map_local_linear

::: equitorch.convert.models.dpa4.map_radial_mixing

::: equitorch.convert.models.dpa4.map_edge_attention

::: equitorch.convert.models.dpa4.map_message_passing

::: equitorch.convert.models.dpa4.map_ffn

::: equitorch.convert.models.dpa4.map_interaction

::: equitorch.convert.models.dpa4_inputs.convert_denoising_inputs

::: equitorch.convert.modules.fitting.build_fitting

::: equitorch.convert.modules.fitting.map_fitting

::: equitorch.convert.models.dpa4_model.build_pair

::: equitorch.convert.models.dpa4_model.map_pair

::: equitorch.convert.models.dpa4_model.build_model

::: equitorch.convert.models.dpa4_model.map_model

::: equitorch.convert.modules.denoising.build_denoising

::: equitorch.convert.modules.denoising.map_denoising

::: equitorch.convert.modules.denoising.to_reference_denoising_inputs

::: equitorch.convert.modules.denoising.from_reference_denoising_outputs

