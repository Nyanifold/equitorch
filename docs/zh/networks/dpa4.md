# SeZM 的球面描述符、保守能量与去噪分支

SeZM 将类型和局部几何编码为球面节点状态，在边对齐的 SO(2) 消息与全局等变前馈之间交替更新，最后提取标量描述符。标量拟合、边能量导数和直接向量读出分别连接保守势与去噪任务。

实现依据 [DescrptSeZM](https://github.com/deepmodeling/deepmd-kit/blob/dbdc9a3eaadf4f2242b5cb6fb8f64ca84ddc4f01/deepmd/pt/model/descriptor/sezm.py) 1.1，以及同一仓库的 [SeZMModel](https://github.com/deepmodeling/deepmd-kit/blob/dbdc9a3eaadf4f2242b5cb6fb8f64ca84ddc4f01/deepmd/pt/model/model/sezm_model.py)、SeZMAtomicModel 和 [sezm_nn 组件](https://github.com/deepmodeling/deepmd-kit/tree/dbdc9a3eaadf4f2242b5cb6fb8f64ca84ddc4f01/deepmd/pt/model/descriptor/sezm_nn)。equitorch.nn.models.dpa4 组织完整描述符和双分支模型，线性、门、网格、归一化、消息、初始化及读出复用共享组合。

## 图域、类型和表示轴 {#inputs}

| 字段 | 形状与含义 |
|---|---|
| pos、atom_types | `(N,3)`、`(N,)`，位置及模型全局类型编号 |
| edge_index、edge_vectors | `(2,E)`、`(E,3)`，发送/接收端及接收减发送的规范位移 |
| edge_mask | `(E,)`，保留边标志 |
| batch、ptr | `(N,)`、`(B+1,)`，节点归属及显式图边界 |
| conditions | 启用电荷/自旋时，内部 charge/spin 各为整数 `(B,)` |
| node_seed_features | 可选 `(N,D_initial,1,C)`，与完整初始表示严格同形 |

类型嵌入表由模型声明，输入转换接收 0..ntypes，其中 ntypes 是可学习填充行的编号。condition_specs 将原始电荷/自旋转换为规范类别，default_condition 按已声明表提供缺省索引。

每阶一个基础副本，通道 C 独立，节点存储为 `(N,(L_node+1)^2,1,C)`。局部消息使用截断频率布局和显式[特征组轴](../irreps/layout.md#feature-groups)，局部频率 m 的阶副本数为 L_message-m+1。node_degrees 和各消息布局在构造时确定表示链，各块以相应 degree 前缀读取状态与历史。

SeZMDescriptor 返回输入浅副本，追加 descriptor `(N,C)` 和 node_features。普通交互路径的 node_features 为 `(N,D_final,1,C)`；neighbors 模式无边时跳过交互，保留初始隐藏表示，末端标量读出仍按 output.layout 截取。

## 两种显式输入路径 {#input-modes}

input_mode=sparse 对接来源 forward_with_edges，保留输入的掩码边槽。convert_inputs 接收均匀帧的 extended_coord `(B,N_b,3)` 或 `(B,3*N_b)`、extended_atype `(B,N_b)` 及展平边表，生成规范图。来源 edge_vec 指向接收端到发送端，转换取负值，edge_cell_shift 保存与位置差的笛卡尔偏移。

input_mode=neighbors 对接填充邻居表和可选 extended-to-owned 映射。convert_neighbor_inputs 移除填充、类型排除及映射超出 owned 域的边，截断外的有效槽按来源继续保留。周期镜像生成及跨进程 owner/ghost 交换由图准备负责。

两个路径分别保留各自的数值定义。sparse 即使 E=0 仍执行交互，neighbors 在 E=0 时跳过环境、几何初始化和交互。稀疏路径还应用 inner_clamp 和 source_freeze，径向值与类型项的精度转换顺序由各路径确定。

```python
import torch
from deepmd.pt.model.descriptor.sezm import DescrptSeZM
from equitorch.convert.models.dpa4 import from_reference, convert_inputs
from equitorch.convert.base.verification import compare_tensor

source = DescrptSeZM(
    ntypes=2,sel=4,channels=3,lmax=1,n_blocks=1,so2_layers=1,
    ffn_neurons=4,s2_activation=[False,False],n_radial=4,radial_mlp=[4],
    use_amp=False,random_gamma=False,precision="float64",
).cpu()
model, conversion = from_reference(source,input_mode="sparse")
pos = torch.tensor([[[0.,0.,0.],[.8,.2,.1],[-.2,.9,.3]]],dtype=torch.float64)
types = torch.tensor([[0,1,0]])
edges = torch.tensor([[1,2,0,2,0,1],[0,0,1,1,2,2]])
flat = pos.reshape(-1,3)
source_inputs = dict(
    extended_coord=pos,extended_atype=types,edge_index=edges,
    edge_vec=flat[edges[0]]-flat[edges[1]],edge_mask=torch.ones(6,dtype=torch.bool),
)
graph = convert_inputs(source,**source_inputs)
result = model(graph)
reference_descriptor, _ = source.forward_with_edges(**source_inputs)
metric = compare_tensor(
    reference_descriptor.reshape(3,3),result["descriptor"],
    representation_axes=(),atol=1e-9,rtol=1e-8,
)
assert conversion.complete
assert result["node_features"].shape == (3,4,1,3)
```

此例依赖实际 deepmd 参考包。规范图上的连续边向量保留其 AD 连接，位置变化后重新准备依赖几何的字段。

## 平滑坐标架与径向初始化 {#geometry}

描述符读取规范位移的负值。屏蔽边的方向设为 +Z，长度按稳定范数求值，稀疏路径随后可执行内侧距离限幅

$$
 \widetilde v_e=-M_ev_e+(1-M_e)\hat z,\qquad
 r_e=\sqrt{\|\widetilde v_e\|^2+\epsilon^2},\qquad
 \eta_i=\left(\sum_{e:t(e)=i}c_e^2+d_0\right)^{-1/2}.
$$

c_e 是已乘边掩码的包络，d_0=degree_floor。smooth_edge_quaternion 使用实际平滑长度，训练且 random_gamma=True 时添加局部 Z 随机转动。Wigner 输入按固定共轭和 SeZM 实基生成完整旋转矩阵，RotationBlockPlan 负责逐阶打包；额外初始阶数使用独立 extra_rotation。

径向网络产生 `(E,L_initial+1,C)` 并乘包络。端点类型嵌入之和作为同形广播项。EnvironmentSeed 用方向与标量环境的 Gram 不变量生成 FiLM scale/shift，GeometricSeed 将非标量 m=0 系数逆旋转、门控和节点归约，分别加到类型标量与高阶初始状态。

GeometricSeed 接收 `(E,(L+1)^2-1)` 非标量全局系数、`(E,L,C)` 径向门、边表及 `(N,1,1)` inverse_degree，输出 `(N,(L+1)^2,C)`，零阶精确为零。EnvironmentSeed 消费向量、径向基、包络、类型、边表及同一归一化，返回 `(N,2*C)` FiLM 特征。ChargeSpinCondition 将规范类别字典映射为 `(B,C)`，图到节点的广播由描述符执行。来源初始化的系数、固定常量与精度按构造配置及状态转换确定，类别准备见[条件编码](../nn/scalar_conditions.md)，几何输入见[坐标架](../nn/edge_frames.md)。

## 消息、前馈和深度状态 {#interactions}

### 分组、逐组计算与融合 {#message-feature-groups}

[水模型示例](https://github.com/deepmodeling/deepmd-kit/blob/dbdc9a3eaadf4f2242b5cb6fb8f64ca84ddc4f01/examples/water/dpa4/input.json#L10-L43)使用 32 个节点通道、2 个消息块，每块 3 层局部 SO(2) 线性。`n_focus=2` 声明两组，`focus_dim=0` 让每组沿用节点通道宽度 32，因此消息隐藏宽度为 64。该配置的全局系数轴有 $(L+1)^2=16$ 个位置，边对齐后只保留 $|m|\le 1$，局部系数轴有 $1+3+3+3=10$ 个位置。每个消息块依次执行以下步骤。

1. **展开。** 逐阶输入线性将 `(N,16,32)` 投影为 `(N,16,64)`。每组的 32 个通道都可读取全部输入通道。按发送端取值、旋转到边坐标架并截断后，把 64 个隐藏通道拆为两组，得到 `(E,10,2,32)`。
2. **逐组更新。** 每层局部 SO(2) 线性为两组分别存储参数。门控和启用时的归一化也在组内计算。各层的残差加法保留组轴，使每组的局部更新能沿堆栈传递。
3. **竞争与聚合。** 每条边上，两个组各用自己的不变标量打分，沿组轴做[组间 softmax](../nn/interactions.md#competition)。各组先用所得权重缩放自己的值，再逆对齐回全局系数。示例使用每组一个邻居注意力头，沿接收端入边分别聚合。启用的消息与节点网格乘积也按对应组配对。
4. **融合。** 将聚合后 `(N,16,2,32)` 的最后两轴合并为 64 个通道，逐阶输出线性读取两组的值，投影回 32 个通道。交互块插入长度为 1 的组轴，得到可加回节点状态的 `(N,16,1,32)` 消息增量。下一个消息块以单组节点状态为输入，再生成自己的两组。

这个配置在组轴保留期间有一处组间**权重依赖**，即组间 softmax。它令第一个组的分数进入第二个组的归一化分母。末端则有一处**特征融合**，即输出线性同时消费两组的值。这个融合可以理解为分别投影每组的节点消息，再把投影结果相加。径向核可以读取共同的径向条件，作用在消息值上时仍按值通道独立计算。

可选的 `atten_f_mix=True` 会在边注意力内部提前混合组通道。可选的 `so2_attn_res` 会读取所有组的标量，为各组计算一套共同的历史权重。两种选项的作用位置见[局部消息堆栈](../nn/interactions.md#message)。

### 与全局前馈和历史状态连接 {#message-history}

节点角阶高于消息角阶时，交互组合在高阶部分补零，再连接全局前馈。

SphericalInteraction 连接消息与全局 EquivariantFeedForward，组织 pre/post RMS、残差和 LayerScale。单元尺度为 `(F,C_focus)`，全局前馈尺度为 `(C,)`，各自的参数、冻结状态和操作位置独立。

history=None 使用普通残差链；unit 收集各消息与 FFN 单元状态，block 收集块 summary。final_depth 使用同一末端表示的历史前缀，以不变零阶键和固定/输入相关查询加权。末端描述符为

$$
 d_i=\left[x_i+\operatorname{OutputFFN}(x_i)\right]_{l=0,F=0}.
$$

全局 FFN、注意力和残差的多输入匹配见[交互组合](../nn/interactions.md)。S²/SO(3) 网格选择使用[网格网络](../primitives/grid.md)，有限采样的对称性范围由所用求积和非线性声明。

## 标量拟合与能量统计 {#energy}

SeZMModel 注册 sparse 描述符、标量 fitting、类型偏置、原子掩码及可选解析对势。fitting 读取 descriptor、types、batch、显式图数及可选 frame_parameters `(B,K_f)`、atomic_parameters `(N,K_a)`。

共享/逐类型网络和 case-FiLM 由实际 fitting 配置确定。输入辅助量使用各自的 avg/inv_std，case-FiLM 调制描述符列。该来源 case-FiLM 路径全局消费 network 0，已注册的其他网络仍按真实参数所有权保留，具体路由见[性质拟合](../nn/scalar_conditions.md#property)。

能量分支的统计与归约为

$$
 e_i=M_i\,[f(d_i,Z_i,c)+b_{Z_i}]+e_i^{pair},\qquad
 E_b=\sum_{i:batch(i)=b}e_i.
$$

ener 使用 out_bias。原子掩码先乘学习贡献，解析 pair 能量随后添加。输出包括 atomic_energy `(N,1)`、total_energy `(B,)`、atom_mask `(N,)`、atomic_features `(N,H)` 和按掩码归约的 structural_features `(B,H)`，以及描述符与隐藏状态。

## 保守力与周期输出节点 {#derivatives}

forward(derivatives=True) 把 edge_vectors 转为独立可微叶张量，在启用梯度的环境中求能量与边梯度。消息 edge_index 索引 owned 节点，edge_scatter_index、scatter_batch 可另指向含周期镜像的 N_scatter 个力输出槽。

$$
 g_e=\partial E/\partial v_e,\qquad
 F_i=\sum_{e:s(e)=i}g_e-\sum_{e:t(e)=i}g_e,\qquad
 \mathcal V=-\sum_e g_e\otimes v_e.
$$

输出 forces `(N_scatter,3)`、atomic_virial `(N_scatter,3,3)` 与 virial `(B,3,3)`。每边位力在两端各分配一半，coordinate_correction 可增加 F_i 与修正坐标的外积。力分量位于矩阵首轴，位力及其图归约按[保守边读出](../nn/physical_readout.md#conservative-edges)解释。

energy(graph) 直接返回保留输入边连接的纯能量结果，调用方可用由位置构造的可微 edge_vectors 求坐标导数。普通 derivatives=True 前向的能量连接到其内部边叶张量。derivatives=False 求能量并保留传入几何连接。

保守结果的原子能量、力和逐原子位力恢复输入位置 dtype，图能量与图位力使用 output_energy_dtype，内部归约使用 reduction_dtype。create_graph 由 model.training 决定。

## 去噪力条件与两套向量头 {#denoising}

active_mode=dens 需要已注册 denoising、type_std 和 force_scale。denoise 复制工作字典，将 pos、edge_vectors 及存在的 edge_cell_shift 分离为几何输入，辅助条件与 force_input 的连续连接保留。force_input `(N,3)` 缺省为零，noise_mask `(N,)` 缺省为 False。

ForceEmbedding 将物理力的模长和球谐映射为完整 node_seed_features，在来源规定的投影后应用掩码。DenoisingFitting 共享标量拟合并使用独立 clean/denoising 向量头。公开 forces 始终为 clean 物理力，normalized_forces 按掩码选择训练分支

$$
 f_i^{train}=M_i f_i^{denoise}+(1-M_i)f_i^{clean}.
$$

DenoisingReadout 分别应用逐类型能量标准差/偏置和全局力 RMSD，返回 normalized_atomic_energy、normalized_total_energy、normalized_forces、normalized_clean_forces、normalized_denoising_forces。标签 normalize_energy 的全局标准差使用类型 0，各量的语义见[去噪读出](../nn/physical_readout.md#denoising)。解析 pair bridging 在 dens 路径抛出 NotImplementedError。

dens 的 atomic_energy、forces 和 atom_mask 在输入位置 dtype 与 edge_dtype 不同时转回位置 dtype，此时 atom_mask 为浮点张量。total_energy 使用 output_energy_dtype，归一化训练字段保留各自的计算/归约精度。

整网转换将 ForceEmbedding 与向量头对齐到描述符 Wigner 基。来源的 `(-y,z,-x)` 向量基与主干 `(y,z,-x)` 的关系通过输入球谐前反射及输出固定变换处理，原生公共力使用物理 XYZ。与实际参考整网比较时，to_reference_denoising_inputs 和 from_reference_denoising_outputs 应用于对应端点。

来源 ForceEmbedding 使用 integral、Condon–Shortley 的 Legendre 球谐及 epsilon clamp。角坐标延拓在零力/极轴具有导数奇异性，力模长低于 epsilon 时该延拓具有旋转缺陷。共享递推保留普通方向的输入导数，来源原位 Legendre 写入的力输入 AD 限制在验证报告中独立记录。

## 精度、重计算和编译入口 {#execution}

compute_dtype 控制几何和初始化，parameter_dtype 控制主干，output_dtype 控制描述符。训练 CUDA 主干可启用 BF16 AMP，辅助分支依照各自精度声明求值。模型在 CUDA 调用期间临时设置 training_precision/eval_precision，结束后恢复先前矩阵乘法设置。

交互检查点策略在共享 checkpoint_call 中执行，显式传入本次径向、旋转、包络及其他几何张量，随机状态按其执行契约重放。compile_force_readout 编译纯能量及 torch.func 边梯度组装，compile_denoising 编译去噪张量计算，数据准备位于这些编译入口之外。

编译执行缓存独立于 state_dict，dtype/device 迁移和 clear_execution_cache 使其失效，序列化保存数学状态。分布式通信由独立执行设施提供。

## 状态转换与数值范围 {#conversion}

[描述符与条件性质转换](../conversion/conditioned_models.md)给出实际来源的稀疏/邻居描述符、独立拟合、完整保守与去噪调用，连接三类数据域、固定矢量约定和各自的导数目标。

from_reference 按来源实际配置构造描述符、完整 ener/dens 模型或独立数学组件，convert_weights 在同一 ConversionSession 中规划和提交全部状态。类型表、独立特征组、受约束偏置、复线性、固定 Wigner/网格常量、LoRA 和冻结标志按实际坐标处理。

完整保守模型使用 convert_model_inputs 对接 lower 数据，dens 使用 convert_denoising_inputs。输入准备根据已给的邻居槽、扩展节点及 mapping 构造本机图，空间搜索、周期镜像生成及跨进程交换由调用方提供。

verify_conversion 要求显式来源/目标调用、输出 schema 和实际可微端点。能量边叶、去噪分离几何与辅助条件分别限定输入 AD 范围，参数目标和来源有效高阶观测写入 VerificationReport。方法见[数值验证](../conversion/verification.md)，参数、快照及低秩坐标见[转换会话](../conversion/index.md)。

## SeZM 的特征组门控 {#focus-spherical-gate}

`FocusSphericalGate` 按独立特征组消费 `(...,D,F,C)`，要求球面计划每阶一个副本。它从首个 $l=0$ 分量生成逐组、逐阶、逐通道门，输出同形特征。门生成的分组线性权重以标准差 0.01 的正态分布初始化，Sigmoid 后的门在相同来源阶的所有保留 $m$ 上共享。

默认标量输出为 $\phi(x^{(0)})$。传入同形 `gate` 张量时，仅消费其首个标量切片生成门，标量输出变为 $x^{(0)}\phi(g^{(0)})$。其余表示分量取自 `values`。该组合用于 SeZM 特征组中的门控及 GLU 分支。 门索引的低精度梯度归约使用 [input 策略](../primitives/activations.md#implementation)。特征组与注意力头的定义见[表示布局](../irreps/layout.md#feature-groups)。

## API {#api}

::: equitorch.nn.FocusSphericalGate

::: equitorch.nn.SeZMDescriptor
::: equitorch.nn.SeZMModel
::: equitorch.nn.GeometricSeed
::: equitorch.nn.EnvironmentSeed
::: equitorch.nn.ChargeSpinCondition
::: equitorch.nn.RadialDegreeMixing
::: equitorch.nn.SphericalInteraction
::: equitorch.nn.ForceEmbedding
::: equitorch.nn.SphericalVectorHead
::: equitorch.nn.DenoisingFitting
