# 转换的输入、参数坐标与状态提交

跨框架转换同时涉及图数据、表示坐标、学习参数和固定数值状态。输入准备确定物种、边方向及条件，数学映射确定各参数所在的副本与通道，状态会话把这些映射组织为可检查的提交，数值验证再检查实际网络及导数。

## 数学契约与来源对象 {#contract}

设输入准备为 T，输出坐标映射为 U，参数映射为 C，目标等价关系为

$$
 f_{eqt}(T(x);C(\theta))=U[f_{reference}(x;\theta)].
$$

转换入口读取实际来源模块的表示、路径指令、归一化、训练标志和参数所有权。完整框架使用 convert_weights(reference,target)，from_reference 按各框架的实际配置构造目标。独立模块通过[线性与张量积映射](tensor_maps.md)及[对称多项式基转换](contractions.md)连接到同一会话。

参数梯度在来源坐标下比较。将实参数或复参数的实/虚部分记为实坐标 theta，链式法则为

$$
 \nabla_\theta\mathcal L
 =J_C(\theta)^{\mathsf T}\nabla_{C(\theta)}\mathcal L.
$$

报告保存可执行 apply 函数，参数验证用当前来源张量重新求值 C，再通过 functional_call 注入目标模型。该路径保留转置、缩放、合并及基变换的真实导数。

## 数据准备与模型配置的连接 {#inputs}

物种使用显式模型级 SpeciesTable 或原子序数表，图域及整数晶格平移按模型入口定义。规范 edge_cell_shift 是笛卡尔位移，unit_shifts 是晶格坐标。来源同名字段的含义由该来源输入转换解释。

输入转换建立新字段映射或准备图，同时按具体函数声明保留连续位置、晶胞及条件的 AD 连接。依赖当前位置的几何缓存由该输入入口的策略处理。框架字段、球谐输出顺序与物理核常量见[输入图与来源字段](input_fields.md)，几何操作见[图处理](../data/processing.md)。

| 来源系列 | 输入与输出的连接依据 | 转换模块 |
|---|---|---|
| NequIP、Allegro | 模型类型行、连续图段、来源晶格字段与几何缓存 | equitorch.convert.models.nequip、equitorch.convert.models.allegro |
| MACE | SpeciesTable、显式 head 名称与节点/图能量读出 | equitorch.convert.models.mace |
| EquiformerV2/V3、UMA、eSEN | 原子序数、预计算周期图及来源输出结构 | equitorch.convert.models.equiformer_v2/v3、fairchem、esen |
| GGNN | 已准备的实际 edge_vec、物种行和边导数域 | equitorch.convert.models.ggnn、ggnn_v2 |
| SeZM/DPA4 | sparse/neighbors 输入域、拟合模式和去噪条件 | equitorch.convert.models.dpa4、dpa4_inputs、dpa4_model |
| QHNet、QHFlow2 | 分子消息、矩阵 pair、轨道轴及条件矩阵 | equitorch.convert.models.qhnet、qhflow2 |

这些模块的名称和字段按实际 API 使用，模型构造元数据、输入格式准备和状态映射共同确定转换对象。

## 一个会话中的参数与常量 {#state}

ConversionSession(reference,target) 记录两端 state_dict 及 StateEntry 元数据。state_dict 张量保持其原存储引用，会话用于结构和参数角色固定的一次规划与提交。

| StateEntry 字段 | 含义 |
|---|---|
| shape、dtype、device | 构造会话时观察到的张量元信息 |
| trainable=True | 可训练 Parameter |
| trainable=False | 冻结 Parameter |
| trainable=None | state_dict 中的缓冲区状态 |
| aliases | 同一 Parameter 对象的全部注册路径 |

state_entries 枚举 state_dict 的张量项。非持久缓冲区通过显式 constant_buffer 或缓存状态计划补充。注册为 None 的可选缓冲区通过其使用接口描述状态，缓存转换可读取其实际存在性。

每条 StateTransform 生成一个完整目标张量，sources 显式列出全部来源，apply(*source_values) 按该顺序求值。其他固定目标状态通过生成分类或常量计划覆盖。冻结参数与可训练参数均参与覆盖和独立坐标实维数检查，复参数的一个元素计为两个实坐标。

来源和目标的固定缓冲区可以直接映射、按实际值转移或按声明数学计划重建，相应原因进入报告。空结构缓冲区在 finish 中按其空域登记。数学 CG、统计权重、epsilon、Gaussian 常量及推理快照的数值角色由具体转换计划确定。

## 规划、组合与标准提交 {#planning}

典型调用按以下顺序组织。

```python
import torch
from torch import nn
from equitorch.convert.base.session import ConversionSession

reference = nn.Linear(2, 3).double()
target = nn.Linear(2, 3).double()
session = ConversionSession(reference, target)
with session.planning():
    session.common()
report = session.finish(
    source_constant=lambda name: None,
    target_constant=lambda name: None,
)
assert report.complete
x = torch.randn(4, 2, dtype=torch.float64)
torch.testing.assert_close(reference(x), target(x))
```

common 为同名同形状的 Parameter 及指定固定缓冲区登记恒等候选，并为已识别的标量网络、归一化、嵌入及径向组合核对数学配置。固定缓冲区名单为 balance_degree_weight、offset、running_mean、running_var、num_batches_tracked、bessel_weights、_rmax_recip、lower、upper。非恒等转换以 add 注册完整函数。replace_identity 将候选改为显式数学映射，compose 在已有映射外再组合一个可微函数。

source_name/target_name 依据实际注册模块树解析名称，target_parameter 从目标 Parameter 对象定位注册路径。低秩参数、共享模块和嵌套模型使用该实际所有权连接报告。

finish 的标准提交顺序为

1. 对固定缓冲区应用来源忽略及目标生成分类，检查完整覆盖、训练标志、别名和独立参数维数。
2. 求值全部映射，检查张量类型、目标形状和有限值，按目标 dtype/device 转换后再次检查有限值。
3. 求值非持久常量映射，检查目标缓存标志与规划时的一致性。
4. 统一共享参数别名的张量对象，以 strict=True 调用目标 load_state_dict，再提交非持久缓冲区和布尔缓存状态。

因此，映射与数值校验位于目标首次拷贝之前。最终加载遵循目标模块的 PyTorch state_dict 加载实现及其钩子。

## 共享参数、固定缓冲区与快照 {#sharing}

来源同一 Parameter 的多个名称按实际对象身份合为一个独立坐标。missing_source 对已映射的来源坐标展开其别名。目标共享参数的每个注册名都需有映射，resolve_parameter_aliases 在值相等时把它们绑定到同一个 Tensor 对象。

覆盖检查同时核对来源共享关系与目标共享关系，以及可训练/冻结坐标的独立实维数。mapped_parameters 用传入的当前来源参数及所需缓冲区重新求值映射，按当前目标 dtype/device 转换并统一别名，用于来源坐标的导数比较。

constant_buffer 要求两端是已注册、requires_grad=False 的缓冲区。两端都持久时使用常规状态映射，含非持久状态时记录 ConstantTransform，并在规划时对来源值执行 detach().clone() 保存独立快照，finish 从该快照求值。replace=True 为非持久目标缓冲区整体赋新存储，使此前前向引用的旧快照继续对应其原计算图。

cache_state 从已注册可选来源缓冲区在规划时是否为 None，生成目标普通布尔属性的 readiness 计划，最终提交时更新。快照值和当前学习参数分别采用对应映射，来源可微参数坐标进入参数报告。

## 已识别的归一化与块矩阵 {#mathematical-profiles}

scalar_norm 核对来源标量 RMS 的通道/特征组、epsilon、计算精度、仿射顺序和恢复输入 dtype 策略，再迁移权重及实际 epsilon 张量。spherical_norm 还核对统计 scope、系数 degree 次序、标量中心化、degree 平衡、统计权重持久性及仿射存储。

so3_linear 读取来源 expand_index，验证每个表示块选择一个独立的角阶矩阵，将合法矩阵行排列吸收到目标扁平权重。偏置依据实际平凡表示坐标映射。

so2_blocks 按目标频率顺序拼接来源复线性实/虚矩阵，核对输入/输出副本、独立通道与无偏置策略。分离的来源 SO(2) 快照采用对应快照转换计划。块矩阵、CG 路径和耦合基的定义见[线性](../primitives/linears.md)、[张量积](../primitives/tensor_product.md)和[耦合计划](../irreps/coupling.md)。

标量尺度、专家矩阵、低秩因子和来源快照的具体映射见[参数化与快照](parameter_state.md)。

球面与坐标架网格将来源实际合成/分析矩阵及通道网络连接到目标系数布局，见[网格固定基与参数](grid_fields.md)。注意力的查询、softmax 参数、激活槽和随机掩码位置按操作树核对，见[注意力与随机组合](stochastic.md)。

这些共享映射组成完整球面网络时，局部输入列、输出行和径向生产者还须连接同一来源副本坐标。由独立矩阵、注意力/FFN到实际来源模型及物理验证的调用链见[球面模型转换](spherical_models.md)。

径向局部卷积进一步连接具名物理头时，可以按实际来源配置构造整个目标，再在同一显式图上组织输出schema和参数目标。[径向卷积与多头模型转换](esen_models.md)说明独立组件、完整模型工厂及各类读出的接续方式。

条件与专家网络还把后端状态、图分段及数据集输出域纳入转换配置。[条件主干与数据集读出转换](uma_models.md)由实时/快照主干接到具名物理模型，并用独立能量和参数目标回调组织梯度观测。

轨道矩阵任务还需要匹配双轨道基、外部权重头以及消息/pair端点。[轨道矩阵转换](orbital_models.md)把路径与展开计划接到完整来源模型，并明确时间和矩阵条件的联合求导目标。

描述符接入条件性质头时，需要先区分本地节点、镜像和力散射域，再连接不变拟合及物理统计。[描述符与条件拟合转换](conditioned_models.md)以实际稀疏、邻居、保守和去噪调用说明这些边界，并分别声明几何与条件的导数端点。

## 报告、失败与检查范围 {#reports}

ConversionReport.complete 检查已登记状态的覆盖、训练/共享关系、unsupported、failures 和参数维数。missing_source/missing_target 分别定位来源及目标缺项，ignored_source/generated_target 保存固定状态分类理由。

planning 把表示、架构及元数据错误附到当前报告的 unsupported，并保留首次失败。规划中的 RuntimeError 按执行失败记录。张量映射执行、形状或有限值失败通过 ConversionError 带出当前报告。修正来源、配置或映射后，以新会话开始后续转换。

report.to_dict 导出状态元数据、映射的可执行标志和诊断信息。apply 函数由报告对象持有。validate_modules 检查当前状态名、形状、训练标志、别名及已声明常量结构，目标 dtype/device 用于重新求值映射。

VerificationReport 记录实际完成的数值范围，passed 对应非空成功比较，fully_verified 进一步要求前向、输入梯度、输入 HVP、参数梯度及混合导数范围，并且 not_checked 为空。来源坐标参数 HVP 的数量及额外检查按具体验证入口声明。输出schema、比较预算与高阶观测的用法见[数值验证](verification.md)，变换律见[转换数学定义](../math/conversion.md)。

## API {#api}

::: equitorch.convert.base.session.ConversionSession
::: equitorch.convert.base.report.StateEntry
::: equitorch.convert.base.report.StateTransform
::: equitorch.convert.base.report.ConstantTransform
::: equitorch.convert.base.report.CacheStateTransform
::: equitorch.convert.base.report.ConversionReport
::: equitorch.convert.base.report.ConversionError
::: equitorch.convert.base.report.state_entries
