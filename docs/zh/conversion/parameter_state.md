# 标量、专家、低秩与快照的参数状态

同一个线性前向可以由基础矩阵、固定尺度、专家混合或低秩因子产生，也可以消费已保存的推理快照。转换需同时确定有效矩阵的算术、原始参数的注册坐标和快照状态，再把它们接入共同的输入与输出契约。

## 标量矩阵的实际算术 {#scalar}

convert_scalar_network 组织完整会话，支持来源 NequIP 标量层/MLP、e3nn FullyConnectedNet、EV3 标量读出/门控组合及相应共享模块。Session.common 先为同名同形状参数登记映射，check_scalar_mlp 核对层宽、层数、偏置、非线性结构和实际激活，map_scalar_layer 处理具体算术与固定数值状态。

| 来源配置 | 目标执行定义 |
|---|---|
| NequIP alpha 层 | `(N,I)` 与 `(I,O)` 权重，先乘实际 alpha，再用 mm/addmm，输出可带偏置 |
| 深线性权重链 | 保留每个矩阵参数，迁移实际 alpha/scale 缓冲区 |
| e3nn 方差层 | 权重除以输入方差尺度，按来源激活二阶矩及输出方差恢复 |
| 共享 ScaledScalarLinear | 核对输入/输出宽度、scale_operation、matrix_input、output_scale 及实际尺度 |

NequIP alpha 层、e3nn 方差层及共享 ScaledScalarLinear 分支的目标权重采用 `(I,O)`，以行向量右乘。EV3 的 ScalarFeedForward 和 ScalarGatedProduct 则保留各成员 `nn.Linear` 的 `(O,I)` 参数，执行 `x @ W.T + b`。会话按实际成员登记参数坐标。

e3nn 有激活的层使用

$$
 y=\sqrt{v_{out}}\,\widehat\phi\!\left(xW/\sqrt{I v_{in}}\right),
$$

无激活时采用权重除数 $\sqrt{I v_{in}/v_{out}}$。NequIP 的实际 alpha 缓冲区通过 constant_buffer 迁移，构造与dtype转换产生的舍入随其数值保存。

检查范围按具体分支确定。共享层分支覆盖矩阵及缩放执行元数据，完整激活作用还通过显式模块配置和数值验证核对。标量读出与条件二次乘积的来源配置由其对应组合检查器处理。运行数学及各形状见[标量网络](../nn/scalar_networks.md)。

```python
import torch
from e3nn.nn import FullyConnectedNet
from equitorch.nn import VarianceScalarMLP
from equitorch.convert.modules.scalar_network import convert_scalar_network
from equitorch.convert.base.verification import verify_module_conversion

activation = torch.nn.functional.silu
source = FullyConnectedNet([2,3,1],act=activation).double()
target = VarianceScalarMLP([2,3,1],activation).double()
conversion = convert_scalar_network(source,target)
verified = verify_module_conversion(
    source,target,torch.randn(4,2,dtype=torch.float64),conversion=conversion,
    reference_forward=lambda module,x: {"features": module(x)},
    target_forward=lambda module,x: {"features": module(x)},
    outputs={"features": ()},loss_key="features",energy_is_scalar=False,input_axes=(),
)
assert conversion.complete and verified.fully_verified
```

## 类型仿射的独立系数 {#scaling}

map_atomwise_affine 读取来源 NequIP/Allegro 的 field、out_field、type_names、out_dtype，以及 scales/shifts 的共享或查表方式。目标 AtomwiseAffine 使用 affine、fused=True 和相同计算精度，尺度与平移分别按实际形状登记。

$$
 y_i=s_{z_i}x_i+b_{z_i}.
$$

零尺度是合法仿射坐标，尺度和平移按独立参数坐标映射，冻结标志和参数/缓冲区身份由完整报告核对。系数梯度通过数值验证接口比较。SpeciesWiseRescale 与 MACE ScaleShiftBlock 对应的共享 ScalarScaleShift 使用 indexed 查询、独立乘加和输入计算精度。

convert_scaling 根据目标组合选择上述分支，并检查全部状态覆盖。类型行和物理单位由各模型准备接口确定，系数查询形状见[标量缩放](../nn/scalar_scaling.md)。

## 专家矩阵及运行时路由 {#experts}

map_expert_linear 读取实际 UMA MOLE/MOLEDGL 的专家数、输入/输出宽度和共享偏置。权重坐标均为 `(P,O,I)`，MOLE 对应目标 linear 执行策略，MOLEDGL 对应 matmul。

$$
 W_b=\sum_pa_{bp}W_p,\qquad y=W_bx+b.
$$

专家权重和共享偏置进入状态映射，系数 a、系统分段和块内起始位置作为运行时输入。from_reference 按来源矩阵 dtype/device 构造目标并继承训练模式与各参数的 requires_grad 标志。

map_expert_so2 处理来源 SO2_m_Conv 中的无偏置专家 fc。频率 m 的副本数为 $L-m+1$，输入/输出独立通道分别声明，目标 ExpertSO2Linear 使用单频、复混合和显式通道布局。

来源实/虚权重形状为 `(P,2*(L-m+1)*C_out,(L-m+1)*C_in)`，按目标 expert_weights 形状重塑。两端完整频率/副本布局、偏置与通道在构造映射时核对。convert_expert_weights 组织状态提交，运行系数归一化与 SegmentPartition 见[专家参数](../nn/experts.md)。

## 低秩拓扑、基础参数与共享输入基 {#low-rank}

低秩有效矩阵由

$$
 W_{eff}=W_{base}+sBA
$$

构成。attach_source_low_rank 在新目标构造期间，根据实际 LoRASO3/LoRASO2 元数据安装共享 LowRankWeight 参数化，之后再建立 ConversionSession。

SO(3) 的参数批次轴为 `(L+1,)`，输出组为 `(F,C_out)`，每个角阶内的 F 个特征组共享同一输入基 A。SO(2) 按各频率部分安装，输出组含 F 和实际实/虚输出行，保持来源输入基的共享结构。

original_parameter_member 返回普通基础成员名或公开的 parametrizations.<name>.original。外围表示映射负责基础矩阵的转置/重塑，map_source_low_rank 单独登记实际 A/B 源参数到适配器参数，并核对 rank、scale、batch_shape、output_shape 和收缩顺序。

SO(3) 采用 output_first，SO(2) 采用 input_first。来源前向使用的 Python scaling 与适配器配置精确匹配，lora_scaling 检查点缓冲区按其固定元数据角色登记。可训练与冻结坐标由统一报告继续检查。

已有目标的权重转换使用已安装的拓扑。显式合并产生新的基础矩阵及参数坐标，其后续报告根据新结构建立。安装、导出及共享规则见[低秩参数化](../nn/low_rank.md)。

## 标量推理快照 {#scalar-snapshot}

map_scalar_snapshot 将来源实际 UnifiedRadialMLP 的持久缓冲区映射到 ScalarMLPSnapshot。来源 num_layers 表示并行径向网络数，对应目标 num_networks，每个网络为三层线性、两层 LayerNorm 和 SiLU。

| 来源缓冲区 | 目标缓冲区 |
|---|---|
| W1_cat、b1_cat | first_weight、first_bias |
| ln1_weight、ln1_bias | norm1_weight、norm1_bias |
| fc2_weight、fc2_bias | hidden_weight、hidden_bias |
| ln2_weight、ln2_bias | norm2_weight、norm2_bias |
| fc3_weight、fc3_bias | output_weight、output_bias |

映射核对并行网络数、隐藏宽度、epsilon 和十个张量的实际形状，再以 constant_buffer 登记。目标快照由缓冲区持有，原网络的参数更新和快照重建具有各自状态过程。输入 AD 沿保存的线性映射与非线性继续传递，具体输出元组与形状见[标量快照](../nn/scalar_networks.md#snapshot)。

## SO(2) 实时权重与分离快照 {#so2-snapshot}

map_so2_module 根据实际来源类型和目标 weight_state、radial_input、internal_weights 确定消费策略。

| 来源类型 | weight_state | 径向输入 |
|---|---|---|
| SO2_m_Conv | live | 独立正频矩阵 |
| SO2_m_Conv_Block | snapshot | 独立缓存正频矩阵 |
| SO2_Convolution | live | raw，内部/外部权重由来源配置确定 |
| SO2_Conv1_WithRadialBlock | snapshot | precomputed，外部权重 |
| SO2_Conv2_InternalBlock | snapshot | raw，内部权重 |

SO(2) 快照块同时映射原始 fc 参数及实际缓存。来源 `_w_block=None` 对应未准备状态；非 None 时，将其完整复矩阵

$$
 \begin{pmatrix}U&-V\\V&U\end{pmatrix}
$$

检查为一致的复块，再压缩为拼接 `(U;V)` 的目标 cached_weights。cache_state 记录 ready 标志，constant_buffer(replace=True) 在提交时建立新的缓存存储。

原始参数保持其注册与训练角色，快照前向消费分离的保存值。输入梯度和参数连接分别遵循这一实际图，原 fc 的参数梯度在该支路为 None。标准即时执行对未准备快照进行首次准备，编译/导出入口使用显式准备后的状态。ready快照取自来源实际缓存或显式 refresh_cache，参数更新及 state_dict 加载后的前向继续消费该保存值。算子派生执行缓存的策略见[执行配置](../nn/regularization.md#execution)。

## 状态转换与数值检查的衔接 {#verification}

上述完整 convert 入口返回 ConversionReport，map/check 辅助函数供框架会话复用。其中 map_scalar_layer 负责算术及固定系数，参数同名映射由 Session.common 等外围登记过程完成。输入域、有效矩阵和原始参数坐标分别参加[数值验证](verification.md)。

## API {#api}

::: equitorch.convert.modules.scalar_network.check_scalar_mlp
::: equitorch.convert.modules.scalar_network.map_scalar_layer
::: equitorch.convert.modules.scalar_network.convert_scalar_network
::: equitorch.convert.modules.scaling.map_atomwise_affine
::: equitorch.convert.modules.scaling.convert_scaling
::: equitorch.convert.modules.experts.map_expert_linear
::: equitorch.convert.modules.experts.map_expert_so2
::: equitorch.convert.modules.experts.convert_expert_weights
::: equitorch.convert.modules.experts.from_reference
::: equitorch.convert.modules.low_rank.attach_source_low_rank
::: equitorch.convert.modules.low_rank.original_parameter_member
::: equitorch.convert.modules.low_rank.map_source_low_rank
::: equitorch.convert.modules.scalar_snapshot.map_scalar_snapshot
::: equitorch.convert.modules.so2_snapshot.map_so2_snapshot
::: equitorch.convert.modules.so2_snapshot.map_so2_module
::: equitorch.convert.modules.so2_snapshot.convert_so2_module
