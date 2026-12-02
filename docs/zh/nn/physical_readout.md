# 能量、力、位力与应力读出

物理读出连接模型预测与具体观测。能量导数、保守边梯度和直接向量或张量预测采用各自的图连接、符号、归约及单位。构造任务时应先声明能量是和还是均值、边向量的方向，以及应力是否包含体积与对称化，再选择共享读出组合。

## 物理量的变换与形状 {#observables}

不变能量、笛卡尔力与二阶应力的旋转作用为

$$
 E'=E,\qquad \mathbf F'_i=R\mathbf F_i,\qquad
 \sigma'_b=R\sigma_bR^{\mathsf T}.
$$

平移不变的能量给出平移不变的力和物理应力，节点置换相应重排原子输出。位力同样是笛卡尔二阶张量。以下接口采用 `(N,3)` 力与完整 `(B,3,3)` 或行优先 `(B,9)` 张量。Voigt 六分量需按数据定义显式转换。

对总能量 $E$、对称应变 $\epsilon_b$ 和体积 $V_b$，共同的应变读出定义为

$$
 \mathbf F_i=-\frac{\partial\sum_bE_b}{\partial\mathbf r_i},\qquad
 \mathcal V_b=-\frac{\partial\sum_bE_b}{\partial\epsilon_b},\qquad
 \sigma_b=-\mathcal V_b/V_b.
$$

具体体积、边方向和输出布局见下面的组合契约。梯度与 Hessian 的变换按各微分输入的对偶表示确定，通用字段导数见[负梯度读出](gradient_output.md)。

## 包裹能量前向的应变读出 {#strain}

`ForceStressOutput(func,...)` 注册输入输出均为字典的能量模型 `func`。`do_derivatives=True` 时，在启用梯度的上下文中调用该模型，再求物理导数。结束后恢复调用方梯度模式。`do_derivatives=False` 直接调用能量模型，沿用调用方上下文。

### 字典消费与分支选择

默认键可通过 `key_mapping` 重映射，内部 `_displacement` 为固定键。

| 分支 | 读取 | 写入与返回 |
|---|---|---|
| 预计算边向量存在 | `edge_vectors` 及能量模型输入，模型结果中的 `total_energy` | 追加 `edge_forces=+dE/d(edge_vectors)` |
| 位置力，`compute_stress=False` | `pos` 及能量模型输入、结果 `total_energy` | 追加 `forces=-dE/dpos` |
| 位置与应变 | `pos`、可选 `cell`，存在 `batch` 时读取 `ptr`，其余能量模型字段 | 追加 `forces`、`virial`、`stress`，移除临时 `_displacement`，恢复返回字段 `pos` 与 `cell` |

边分支优先于位置分支，采用来源 LAMMPS 的正边梯度接口。它设置 `create_graph=False`，保留能量图。求位置导数的图网络入口可在准备几何时移除缓存边向量，并由当前位置重新计算几何。

导数路径先建立输入字典浅副本，能量模型消费该副本并返回结果字典。共享输入张量仍保留其存储和图连接。直接能量模式将原始字典传给 `func`，副作用由该模型声明。

位置或边变量须在能量前向发生前已设置 `requires_grad=True`，封装会检查该条件。只有预先启用梯度且实际连接到目标的张量，才能获得对应导数。

### 应变、批次和体积

位置输入为 `(N,3)`。无 `batch` 时按一个图计算，存在 `batch (N,)` 时，图数由显式 `ptr (B+1,)` 的长度决定，保留尾部空图。

封装引入零值位移矩阵 $d_b$，取对称部分 $\epsilon_b=(d_b+d_b^{\mathsf T})/2$，对位置和晶胞施加同一应变

$$
 \mathbf r'_i=\mathbf r_i+\mathbf r_i\epsilon_{b(i)},\qquad
 C'_b=C_b+C_b\epsilon_b.
$$

这里位置和晶胞行向量按行存储。能量模型须消费当前形变后的几何字段，预计算周期笛卡尔平移也需按相同物理定义处理。

晶胞可为共享 `(3,3)`、单行批次 `(1,3,3)` 或逐图 `(B,3,3)`，共享晶胞在内部扩展到全部图。体积为 $|\det C_b|$，要求有限且严格大于零。缺少晶胞时仍计算应变位力，但 `stress` 返回持久 `_empty` 缓冲区，形状为 `(0,)`。`compute_stress=False` 跳过应变与体积计算，允许零体积晶胞。

`forces` 为 `(N,3)`，`virial` 与有晶胞的 `stress` 为 `(B,3,3)`。返回结果中的位置恢复为原张量，有晶胞时也恢复原晶胞对象。

### 未连接输入与应力保护

默认 `allow_unused=False` 要求几何输入连接到可微能量。开启后，未使用的位置或应变导数返回匹配输入的零力与零位力。未使用应变时，返回零应力，并避免引入体积除法的晶胞自动微分连接。能量本身没有自动微分图时仍无法求导。

`stress_limit` 为可选有限正数，将绝对值达到或超过阈值的应力分量置零，力与位力保持原值。该操作为逐分量保护，其阈值边界需按具体配置检查旋转行为与高阶导数。MACE 组合使用 `stress_limit=1e10,allow_unused=True`，通用 NequIP/Allegro 组合默认严格求导。

位置分支使用 `create_graph=self.training,retain_graph=True`。评估模式的导数计算不创建新导数图，体积等显式运算仍可保持晶胞连接。训练模式为可微导数运算保留图，常量或结构零导数的后续微分需按实际连接处理。


```python
import torch
from torch import nn
from equitorch.nn.readouts.gradient import ForceStressOutput

class PairEnergy(nn.Module):
    def forward(self, data):
        vector = data["pos"][1] - data["pos"][0]
        return dict(data, total_energy=0.5 * vector.square().sum().reshape(1))

model = ForceStressOutput(PairEnergy())
pos = torch.tensor([[0., 0., 0.], [1., 0., 0.]], requires_grad=True)
output = model({"pos": pos, "cell": torch.eye(3)})
assert output["forces"].shape == (2, 3)
assert output["stress"].shape == (1, 3, 3)
```

## 规范边梯度的保守组装 {#conservative-edges}

`ConservativeEdgeReadout` 以边向量

$$
 \mathbf v_e=\mathbf r_{t(e)}-\mathbf r_{s(e)}+\mathrm{shift}_e
$$

为求导坐标。对位置力的保守解释，假设能量的全部位置依赖经这些边向量进入，且周期偏移在该位置导数中固定。令 $g_e=\partial\sum E/\partial\mathbf v_e$，保留掩码为 $k_e\in\{0,1\}$，实际组装使用 $\widetilde g_e=k_eg_e$，计算

$$
 \mathbf F_i=\sum_{e:s(e)=i}\widetilde g_e-\sum_{e:t(e)=i}\widetilde g_e,\qquad
 \mathcal V_e=-\widetilde g_e\otimes\mathbf v_e.
$$

`forward` 对能量求一次边梯度，`assemble` 可直接消费预先计算的梯度。两者返回 `(forces,atomic_virial,virial)` 张量元组，不写入数据字典。

| 输入 | 形状及匹配 |
|---|---|
| `energy` | 可微能量张量，全部元素求和 |
| `vectors`、`gradient` | `(E,3)`，同一边顺序 |
| `scatter_edges` | `(2,E)`，发送端在前、接收端在后 |
| `node_batch` | `(N_scatter,)`，定义散射节点域 |
| `keep` | `(E,)` 布尔保留掩码 |
| `num_graphs` | 显式图数 B |
| `coordinate_correction` | 可选 `(N_scatter,3)` |

掩码先将未保留边的梯度置零。每条边的位力向两端各分配一半，得到 `(N_scatter,3,3)` 原子位力。若提供坐标修正，还向每个原子加 $\mathbf F_i\otimes\Delta\mathbf r_i$。图位力在转换为 `reduction_dtype` 后按 `node_batch` 归约为 `(B,3,3)`。力保持实际梯度的计算精度，图数可包含空图。

在上述能量依赖条件下，当散射端点与边向量的位置依赖对应，且被丢弃边对报告能量的梯度为零时，链式法则保证上述力等于该能量的位置负梯度。例如可在能量构造中同步屏蔽这些边。能量存在额外位置依赖时，还需组装相应的梯度项。若筛选仍具有非零能量梯度的边，组装值与报告能量的导数可能不同。扩展节点域和坐标修正的使用还需遵循任务声明的物理映射。

此组合用于 SeZM 的保守边读出，`create_graph` 由调用方明确选择。应力体积和额外对称化由任务上层声明。

## 来源读出的方向与归约 {#source-conventions}

来源网络可在共享自动微分基础上使用不同观测约定。各网络入口还需与[边方向](edge_frames.md)声明匹配。

| 来源路线 | 定义与形状 |
|---|---|
| NequIP/Allegro、MACE 应变路线 | 负位置梯度力，负应变导数位力，应力为负位力除绝对体积，完整 `(B,3,3)` |
| Equiformer V3 能量导数路线 | 同类对称应变定义，周期位移随当前晶胞或显式位移参与形变 |
| UMA 能量导数路线 | 负位置梯度力，位置项与晶胞项的对称和除绝对体积，行优先 `(B,9)` |
| GGNN V1 边路线 | `[receiver,sender]`，向量为 sender 减 receiver，按 receiver 加边梯度、sender 减边梯度，外积向量在前、梯度在后，除有符号体积 |
| GGNN V2 边路线 | 同一边方向，外积按节点和图归约后取对称部分，再除有符号体积，行优先 `(B,9)` |
| SeZM 保守边路线 | 使用上文规范方向，位力为负梯度外积向量，均分两端并支持坐标修正 |

GGNN 的 `per_graph=True` 按 `natoms` 长度保留图域，关闭时对全部节点求和再向给定晶胞广播。其有符号行列式在晶格行标记固定、只反射笛卡尔坐标时变号，应力会附加取向符号。O(3) 物理应力验证须同时声明晶格基及整数平移的取向处理。

UMA 的返回能量可为均值，而物理导数使用未除原子数的 `energy_part`

$$
 E_{part,b}=\sum_{i:b(i)=b}e_i,\qquad E_{mean,b}=E_{part,b}/N_b.
$$

节点能量以 FP64 归约，模型底层计算精度仍由网络决定。位置和晶胞项的应力使用

$$
 W_r=\sum_i(\partial E/\partial\mathbf r_i)\otimes\mathbf r_i,\qquad
 W_C=C^{\mathsf T}(\partial E/\partial C),\qquad
 \sigma=\operatorname{sym}(W_r+W_C)/|\det C|.
$$

直接预测的力与对称应力由相应表示头和张量读出生成，缩放及图归约由模型声明。其数学定义依据预测头的表示作用，相关接口见[张量读出](tensor_readout.md)。

## 去噪与直接力的统计读出 {#denoising}

`DenoisingReadout` 接受显式张量，不读取输入字典，返回固定输出键的新字典。它在 SeZM 组合中将归一化原子能量、干净力和去噪向量恢复为物理输出及训练目标。

构造器保存 `type_std (T,1)` 和标量 `force_scale` 为持久缓冲区，图累加精度由 `reduction_dtype` 声明。调用输入为能量 `(N,1)`、干净与去噪向量 `(N,3)`、类型与图编号 `(N,)`、布尔噪声掩码 `(N,)`、`type_bias (T,1)` 和 `type_keep (T,)`。类型的非负值须在表域内，负类型使用第零行安全读取并被原子掩码屏蔽。`type_keep` 在计算中转为 INT32，作为保留表时使用布尔值或 0/1。

定义安全类型索引 $\bar z_i=\max(z_i,0)$，原子有效掩码为 $a_i=\mathbf1_{z_i\ge0}\,\operatorname{int32}(\mathrm{type\_keep}_{\bar z_i})$，则

$$
 \widetilde e_i=a_ie_i,\qquad
 e_i^{phys}=\widetilde e_i\,[a_i\sigma_{\bar z_i}]+a_i\mu_{\bar z_i},\qquad
 \mathbf F_i^{phys}=s_Fa_i\widetilde{\mathbf F}_{i,clean}.
$$

噪声掩码只在归一化力目标中选择 clean 或 denoising 分支，物理 `forces` 使用干净分支。

| 返回键 | 形状及含义 |
|---|---|
| `atomic_energy`、`normalized_atomic_energy` | `(N,1)` 物理与掩码后归一化能量 |
| `total_energy`、`normalized_total_energy` | `(B,)`，各自按声明精度求和 |
| `forces` | `(N,3)`，恢复物理尺度的干净力 |
| `normalized_forces` | `(N,3)`，噪声掩码选择的归一化目标 |
| `normalized_clean_forces`、`normalized_denoising_forces` | `(N,3)`，各掩码后分支 |
| `atom_mask` | `(N,)` INT32 有效原子掩码 |

`normalize_energy` 与 `denormalize_energy` 使用各图原子偏置之和及第零类型标准差处理 `(B,)` 图目标。力目标的方法分别除以或乘以全局 `force_scale`。这些统计量的正值与单位由调用方保证。

## 屏蔽成对核势 {#pair-energy}

`ScreenedPairEnergy` 组合核电荷查表、屏蔽 Coulomb 标量与接收节点归约。输入为向量 `(E,3)`、规范边 `(2,E)`、类型 `(N,)` 和 `keep (E,)`，返回 `(N,1)` 原子能量张量。

每条有向边贡献一半成对能量到接收端，成对公式见[径向物理内核](../primitives/radials.md#composition)。距离在 FP64 中求范数并取 `distance_floor` 下界，结果恢复向量精度。`real_type_count` 区分普通与扩展类型，查表先将负类型截为零，再对大于等于该上限的索引减去上限一次。全部映射索引均须处于核电荷表域内，查表发生在边掩码之前。

`keep` 须为布尔掩码，只有保留边且两端原类型小于该上限时贡献能量。负类型满足这一比较，若其边被保留，仍可能贡献第零类型的能量，原子有效性由上层掩码声明。

模块直接使用传入掩码，截断和额外原子有效性由上层准备。核电荷表为持久缓冲区，屏蔽系数与物理常量由构造参数声明。

## 导数验证的接口边界 {#verification}

物理损失可能需要能量的三阶或四阶导数。验证应分别核对输出、几何梯度、参数梯度和 Hessian 作用，并使用相同能量归约及晶胞连接。求值输出数值一致所覆盖的是该输出域。

自动微分图和编译策略还受具体执行后端支持范围影响。需要高阶导数时，可显式选择共享原语的 autograd 执行策略。结构性未连接参数的 None 梯度与编译物化零梯度可能对优化器产生不同作用，需按实际参数连接记录。

来源高阶 AD 有限制时，验证接口可对实际来源的一阶梯度使用收敛方向差分，固定随机数并保留来源参数、状态及其计算精度。参考差分精度和原生解析计算精度分别声明，具体配置与报告见[转换与验证](../conversion/index.md)。

## API {#api}

::: equitorch.nn.readouts.gradient.ForceStressOutput
::: equitorch.nn.readouts.physical_readout.ConservativeEdgeReadout
::: equitorch.nn.readouts.physical_readout.DenoisingReadout
::: equitorch.nn.readouts.physical_readout.ScreenedPairEnergy
