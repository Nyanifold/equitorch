# 数值等价、来源参数梯度与高阶观测

数值验证先声明输入、输出、求导目标和表示轴，再在相同物理坐标下比较来源与目标。状态报告提供可执行参数映射，VerificationReport 记录实际完成的前向、输入导数和来源坐标参数导数范围。

## 输出 schema 与表示 L2 {#comparison}

outputs 将必需输出名映射到 representation_axes。向量可用 `(-1,)`，矩阵可用 `(-2,-1)`，空元组表示各元素都是独立标量。其他轴共同作为采样/通道轴。compare_outputs 对每个必需键调用 compare_tensor，额外字段按调用方的 schema 选择。

compare_tensor 要求两端形状与 dtype 一致、必需张量非空且全部有限，目标可搬到来源设备比较。整数与布尔值还要求逐项精确相等。浮点/复数诊断在 FP64/complex128 累积，将每个样本与通道的表示轴展平为向量。

对第 j 个表示向量，误差与参考尺度为

$$
 e_j=\|y_j^{target}-y_j^{reference}\|_2,\qquad
 s_j=\|y_j^{reference}\|_2.
$$

全部向量均须满足 $e_j\le atol+rtol\,s_j$，同时核对按非表示轴平均差向量后的 L2。TensorComparison 保存

| 字段 | 实际定义 |
|---|---|
| worst_l2 | $\max_j e_j$ |
| mean_l2 | $\|J^{-1}\sum_j(y_j^{target}-y_j^{reference})\|_2$ |
| relative_l2 | $\max_j e_j/\max(1,s_j)$ |
| reference_norm | $\max_j s_j$ |
| shape、atol、rtol | 共同形状与该次比较预算 |

mean_l2 使用的相对预算尺度为 $J^{-1}\sum_js_j$。最大向量误差和均值诊断分别记录，矩阵的双轴 L2 即 Frobenius 范数。

## 输入求导目标与报告范围 {#input-derivatives}

verify_pair 接收来源/目标回调和一个独立 variable。energy_is_scalar=True 对 loss_key 的所有元素求和，否则使用同一系数基中的固定协向量投影

$$
 L=\operatorname{Re}\langle A,y\rangle,\qquad
 g_x=\nabla_xL,\qquad h_x=\nabla_x\langle v,g_x\rangle.
$$

两端在同一点采用相同 A 与 v。一般群作用下，输入、输出、协向量及 Hessian 切向量的变换律由调用方声明。参数作为模型标量坐标，其比较坐标由转换函数决定。

前向与求导重建回调采用相同局部随机种子，管理 CPU 及 variable 所在 CUDA 设备的 RNG。显式 parameter_check 使用其自身的 RNG 策略，内置 parameter_gradient_check 自行管理同种子求值。两端及其全部子模块临时置为 eval，结束时恢复各模块原 training 标志。独立变量使用 detach().clone() 后启用梯度，回调消费的其他对象按回调自身的准备与副作用定义处理。

reference_energy/target_energy 返回含 loss_key 的 Mapping，以重建求导所需的能量图，该键的张量与对应前向输出先做数值一致性检查。目标须连接所声明变量，常量一阶导数的 Hessian 以零表示。

| 验证层 | scope/状态 |
|---|---|
| compare_outputs | forward |
| verify_pair 的变量导数 | input_gradients、input_hvp |
| 来源参数回调 | parameter_gradients、input_parameter_mixed，以及提供时的 parameter_hvp |
| 缺少参数映射或混合检查 | not_checked 记录对应原因 |

passed 表示存在成功比较。fully_verified 还要求 forward、input_gradients、input_hvp、parameter_gradients、input_parameter_mixed 全部出现在 scope，且 not_checked 为空。参数 HVP 方向数按调用入口配置。

## 来源坐标的参数与混合导数 {#parameter-derivatives}

parameter_gradient_check 根据 ConversionReport.mapped_parameters 将当前来源参数映射到目标参数，再通过 functional_call 求目标损失。共享参数的全部名称绑定到同一个 Tensor 对象，完整链式法则经自动微分执行

$$
 g_\theta=\nabla_\theta L(x,C(\theta)),\qquad
 m_\theta=\nabla_\theta\langle v,\nabla_xL\rangle.
$$

parameter_hvp_projections>0 时，另以可复现的参数方向 q 计算

$$
 h_\theta=\nabla_\theta\langle q,g_\theta\rangle.
$$

每个可训练来源 Parameter 作为完整不变坐标向量比较，采用其全部轴的 Frobenius/L2 范数。冻结参数进入状态映射和共享检查，导数指标枚举当前可训练来源坐标。未连接参数记录零导数，空参数保存相应空形状的零指标。

无可训练参数时，回调返回 parameter_gradient/no_trainable_parameters 的显式 `(1,)` 零指标。提供自定义回调时，参数梯度必须覆盖全部可训练来源参数，混合组出现时也须完整。参数 HVP 使用从 0 连续编号的方向，每个方向覆盖同一完整参数集合。

## 模块级入口与标量目标 {#module-entry}

verify_module_conversion 接收 `(module,variable)` 形式的实际回调、输出 schema、loss_key 及可选 conversion。给出 conversion 时自动建立来源坐标参数检查，默认参数目标通过 required_output_objective 投影全部声明输出。

这使独立向量头与其他公开输出也进入参数目标。输入导数使用声明的 loss_key 目标，参数导数采用其独立记录的公共协向量目标。自定义参数目标需同时提供两端标量回调与 parameter_objective_description。另一种接口是显式 parameter_check，二者通过各自参数配置使用。

```python
import torch
from torch import nn
from equitorch.convert.base.session import ConversionSession
from equitorch.convert.base.verification import verify_module_conversion

reference = nn.Sequential(nn.Linear(2,3), nn.SiLU(), nn.Linear(3,1)).double()
target = nn.Sequential(nn.Linear(2,3), nn.SiLU(), nn.Linear(3,1)).double()
session = ConversionSession(reference, target)
with session.planning():
    session.common()
conversion = session.finish(
    source_constant=lambda name: None,
    target_constant=lambda name: None,
)
report = verify_module_conversion(
    reference, target, torch.randn(4,2,dtype=torch.float64),
    reference_forward=lambda module,x: {"features": module(x)},
    target_forward=lambda module,x: {"features": module(x)},
    outputs={"features": ()}, loss_key="features",
    conversion=conversion, energy_is_scalar=False, input_axes=(),
)
assert report.fully_verified
assert "parameter_hvp" in report.scope
```

## 各阶比较的实际预算 {#budgets}

输入精度为 FP64/complex128 时选用双精度预算，其他变量精度使用另一组默认值。

| 项目 | FP32 类变量的 atol / rtol | FP64 类变量的 atol / rtol |
|---|---|---|
| verify_pair 前向与输入梯度默认 | 1e-5 / 1e-4 | 1e-10 / 1e-8 |
| verify_pair 输入 HVP | 1e-4 / 1e-3 | 1e-8 / 1e-6 |
| parameter_gradient_check 参数梯度 | 1e-5 / 1e-4 | 1e-10 / 1e-8 |
| 参数混合导数和参数 HVP | 1e-4 / 1e-3 | 1e-8 / 1e-6 |

verify_pair 的 atol/rtol 参数覆盖前向、重建目标及输入梯度预算，输入 HVP 使用其独立固定预算。参数检查回调按 variable 精度选择上表预算。完整框架入口可在报告中追加其实际执行范围。

## 从实际可观测值取有限差分 {#finite-difference}

来源高阶观测可以由实际前向或实际一阶导数的收敛差分构造。在声明的光滑输入域中，六阶中心模板为

$$
 D_hf=\frac{45[f(h)-f(-h)]-9[f(2h)-f(-2h)]+f(3h)-f(-3h)}{60h}.
$$

finite_difference_jvp 同时沿所有声明方向移动输入。初始位移为 `step/max(1,max_k ||direction_k||_2)`，再逐次减半，使用完整输出 Frobenius 范数比较相邻结果。采样点保留各输入 requires_grad 标志，返回结果与输出形状/dtype/device 相同并分离计算图。

finite_difference_hessian 对单图 `(N,3)` 位置的各坐标分别采样实际力，形成

$$
 \mathsf H_{ab}=-\frac{\partial F_a}{\partial x_b},\qquad
 F=-\nabla E\ \Longrightarrow\ \mathsf H=\nabla^2E.
$$

结果形状为 `(1,3N,3N)`，直接保存各差分列，保留选定力样本实际返回的计算图。后续来源参数导数要求 force_function 返回具有相应有效参数连接的力样本。返回前同样要求逐次减半收敛，原始差分矩阵直接参加比较。

parameter_gradient_check 的 reference_second_order=finite_difference 对实际来源参数梯度取差分，产生混合导数与参数 HVP，目标侧使用解析 AD。reference_fd_dtype 指定该差分来源的求值精度，reference_dtype 指定来源标量目标及其一阶导数的求值精度。功能替换复用实际存储数值和共享别名，预算仍由原 variable 精度确定。

```python
import torch
from equitorch.convert.base.verification import finite_difference_jvp, finite_difference_hessian

x = torch.tensor([[.2,-.1,.3]], dtype=torch.float64, requires_grad=True)
direction = torch.ones_like(x)
jvp = finite_difference_jvp(lambda value: value.square(), (x,), (direction,))
torch.testing.assert_close(jvp, 2*x)
hessian = finite_difference_hessian(lambda value: -3*value, x)
torch.testing.assert_close(hessian, 3*torch.eye(3,dtype=torch.float64)[None])
```

## 图回调与字典副作用 {#graph-helpers}

clone_data 对 Tensor 做 detach().clone()，字典浅复制后逐值递归，list/tuple 用其类型构造递归结果，其余对象使用 deepcopy。由该函数得到的张量各自具有独立存储。

position_geometry 先使用 clone_data，再将传入 pos 放入结果并重算 edge_vectors `(E,3)`、edge_lengths `(E,1)`。有 unit_shifts 与 cell 时采用晶格坐标平移，否则消费可选笛卡尔 edge_cell_shift，方向均为第二端点减第一端点。其他字段保持复制后的数据状态，位置导数沿实际传入的 pos 连接。

canonical_graph_call 在 keys=None 时直接调用 model(values)。提供 canonical→native 字段映射时，先建立新输入字典并共享值引用，再执行模型，Mapping 输出按反向名称映射生成新字典。映射会检查重复目标名及输入别名冲突，具体模型仍按自身接口处理字段与张量。

## API {#api}

::: equitorch.convert.base.verification.TensorComparison
::: equitorch.convert.base.verification.VerificationReport
::: equitorch.convert.base.verification.VerificationError
::: equitorch.convert.base.verification.compare_tensor
::: equitorch.convert.base.verification.compare_outputs
::: equitorch.convert.base.verification.verify_pair
::: equitorch.convert.base.verification.verify_module_conversion
::: equitorch.convert.base.verification.parameter_gradient_check
::: equitorch.convert.base.verification.required_output_objective
::: equitorch.convert.base.verification.finite_difference_jvp
::: equitorch.convert.base.verification.finite_difference_hessian
::: equitorch.convert.base.verification.clone_data
::: equitorch.convert.base.verification.position_geometry
::: equitorch.convert.base.verification.canonical_graph_call
