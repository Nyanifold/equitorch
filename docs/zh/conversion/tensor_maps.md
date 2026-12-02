# 线性、张量积与固定基的坐标映射

可复用权重计划从实际来源指令、原始块序和目标公开布局建立参数函数。线性层的矩阵转置、张量积的路径列、输出副本与固定空间基各有明确坐标域，完整转换把这些局部函数连接到同一 ConversionSession。

## 原始块序、规范副本与通道 {#coordinates}

来源声明可以包含重复表示块。IrrepsOrderPlan 为每个原始 term 分配标签内副本区间，再建立规范合并布局。来源张量的 `(copy,m)` 或 `(m,copy)` 存储、实际 multiplicity 与独立 C 分别声明。

令规范基础副本为 a、通道为 c，则实际副本编号为 $aC+c$。线性计划读取实际矩阵宽度，TP 计划读取构造时的 C 和 copy_paths。参数转换据该编号连接两端，张量的实际排列由相应布局模块处理。数据与权重的两条坐标链见[表示布局](../irreps/layout.md)。

## 逐表示线性的完整矩阵 {#linear}

LinearConversionPlan 读取 e3nn 风格的 irreps_in/out、instructions 和实际权重长度。每条来源矩阵路径的权重按 `(mul_in,mul_out)` 存储，转换先转置，再放入对应标签的完整 `(actual_out,actual_in)` 矩阵。

设来源路径系数为 s_src，d_in 为该标签的实际输入副本数，目标显式通道归一化为

$$
 s_{target}=\begin{cases}d_{in}^{-1/2},&channel\_normalize=True,\\1,&otherwise,\end{cases}
 \qquad W^{path}_{target}=\frac{s_{src}}{s_{target}}(W^{path}_{source})^{\mathsf T}.
$$

路径覆盖的原始副本矩形、参数切片和比例由 LinearPath 保存。构造器核对重复路径、有限非零尺度、实际参数数量和各目标标签的输入/输出 multiplicity。零大小路径保留原始编号并跳过其权重坐标，偏置由框架入口另行映射。

input_copy_order/output_copy_order 将目标同标签副本编号映射为来源编号，分别对完整矩阵做列/行 gather。输出按目标 weight_shapes 顺序展平为 `(target.weight_numel,)`，输入必须为来源的一维权重向量。

```python
import torch
from e3nn import o3
from equitorch import Irreps, PerIrrepLinear
from equitorch.irreps.layout import TransposeIrrepsLayout
from equitorch.convert.modules.linear import LinearConversionPlan
from equitorch.convert.base.verification import compare_tensor

source = o3.Linear("2x0e+3x1o", "4x0e+2x1o", biases=False).double()
target = PerIrrepLinear(
    Irreps("2x0e+3x1o"), Irreps("4x0e+2x1o"),
    bias=False, internal_weights=False, channel_normalize=True,
).double()
plan = LinearConversionPlan(source, target)
x_source = torch.randn(5,11,dtype=torch.float64)
x = TransposeIrrepsLayout(Irreps("2x0e+3x1o")).mul_ir_to_ir_mul(x_source)
y = target(x, plan(source.weight))
expected = TransposeIrrepsLayout(Irreps("4x0e+2x1o")).mul_ir_to_ir_mul(source(x_source))
metric = compare_tensor(expected, y, representation_axes=(-1,), atol=1e-12, rtol=1e-12)
```

该示例以外部权重求值，映射保留 source.weight 的 AD 连接。目标持有内部参数时，同一 plan 可以作为 session.add 的 transform，写入相应权重键。

## 偶标量条件的双线性矩阵 {#bilinear}

ScalarBilinearConversionPlan 针对第二输入全为 O(3) 偶标量的来源 uvw 指令。来源路径形状为 `(mul_in,mul_attr,mul_out)`，目标为 `(actual_out,actual_in,actual_attr)`。转换将轴排列为 `(2,0,1)`，再写入各原始副本区间。

d_attr 为全部偶标量属性的实际副本数。目标块的显式尺度为 $(d_{in}d_{attr})^{-1/2}$ 或 1，路径参数乘以

$$
 \frac{s_{src}}{\sqrt{2l_{out}+1}\,s_{target}}.
$$

构造器核对输入、属性与输出 multiplicity、唯一非空路径和完整参数数目。output_copy_order 进一步排列输出副本。该计划生成权重向量，标量偏置与其他状态由外围会话登记。

## e3nn 独立输出路径与后继线性 {#channelwise-tp}

ChannelwiseTPConversionPlan 将来源 uvu 的路径/实际通道列映射为目标独立输出 u1u。来源每条指令的属性 term multiplicity 为一、输出 multiplicity 与该输入相同，每个目标输出副本恰有一条路径。

源路径系数和目标 Wigner-3j 尺度定义权重列变换

$$
 w'_a=\gamma_a w_{\pi(a)},\qquad
 \gamma_a=\frac{s^{path}_{source}}{s^{Wigner}_{target}}.
$$

weight_indices/weight_scales 保存 pi 和 gamma。构造期验证列索引与输出副本的双射，各 gamma 有限且非零时参数映射也可逆。实际函数直接读取来源 path_weight，零来源系数会形成零比例和零权重列。input_copy_order 的名字对应后继 Linear 的输入轴，它描述 TP 的目标输出副本到来源输出副本的排列。

权重头与后继线性使用同一坐标链。路径计划作用于末尾权重列轴，因此形如 `(I,W)` 的读出矩阵可直接调用 plan，标准 nn.Linear 的 `(W,I)` 矩阵采用 `plan(weight.T).T`，偏置 `(W,)` 直接调用。后继 LinearConversionPlan 的 input_copy_order 使用该输出副本排列。

该计划采用标准 e3nn 路径约定，固定角系数的实际状态在框架入口中按来源约定迁移或生成，再由数值验证检查。来源在FP32构造后升为FP64时，其固定CG保留原FP32舍入，构造与序列化精度构成独立数值状态。TensorProductMessage 按目标顺序直接消费路径权重，相关运行形状见[带权消息](../primitives/tensor_product.md)。

## 从分段多项式读取实际耦合 {#polynomial-tp}

PolynomialTPConversionPlan 读取一个加权双线性 SegmentedPolynomial，操作数角色为权重、第一输入、第二输入、输出。三份来源表示按实际 ir_mul 存储声明，系数模式先展平，再逐权重列重建分量耦合张量。

每列固定一个输入标签/副本、另一个输入标签/副本及一个输出标签/副本。将其实际系数 T 与 component 规范 CG 张量 G 比较

$$
 \kappa=\frac{\langle G,T\rangle}{\langle G,G\rangle},\qquad
 \|T-\kappa G\|_F\le10^{-10}+10^{-7}\|T\|_F.
$$

每个参数列的比例须有限且非零。重用同一独立路径的多个参数列、标签不一致或路径/输出共享不匹配会在计划构造时产生错误。权重列的双射和输出完整存储分别核对。

目标第一输入实际副本按 `base_copy*C+channel` 读取，uuu 的第二输入采用同一通道编号，u1u 的第二输入使用其基础副本编号。paths 可选择目标计划中的 ProductCopyPath 记录。routes 可声明有效输出副本路由及其系数，缩放分母按该路由系数读取，否则使用 path.component_scale。

weight_indices/weight_scales 用于标量权重列，output_copy_order 用于后继消费者。结构性零输出副本在完整输出存储中保持一一对应的剩余位置，消费线性的参数坐标据此排列。CG 与布局定义见[耦合计划](../irreps/coupling.md)。

## 固定空间基的组合 {#fixed-basis}

FixedBasisRotation 接收 IrrepsLayout 和固定正旋转 R，在 FP64 构造各阶表示矩阵，并组合 RepresentationAction

$$
 y^{l,p}_{amc}=\sum_nD^l_{mn}(R)x^{l,p}_{anc}.
$$

矩阵为持久缓冲区，使用标准 Module.to 迁移到特征的 dtype/device。输入可采用普通 `(...,D)` 或构造时声明的带通道 `(...,D,C)`，前导轴显式展平以批量作用，再恢复原形状。

```python
from equitorch import ChanneledIrreps
from equitorch.irreps import IrrepsLayout
from equitorch.convert.base.layout import FixedBasisRotation

layout = IrrepsLayout(ChanneledIrreps(Irreps("1x0+2x1+1x2"),2))
rotation = torch.tensor([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]],dtype=torch.float64)
forward = FixedBasisRotation(layout, rotation).double()
backward = FixedBasisRotation(layout, rotation.T).double()
x = torch.randn(2,3,layout.dim,2,dtype=torch.float64)
torch.testing.assert_close(backward(forward(x)), x, atol=1e-12, rtol=1e-12)
```

空表示的 FixedBasisRotation 构造可完成，其前向在 `reshape(-1,0)` 处产生 RuntimeError。该边界属于当前组合的展平行为。

## 接入转换与验证 {#integration}

这些计划在构造时读取固定数学元数据，调用时以传入权重生成新张量，学习权重的 AD 连接经实际置换、缩放与矩阵乘法保留。计划登记到 ConversionSession 后，参数角色、共享、覆盖和提交按[状态契约](index.md#state)核对。

来源块序与消费坐标分别声明，局部数学计划的等价性通过实际模块前向及来源参数坐标导数检查。完整方法见[数值验证](verification.md)。

## API {#api}

::: equitorch.convert.modules.linear.LinearPath
::: equitorch.convert.modules.linear.LinearConversionPlan
::: equitorch.convert.modules.linear.ScalarBilinearConversionPlan
::: equitorch.convert.modules.tensor_product.ChannelwiseTPConversionPlan
::: equitorch.convert.modules.tensor_product.PolynomialTPConversionPlan
::: equitorch.convert.base.layout.FixedBasisRotation
