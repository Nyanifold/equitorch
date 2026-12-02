# 标量网络与参数化组合

不变特征可使用普通标量网络生成径向权重、门、注意力或物性读出。共享组合分别声明矩阵方向、初始化、固定缩放、激活和参数共享，再连接张量积或任务输出。条件在图域、类型域与特征组间的传播见[标量条件](scalar_conditions.md)。

## 标量线性与仿射 {#linear}

`ScalarAffine` 保存普通 `nn.Linear` 方向的 `(C_out,C_in)` 权重，对 `(...,C_in)` 计算

$$
 y=\tau\phi(Wx+b)+\mathcal R(x).
$$

默认无激活时使用 Identity。`residual="none"` 的残差为零，`"add"` 要求输出等宽并加入输入，`"double"` 要求输出宽度为输入两倍并加入拼接的 `(x,x)`。`timestep=True` 注册初值为一的逐输出学习乘数 $\tau$，作用于激活之后。

`compute_dtype` 可先转换输入，参数保留构造精度，矩阵计算需满足算子类型要求。残差使用转换后的输入，`restore_input_dtype` 决定末尾是否恢复原输入类型。`matrix_execution="linear"` 使用 `F.linear`，`"matmul"` 使用乘矩阵后非原位加偏置，分别保留对应 autocast 和舍入行为。

`GroupedScalarLinear` 为显式组轴保存 `(F,C_out,C_in)` 矩阵和可选 `(F,C_out)` 偏置。输入 `(...,F,C_in)` 输出 `(...,F,C_out)`，组间独立，内部复用平凡表示的 `PerIrrepLinear`。矩阵默认均匀初始化于 $[-1/\sqrt{C_{in}},1/\sqrt{C_{in}}]$，偏置为零，可声明参数训练状态。

## 显式方差尺度的矩阵层 {#scaled}

`ScaledScalarLinear` 保存 `(C_in,C_out)` 方向的 weight，计算

$$
 y=s_o\phi(x\widetilde W+b),\qquad
 \widetilde W=s_wW\ \text{或}\ W/s_w.
$$

`scale_operation` 指定 multiply 或 divide，`output_scale` 为激活后的有限非负乘数。原始权重以标准差一的正态分布或 $U(-\sqrt3,\sqrt3)$ 初始化，偏置初始为零。

`matrix_input=False` 使用 matmul，支持任意前导轴。设为 True 时输入须为 `(N,C_in)`，使用 mm 或带偏置 addmm。宽度可为非负整数，空矩阵保留声明的输入输出维数。

固定 scale 可以是零维 Tensor 或 Python 数。Tensor 注册为持久缓冲区，要求固定且有限，保留来源构造舍入。Python 数保留自身标量精度，divide 允许无限除数。除以零仅在矩阵为空时允许，乘法尺度须有限。模块迁移转换已经保存的常量，前向使用实际参数与缩放求值。

## 标准正态矩与激活尺度 {#moments}

`standard_normal_moments` 使用独立 CPU 生成器对 $z\sim N(0,1)$ 采样，返回

$$
 m_1=\langle f(z)\rangle,\qquad m_2=\langle f(z)^2\rangle.
$$

默认样本数为一百万、seed 为零，全局 RNG 状态保持不变。激活应能处理 CPU FP64 输入。`sampled_second_moment_scale` 返回 Python 乘数 $m_2^{-1/2}$，要求其有限且为正。已知函数和 ScriptFunction 可复用构造期缓存，其他 callable 每次计算。

`NormalizedActivation` 以显式常数或声明样本数估计尺度，逐元素计算

$$
 \widehat f(x)=f(x)/c,\qquad
 c=\sqrt{m_2}\ \text{或}\sqrt{\max(m_2-m_1^2,10^{-12})}.
$$

其默认样本数为十万，`mode="second_moment"` 或 `"variance"` 分别选择二阶矩或标准差。显式 c 直接保存，调用方负责它的有效值。variance 模式只除标准差，激活均值由 $f$ 决定。常数 `_c` 为持久缓冲区，按构造精度保存，前向转换常数到输入 dtype，设备兼容性遵循实际除法操作。

内置 NormalizedSiLU、Softplus、ShiftedSoftplus、GeLU、Mish、Sigmoid 和 Tanh 类使用预计算标准正态积分常数，避免构造时采样。其参数均为上述归一化模式，输入输出形状相同。来源采用的采样常数与预计算常数按实际模型配置分别保存。

`ShiftedSoftplus` 为 $\operatorname{softplus}(x)-\log2$。`SmoothLeakyReLU` 计算

$$
 f(x)=s\left[\frac{1+\alpha}{2}x+\frac{1-\alpha}{2}x(2\sigma(x)-1)\right].
$$

`TanhLimitedSiLU` 在阈值 t 以下使用 SiLU，以上使用 $\tanh[a(x-t)]+b$。默认 a 与 b 匹配接点的导数和值，接点为 C1 连续，显式值需满足同样条件。各模块保留输入形状与声明的固定尺度。配对激活和带线性 SwiGLU 见[标量门与非线性](../primitives/activations.md#scalar)。

## 连续 MLP 与矩阵链 {#mlp}

`VarianceScalarMLP(widths,activation,...)` 组合 ScaledScalarLinear。设输入宽度和方差预算为 $d_k,v_k$，有激活的层采用

$$
 h_{k+1}=\sqrt{v_{k+1}}\widehat\phi\!\left(
 \frac{h_kW_k}{\sqrt{d_kv_k}}\right),
$$

纯线性层则采用 $h_kW_k\sqrt{v_{k+1}/(d_kv_k)}$。隐藏层预算为一，首末预算分别由 `variance_in` 与 `variance_out` 指定，末层是否激活由 `out_activation` 决定。激活使用采样二阶矩缩放，乘数距离一小于 $10^{-4}$ 时采用一。

输入输出为 `(...,C_in)`、`(...,C_out)`，参数按 `layer0` 等名称组织。宽度可为非负整数，空矩阵的线性项为零，激活可能产生非零值。零输入方差要求首矩阵为空，零输出方差要求存在末层激活。预算决定参数化尺度，实际输出统计还取决于输入分布及相关性。

`ScalarMLPFunction` 表达 NequIP 的二维标量 MLP。输入为 `(N,C_in)`，输出为 `(N,C_out)`，隐藏层按声明深度和宽度建立，末层保持线性。固定缩放为

$$
 \alpha_k=\operatorname{gain}_k/\sqrt{\operatorname{norm\_dim}_k}.
$$

前向初始化按输入宽度归一，首层 gain 为一，其余有激活声明的层为 $\sqrt2$。反向初始化按输出宽度归一，末层 gain 为一，其余有激活声明的层为 $\sqrt2$。所选 norm_dim 须为正。

`nonlinearity=None` 省略激活，`"identity"` 建立显式 Identity 并按有激活声明选择 gain，其余支持 SiLU、Mish、GeLU、shifted-softplus、Tanh、Sigmoid 和 Softplus。普通分支可声明 weight_norm、spectral_norm 或 orthogonal 参数化，保留其实际状态。

无激活、无偏置且至少两个矩阵的分支使用 `DeepLinearProduct`。它从已构造层复制有效矩阵为独立自由参数，先以 `multi_dot` 合成矩阵链，再作用于 `(N,C_in)`，固定尺度为各层 scale 与 output_scale 的乘积。

```python
import torch
from equitorch.nn import VarianceScalarMLP
from equitorch.nn.mlp import ScalarMLPFunction

variance_mlp = VarianceScalarMLP(
    [8, 16, 4], torch.nn.functional.silu,
    variance_in=0.7, variance_out=2.3,
)
nequip_mlp = ScalarMLPFunction(
    8, 4, hidden_layers_depth=2, hidden_layers_width=16, nonlinearity="silu",
)
assert variance_mlp(torch.randn(3, 8)).shape == (3, 4)
assert nequip_mlp(torch.randn(3, 8)).shape == (3, 4)
```

NequIP 的初始化和参数化由 ScalarMLPFunction 声明，MACE/GGNN 的方差网络使用 VarianceScalarMLP。它们共同消费标量矩阵与函数，来源尺度和参数坐标由具体组合保存。

## 普通前馈与条件二次乘积 {#feedforward}

`ScalarFeedForward` 对 `(...,C_in)` 依次执行隐藏 Linear、激活、Dropout 和输出 Linear，返回 `(...,C_out)`。默认激活为 SiLU，随机失活位于激活之后。该组合用于 Equiformer V3 的标量能量头。

`ScalarGatedProduct` 接收值 `(...,G,H)` 与条件 `(...,1,I)`，前导轴严格相同，条件只沿 G 广播。值先经无偏置投影分为 left/right，条件经带偏置投影与 Sigmoid，计算

$$
 y=W_2\operatorname{Dropout}\!\left[(left\odot\sigma(W_gc+b_g))\odot right\right].
$$

最终投影无偏置，输出与值同形。乘法严格按 `(left*gate)*right` 顺序，支持空 G 轴。该组合可连接 Equiformer V3 的条件网格 MLP，外部投影和重计算见[网格](../primitives/grid.md)与[执行策略](regularization.md)。

## 径向网络与共享输入批量求值 {#batch}

`radial_mlp(channels)` 构造普通 Linear → LayerNorm → SiLU 隐藏层，最后为 Linear，返回稳定数字子模块名的 Sequential。宽度为正整数，包含输入输出，前导轴保留。声明角动量或边权重展开由外层组合处理。

`batched_scalar_mlps(inputs,networks)` 为多个共享输入的网络拼接普通 Linear 首层权重，一次收缩后按各输出宽度分配，再依次调用各原 tail。输入为浮点 `(...,I)`，返回各网络输出元组，空网络序列返回空元组。

各网络须为普通 `nn.Sequential`，首层须为普通 `nn.Linear`，输入宽度相同，输出宽度与偏置可不同。网络与首层的 forward/backward hooks 被拒绝，tail 模块仍按原次序调用。分配给 tail 的张量使用独立存储，支持其原位操作。

原网络持有参数，拼接来自调用时的实际可微权重，保留共享参数身份。权重更新、迁移和重载后使用实际值。动态专家权重的系统或分段条件域由其专用组合声明。

```python
import torch
from equitorch.nn import batched_scalar_mlps
from equitorch.nn.mlp import radial_mlp

networks = [radial_mlp([4, 6, 5]), radial_mlp([4, 6, 7])]
values = batched_scalar_mlps(torch.randn(3, 4), networks)
assert [x.shape for x in values] == [(3, 5), (3, 7)]
```

## 独立推理快照与状态 {#snapshot}

`ScalarMLPSnapshot(networks)` 为同结构的非空网络序列保存独立持久缓冲区。网络须为精确的 Linear → LayerNorm → SiLU → Linear → LayerNorm → SiLU → Linear，隐藏宽度相同，线性均含偏置，LayerNorm 为末轴逐元素仿射。

快照输入为浮点 `(E,I)`，返回逐网络 `(E,O)` 元组。它保存十个权重与偏置张量，所有归一化使用第一个网络第一 LayerNorm 的 epsilon。快照前向连接输入，网络原参数更新后需重新构造快照才能改变保存值。

检查点保存各模块实际参数和固定尺度。转换需核对矩阵方向、初始化后参数化状态、激活、缩放、方差预算和快照配置，见[转换与验证](../conversion/index.md)。标量 LayerNorm 的导数规则见[归一化](normalization.md#scalar)。

## API {#api}

::: equitorch.nn.ScalarAffine
::: equitorch.nn.scalars.GroupedScalarLinear
::: equitorch.nn.ScaledScalarLinear
::: equitorch.nn.DeepLinearProduct
::: equitorch.nn.VarianceScalarMLP
::: equitorch.nn.mlp.ScalarMLPFunction
::: equitorch.nn.ScalarFeedForward
::: equitorch.nn.ScalarGatedProduct
::: equitorch.nn.batched_scalar_mlps
::: equitorch.nn.mlp.radial_mlp
::: equitorch.nn.ScalarMLPSnapshot
::: equitorch.nn.scalar_network.sampled_second_moment_scale
::: equitorch.nn.scalar_network.ShiftedSoftplus
::: equitorch.nn.scalars.SmoothLeakyReLU
::: equitorch.nn.scalars.TanhLimitedSiLU
::: equitorch.core.normalized_activation.NormalizedActivation
::: equitorch.core.normalized_activation.NormalizedSiLU
::: equitorch.core.normalized_activation.NormalizedSoftplus
::: equitorch.core.normalized_activation.NormalizedShiftedSoftplus
::: equitorch.core.normalized_activation.NormalizedGeLU
::: equitorch.core.normalized_activation.NormalizedMish
::: equitorch.core.normalized_activation.NormalizedSigmoid
::: equitorch.core.normalized_activation.NormalizedTanh
::: equitorch.core.scalar_functions
