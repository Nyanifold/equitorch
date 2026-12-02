# 球面归一化预设与标量归一化

在通用[表示统计与等变归一化原语](../primitives/normalization.md)之上，本页定义面向特定球面布局、加权二阶矩预设与不变标量支路的归一化组合。

## 球面角动量统计 {#spherical}

`SphericalNorm(L,C,mmax=M,order=...)` 使用每阶一个副本的 `SphericalLayout`，默认 $M=L$，输入输出为 `(...,D,C)`。各前导位置独立统计，$n_l=2\min(l,M)+1$ 为第 $l$ 阶实际保留分量数。`center_scalar=True` 时仅对全局零阶沿通道减均值。

| `scope` | 标量与高阶的统计关系 |
|---|---|
| `degree` | 各 $l$ 独立归一化 |
| `higher` | 零阶使用独立标量 LayerNorm，高阶共享 RMS |
| `all` | 全部阶共享 RMS |

`higher` 要求 `center_scalar=True`。其他 scope 可关闭标量中心化。令统计范围内的阶集合为 $\mathcal L$，系数为已按配置中心化的 $\widetilde x$。component 模式的逐阶二阶矩为

$$
 v_l=\frac{1}{Cn_l}\sum_{m,c}(\widetilde x^{(l)}_{mc})^2.
$$

共享统计在 `balance_degrees=True` 时令各阶等权贡献

$$
 v=\frac{1}{|\mathcal L|}\sum_{l\in\mathcal L}v_l.
$$

关闭角动量平衡时，component 模式按全部实际保留系数求均值。`normalization="norm"` 对表示系数求和并平均通道，使用

$$
 v=\frac{1}{C}\sum_{l\in\mathcal L,m,c}(\widetilde x^{(l)}_{mc})^2.
$$

归一化输出统一写为 $\frac{\gamma\,\widetilde x}{\sqrt{v+\epsilon}}+\beta$（无偏置时省略 $\beta$）。`degree` 令 $\mathcal L$ 每次只有一个阶。`higher` 的共享范围为 $l=1,\ldots,L$，`all` 为 $l=0,\ldots,L$。截断系数的二阶矩保持绕局部轴的 SO(2) 不变性，全局 SO(3) 归一化还需完整表示及相应统计范围。

仿射缩放按角动量和通道共享，默认形状 `(L+1,C)`，`higher` 的高阶权重为 `(L,C)`。`affine_batch_shape=(F,)` 令参数为 `(F,L+1,C)`，输入对应末部布局为 `(...,F,D,C)`，各组独立统计。`higher` 的标量 LayerNorm 使用共享参数，因此要求 `affine_batch_shape=()`。

与来源模型的映射：EquiformerV2 的 **Separable Layer Normalization** 对零阶使用 LayerNorm、高阶共用尺度，对应 `layer_norm_sh → SphericalNorm(scope="higher")`；其工厂中的 `layer_norm → scope="degree"`、`rms_norm_sh → scope="all"`。eSEN、UMA 和 SeZM 也使用相应的球面预设配置。

## 任意直和的加权 RMS {#weighted}

`IrrepsRMSNorm` 消费普通或显式通道 SO(3)/O(3) 特征，允许非均匀 multiplicity 和同阶不同宇称。默认仅将合法标量的副本与通道共同中心化，奇标量和高阶系数保留原值。对每个前导位置计算

$$
 v=\sum_{j,c}a_{jc}\widetilde x_{jc}^2,\qquad
 y_{amc}=\frac{\gamma_{ac}\widetilde x_{amc}}{\sqrt{v+\epsilon}}+\mathbf1_{\text{trivial}}\beta_{ac}.
$$

默认对块 $b$ 的每个系数使用

$$
 a_{jc}=\frac{1}{(L+1)d_b\mu_bC}.
$$

同一 $l$ 的不同宇称块分别贡献，缺失阶不会改变分母 $L+1$。GGNN V2 使用这一统计约定。

`coefficient_weights` 可显式给出固定 `(D,C)` 权重，模块校验形状、有限性和非负性。保持旋转不变性要求每个副本及通道内的所有 $m$ 使用相同权重。仿射权重为 `(num_copies,C)`，偏置在 `affine and center_scalar` 时注册为 `(num_scalar_copies,C)`。

## 普通不变标量的归一化 {#scalar}

`ScalarNorm` 仅沿最后的 $C$ 个不变标量求 RMS：

$$
 y_c=\frac{\gamma_c x_c}{\sqrt{\frac{1}{C}\sum_{c'}x_{c'}^2+\epsilon}}.
$$

输入输出均为 `(...,C)`，始终持有缩放参数，无偏置。`affine_batch_shape` 可声明紧邻通道轴的独立参数轴。

`ScalarLayerNorm` 继承 `nn.LayerNorm` 的构造与参数接口，计算

$$
 \mu=\langle x\rangle,\qquad
 v=\langle(x-\mu)^2\rangle,\qquad
 y=\frac{\gamma\odot(x-\mu)}{\sqrt{v+\epsilon}}+\beta.
$$

其前向采用 `F.layer_norm`，高阶图、编译反向和 JVP 使用从当前输入重建的可微统计量规则。

## 数值执行与检查点 {#policy}

`NormalizationPolicy` 声明 `SphericalNorm` 的执行表达式及精度。

| 选项 | 行为 |
|---|---|
| `channels_first` | 在系数归约前先平均通道 |
| `fused_channels` | 固定权重含 $\frac{1}{C}$，联合归约系数与通道 |
| `inverse` | `power`、`rsqrt` 或 `reciprocal_sqrt` |
| `affine_order` | `fused` 为 $x(\mathrm{inv}\,\gamma)$，`sequential` 为 $(x\,\mathrm{inv})\gamma$ |
| `compute_dtype` | `None` 使用输入精度，`"parameter"` 跟随模块精度，或指定浮点类型 |
| `restore_input_dtype` | 仿射后恢复输入类型 |
| `disable_cpu_autocast` | 是否关闭 CPU autocast，CUDA autocast 在前向入口关闭 |
| `epsilon_tensor` | 将实际 epsilon 保存为持久标量缓冲区 |

`fused_channels` 要求 `all` scope、角动量平衡与 `component` 模式。

## API {#api}

::: equitorch.nn.SphericalNorm
::: equitorch.nn.IrrepsRMSNorm
::: equitorch.nn.ScalarNorm
::: equitorch.nn.NormalizationPolicy
::: equitorch.nn.ScalarLayerNorm
    options:
      docstring_options:
        warn_unknown_params: false
