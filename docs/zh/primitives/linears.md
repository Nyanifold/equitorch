# 逐表示线性与标量条件映射

线性等变映射只连接同一种不可约表示，学习自由度位于副本和通道之间。SO(3)/O(3) 的实不可约表示使用共享实矩阵，SO(2) 正频实表示还允许与群作用对易的复线性结构。需要由标量属性调制映射时，可使用双线性组合直接收缩特征、属性和参数。

## SO(3)/O(3) 分块线性 {#so3}

`PerIrrepLinear` 对每个 `(l,p)` 块计算

$$
 y^{l,p}_{amc}=s_{l,p}\sum_{b,c'}W^{l,p}_{ac,bc'}x^{l,p}_{bmc'}
       +\mathbf1_{l=0,\ p\ne-1}\,b_{ac}.
$$

所有 $m$ 分量共享矩阵。输入输出可以具有不同基础 multiplicity 和通道数，输出标签须存在于输入中。O(3) 两种宇称分别连接，SO(3) 使用无宇称标签。偏置仅作用于偶标量或 SO(3) 标量，每个输出副本及通道有独立偏置。

每个权重块形状为 `(mu_out*C_out,mu_in*C_in)`。接口始终采用 `(m,copy,channel)` 展平后的 `(...,D*C)`，包括带通道表示声明。`IrrepsReshape` 可连接采用显式通道轴的模块。

`channel_normalize=False` 时 $s=1$，初始化标准差为 $\frac{1}{\sqrt{\mu_{in}C_{in}}}$。设为 `True` 时权重初始方差为一，前向显式乘 $s=\frac{1}{\sqrt{\mu_{in}C_{in}}}$。`weight_init="uniform"` 使用方差匹配的均匀分布，`normal` 使用正态分布，`zero` 置零。偏置初始为零。

构造器按 `has_parity` 检查输入输出的群声明。空表示的该属性为 `False`，因此非空 O(3) 输入配空输出会触发群声明不匹配，SO(3) 输入可配空输出。

`PerIrrepLinear` 公开 `input_layout`、`output_layout`、`weight_shapes`、`weight_offsets`、`weight_numel` 和 `bias_numel`。`forward(x, weight=None, bias=None)` 可传外部参数覆盖内部值。O(2)/SO(2) 频率线性映射 `LinearO2`（别名 `SO2Linear`）见[O(2) / SO(2) 线性、张量积与门控](o2_ops.md#linear)。

例如输入前导轴为 `(B,F)`，权重 `(B,1,W)` 在特征组间共享，`(B,F,W)` 为每组提供独立参数。数据、权重与偏置需使用可共同计算的设备和浮点精度。

权重与允许的偏置均承载平凡表示。对固定参数 $\theta$，上述块结构满足 $f(\rho_{\rm in}(g)x;\theta)=\rho_{\rm out}(g)f(x;\theta)$。外部参数若由输入生成，需同时满足 $\theta(\rho_{\rm in}(g)x)=\theta(x)$，使整个条件化映射保持这一作用律。该条件允许每个样本或特征组拥有不同的不变参数。

`matrix_execution="matmul"` 或 `"einsum"` 选择共享批次收缩表达式。SO(2) 的 `complex_execution` 进一步指定正频执行方式。

| 设置 | 正频运算 |
|---|---|
| `stacked` | 余弦、正弦输入组成两行，一次乘堆叠权重后组合结果 |
| `split` | 复线性展开为四次实矩阵乘法，实线性为两次 |
| `joint` | 将复线性组合为一个实二维块矩阵，再联合收缩 |

这些策略使用相同参数坐标，浮点归约与舍入可随表达式变化。空 SO(2) 输出保留声明的独立通道数，内部权重坐标数为零时保存空缓冲区。显式空外部权重保留其空梯度连接。

## 标量条件双线性 {#bilinear}

`PerIrrepsBilinear` 的第二输入限定为偶标量或 SO(3) 标量。它按相同 `(l,p)` 标签收缩

$$
 y^{l,p}_{mo}=s_{l,p}\sum_{i,a}W^{l,p}_{oia}x^{l,p}_{mi}u_a+b_o.
$$

其中 $u_a$ 为标量属性，偏置仅用于合法标量输出。第一输入为 `(N,D_in)`，属性为 `(N,A)` 或 `(1,A)`，第二种形状在样本间共享，输出为 `(N,D_out)`。接口使用普通扁平表示，全部实际副本直接纳入 $i,o$，独立通道轴须由调用方按所需布局合并。

权重块形状为 `(mul_out,mul_in,A)`，前向一次收缩特征、属性与参数。`channel_normalize=True` 显式乘 $s=\frac{1}{\sqrt{\mathrm{mul}_{in}A}}$，初始化方差为一。关闭时将该尺度折入初始化，前向系数为一。输出可选择部分输入标签，也可包含缺少同标签输入的块，后者双线性项为零，合法标量偏置仍按配置加入。

模块公开三端布局、`weight_shapes`、`weight_offsets`、`weight_numel` 和逐块 `normalization_scales`。`internal_weights=True` 使用内部权重。设为 `False` 时，`forward` 的 `weight` 提供共享或按样本广播的扁平权重，末轴为 `weight_numel`。内部模式直接使用模块参数，传入的 `weight` 不参与选择。无权重坐标时 `weights=None`。

标量属性 $u$ 与外部权重均在群作用下保持不变。若权重由两输入生成，需满足 $w(\rho(g)x,u)=w(x,u)$，从而使这一条件双线性组合保持输出表示的作用律。

这一组合表达标量属性条件下的全连接张量积，例如原子类型对自连接的调制。对 $A$ 个偶标量属性，其在 e3nn 中的等价数学连接通常写作 `o3.FullyConnectedTensorProduct(irreps_in, f"{A}x0e", irreps_out)`：平凡表示使输入与输出保留相同的 $(l,p)$，而 `uvw` 在输入实际副本、属性副本（宽度 $A$）及输出实际副本之间全连接；`PerIrrepsBilinear` 每块持有 $(\mu_{\mathrm{out}}, \mu_{\mathrm{in}}, A)$ 权重，来源权重与路径归一化可通过 [ScalarBilinearConversionPlan](../conversion/tensor_maps.md#linear) 对齐。需要一般表示之间的角动量耦合时，使用[带权张量积](tensor_product.md)。

## 球面布局与特征组扩展 {#degree-channel}

面向特定球面布局或特征组轴 $F$ 的逐阶共享线性组合见[球面与特征组线性](../nn/linears.md)，与通用原语的参数矩阵差异如下：

| 接口 | 归属 | 输入表示和存储 | 学习矩阵及共享 |
|---|---|---|---|
| `PerIrrepLinear` | `core` 原语 | 任意规范 SO(3)/O(3) 直和，末轴扁平为 `(...,D*C)` | 每个 $(l,p)$ 用一块 $(\mu_{\rm out}C_{\rm out})\times(\mu_{\rm in}C_{\rm in})$ 矩阵，同时混合基础副本和通道，同一 irrep 内全部 $m$ 共享。 |
| `SphericalChannelLinear` | `nn` 组合 | SO(3) 完整 $l=0,\ldots,L$，每阶 1 个基础副本，显式 `(...,(L+1)**2,C)` | 每阶一个 $C_{\rm out}\times C_{\rm in}$ 矩阵（内部为 `PerIrrepLinear` 加输入输出 reshape）。 |
| `DegreeChannelLinear` | `nn` 组合 | 声明的 `SphericalLayout`（完整或局部截断），显式 `(...,D,F,C)` | 同阶所有保留分量和基础副本复用同一通道矩阵，副本行彼此独立；可按组独立或跨组共享。 |
| `FocusSO2Linear` | `nn` 组合 | 显式通道 `SO2RealIrreps`，`(...,D,F,C)` | 每个频率为 $F$ 个特征组各持有一份矩阵，调用外部权重 `SO2Linear` 执行。 |

## 来源参数的坐标映射 {#conversion}

来源框架的块序和指令可能与规范存储不同。[LinearConversionPlan 与 ScalarBilinearConversionPlan](../conversion/tensor_maps.md#linear) 按实际来源指令、未合并块及副本区间组织参数映射。转换既需要保留模型值，也需要保持每个来源参数的独立坐标。

相同参数总数仍需核对路径系数、重复指令和副本范围。结构性零输出按缺失输入路径解释。转换计划及报告的用法见[转换与验证](../conversion/index.md)。

## API {#api}

::: equitorch.PerIrrepLinear
    options:
      heading_level: 3

::: equitorch.PerIrrepsBilinear
    options:
      heading_level: 3
