# 表示统计与等变归一化

归一化需要先确定哪些轴共同形成统计量，再确定缩放是否在不可约表示的全部分量上共享。`EquivariantNorm` 与 `SO2RealNorm` 提供任意直和的通用块统计原语；面向单副本球面布局的 `SphericalNorm`、加权预设 `IrrepsRMSNorm` 与标量归一化见[球面归一化预设与标量归一化](../nn/normalization.md)。

## 群作用、中心化与参数 {#principle}

设特征块为 $x_{mac}$，$m$ 表示不可约表示分量，$a$ 表示基础副本，$c$ 表示通道。群作用只混合 $m$。在同一均值池内共同施加群元素 $g$ 时，沿副本、通道或样本取均值得到 $\mu'=\rho(g)\mu$，因而可以从各分量对应减去。用于除法的统计量则须为不变量，例如对完整表示分量求平方和。

通用形式为

$$
 \widetilde x=x-\mu,\qquad
 y_{mac}=\frac{\gamma_{ac}\widetilde x_{mac}}{\sqrt{v+\epsilon}}
            +\mathbf1_{\rm trivial}\beta_{ac}.
$$

缩放在同一副本的所有 $m$ 上共享。偏置只用于 O(3) 偶标量、SO(3) 标量或 SO(2) 零频。所有模块通过构造器声明统计范围，使用本次调用的数据，训练与评估均沿同一统计规则计算。

## 通用 SO(3)/O(3) 与 SO(2) 块统计 {#representation}

`EquivariantNorm` 和 `SO2RealNorm` 分别固定表示体系。它们要求非空表示，普通输入输出为 `(...,D)`，显式通道声明为 `(...,D,C)`。基础 multiplicity 可按块不同。每个规范块按 `(...,d,mu,C)` 解释。

| `kind` | 统计的样本范围 | 默认通道池化 |
|---|---|---|
| `layer_rms`、`layer` | 每个前导位置独立 | 开启 |
| `batch_rms`、`batch` | 归约 `batch_axis` 指定的前导轴 | 关闭 |

`pool_channels` 可覆盖默认值。`batch_axis` 必须为显式前导轴的非负索引，其他前导特征组轴独立保留。`center` 默认关闭，`layer` 或 `batch` 可开启，RMS 类型要求关闭。

开启中心化时，均值沿基础副本、可选通道及批模式的指定样本轴计算，保留每个表示分量。随后每块对全部表示分量及副本求平方均值，按配置再平均通道与样本，得到 $v_b$。

`kind="batch", center=True` 对池内的共同群作用保持等变性。若不同图或样本各自施加不同旋转，跨样本的非平凡表示均值通常无法按各自的旋转变换，因此需按共同作用域分池，或关闭这类跨样本中心化。逐位置的 layer 中心化在各位置内取均值。不中心化的 `batch_rms` 先缩并完整表示分量再共享二阶矩，其统计量允许各样本独立旋转。

`aggregation` 决定各块的二阶矩如何组合。设块分量数 $D_b=d_b\mu_b$，块数为 $K$，则

$$
 v_b^{\rm per\_irrep}=v_b,\qquad
 v^{\rm avg\_blocks}=\frac{1}{K}\sum_bv_b,\qquad
 v^{\rm global}=\frac{\sum_bD_bv_b}{\sum_bD_b}.
$$

后两者分别令所有块使用同一分母。块宽度不同时，等权块平均与等权系数平均产生不同统计量。分母统一使用 $\frac{1}{\sqrt{v+\epsilon}}$。

`affine_sharing="block"` 每块每通道一个缩放，`"copy"` 每基础副本每通道一个缩放。参数 `weight_shape=(K_affine,C)`；仅在 `center=True` 时生成偏置索引，此时 `bias_shape=(S,C)` 包含平凡表示的相应块或副本（`center=False` 时 `bias_shape=(0,C)`）。内部缩放仅在 `affine=True` 时注册，内部偏置还要求 `center=True` 且存在平凡表示。缩放初始为一，偏置初始为零。

`forward(x,scale=None,bias=None)` 可用外部张量覆盖内部仿射。尾部形状严格匹配公开的 `weight_shape` 和 `bias_shape`，前导轴可向已有样本或特征组轴广播，须保持输入的这些轴大小。`center=False` 时禁止传入非空外部 `bias`（会触发 `ValueError`）。

外部缩放与偏置也须承载平凡表示。若它们由输入生成，其生成器应在上述统计范围允许的群作用下输出不变系数。分量共享、平凡偏置槽及这一生成条件共同保证条件化归一化的等变性。

```python
import torch
from equitorch import ChanneledIrreps, EquivariantNorm, Irreps

norm = EquivariantNorm(
    ChanneledIrreps(Irreps("2x0e+3x1o"), 8),
    kind="layer_rms", aggregation="global", affine_sharing="copy",
)
features = torch.randn(4, 11, 8)
assert norm(features).shape == features.shape
```

## 球面预设、加权 RMS 与标量归一化 {#presets}

单副本球面布局预设 `SphericalNorm`（含 `NormalizationPolicy`）、加权 RMS 预设 `IrrepsRMSNorm` 以及不变标量归一化 `ScalarNorm`、`ScalarLayerNorm` 见[球面归一化预设与标量归一化](../nn/normalization.md)。

## 共享统计内核 {#kernels}

自定义统计组合可直接复用 `equitorch.core.normalization_kernels`。`center_components(x,axes)` 沿显式轴减均值并保留轴长，表示分量的中心化应沿副本、通道或样本轴组织，并在每个均值池内保持共同群作用。

`second_moment` 对 `(...,D,C)` 的系数轴执行 mean、sum 或 weighted，weighted 接受 `(D,1)` 权重。`pool_channels=True` 再平均通道，返回 `(...,1,1)`，关闭时为 `(...,1,C)`。`channels_first` 选择先平均通道的浮点归约顺序。

`weighted_second_moment` 接受完整 `(D,C)` 权重并直接联合求和，权重已包含声明的统计尺度。`fused_second_moment` 使用含通道归一化的 `(D,1)` 权重，将首个全局标量与其余系数分别累加，要求至少一个系数。各加权统计的旋转不变性由权重在表示分量间的共享保证。

`inverse_rms(moment,epsilon,method=...)` 计算 $\frac{1}{\sqrt{\mathrm{moment}+\epsilon}}$，默认 `rsqrt`，也支持 `power` 和 `reciprocal_sqrt`。输入与参数的数值域由调用方声明，函数保留对应实际浮点表达式。

## API {#api}

::: equitorch.EquivariantNorm
::: equitorch.core.normalization_kernels

O(2)/SO(2) 归一化原语 `NormO2`（别名 `SO2RealNorm`）见[O(2) / SO(2) 等变归一化](o2_ops.md#norm)。
