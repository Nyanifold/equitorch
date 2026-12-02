# 标量函数、表示门控与球面非线性

根据输入和非线性发生的位置选择算子。

| 输入与目标 | 入口 |
|---|---|
| 标量特征的逐元素激活，或配对通道乘积 | [标量函数](#scalar) |
| 用不变系数调制不可约表示副本，或更新其中的标量块 | [irreps 门控](#irreps-gates) |
| 在球面采样值上施加非线性，再恢复表示系数 | [球面非线性](#spherical-nonlinearity) |

## 标量函数 {#scalar}

`ScalarActivation(activation,scale=s)` 计算 $s\phi(x)$，保留输入形状。它直接消费标量张量，使用 O(3) 奇标量时，调用方还须使激活的奇偶性与所声明输出宇称一致。

`SwiGLU` 将末轴均分为 $x_A,x_B$，计算

$$
 y=[s\operatorname{SiLU}(x_A)]\odot x_B,
 \qquad\operatorname{SiLU}(u)=u\sigma(u).
$$

`PairProduct` 计算 $x_A\odot x_B$。两者要求非零秩且末轴为偶数，形状由 `(...,2C)` 变为 `(...,C)`。先由线性层生成两半的组合 `LinearSwiGLU`、`LinearPairProduct` 见[门控网络组合](../nn/gating.md#scalar)。

固定 `scale` 明确给出所需归一化常数。基于二阶矩或方差的激活归一化见[标量网络](../nn/scalar_networks.md)。

### 标量函数 API

::: equitorch.ScalarActivation
    options:
      heading_level: 4

::: equitorch.SwiGLU
    options:
      heading_level: 4

::: equitorch.PairProduct
    options:
      heading_level: 4

## 门控 irreps 函数 {#irreps-gates}

### SO(3)/O(3) 的不变标量门 {#contract}

`Gate` 要求门槽输入为最终的不变量（O(3) 偶标量或 SO(3) 标量）；奇标量特征本身可以作为被门控特征，乘偶门后保持自身宇称。若原始来源是 O(3) 奇标量 $s$，须先在外部取 $|s|$、$s^2$，或与另一奇标量 $t$ 做双线性乘积 $st$（宇称 $(-1)(-1)=+1$），再把得到的偶标量送入门槽。`Gate` 接收裸门张量，不会从数值校验宇称，调用方须在分支声明中保证门激活后的权重仍不变。

对副本 $a$、表示分量 $m$ 和通道 $c$，有

$$
 y_{amc}=x_{amc}\,\phi(g_{q(a),c}).
$$

$q(a)$ 是副本到门共享组的映射。`act_gates=None` 时 $\phi$ 为恒等函数。门本身的不变性由生成分支保证。

| 特征声明 | 特征形状 | 门形状 |
|---|---|---|
| 普通表示 | `(...,D)` | `(...,G)` |
| 显式通道表示 | `(...,D,C)` | `(...,G,C)` |
| `Gate(channel_shared=True)` | `(...,D,C)` | `(...,G,1)` |

输出与特征同形。前导轴严格相同，门轴与通道轴按表匹配。默认 $G$ 为基础副本总数，所有表示分量共享其所属副本的门。`gate_groups` 可为每个基础副本指定共享组，编号须完整覆盖连续的 $0,\ldots,G-1$。`channel_shared=True` 要求显式通道声明，将各组标量共享到全部通道。

```python
import torch
from equitorch import ChanneledIrreps, Gate, Irreps

activation = Gate(None, ChanneledIrreps(Irreps("2x0e+1x1o"), 4))
features = torch.randn(5, 5, 4)
gates = torch.randn(5, 3, 4)
result = activation(features, gates)  # (5,5,4)
```

O(2)/SO(2) 门控原语 `GateO2`（别名 `SO2RealGate`）见[O(2) / SO(2) 实门与复门](o2_ops.md#gate)。

### 值门打包与球面逐阶门控组合 {#compositions}

同张量末尾追加门槽的 `IrrepsGatedActivation`、`GlobalGatedLinear`，以及按 `(lmax, mmax, order)` 球面布局切分并路由的 `SphericalGate`、`spherical_tensor_gate` 均属于共享网络组合，见[标量激活与逐阶门控](../nn/gating.md)。

### 共享门的执行选项 {#implementation}

`Gate` 和实模式 `SO2RealGate` 的 `accumulation` 控制重复门索引的反向归约。`wide` 使用共享索引提取与 `scatter_add` 路线，`input` 在 FP16/BF16 下保留 `index_select/index_add` 的输入精度舍入，FP32/FP64 使用共享路线。共享关系与数学参数坐标由同一构造计划决定。

门索引为非持久缓冲区。径向调制、逐阶缩放、注意力头门等组合可直接生成所需形状的不变标量，并复用纯门的副本展开规则。其参数、残差位置和门生成网络由各自组合声明。

### 门控 API {#api}

::: equitorch.Gate
    options:
      heading_level: 4

## 球面非线性函数 {#spherical-nonlinearity}

在球面采样点施加点态非线性并分析回系数空间的组合 `SphericalGridActivation` 与 `GatedSphericalGridActivation` 见[网格非线性与多项式网络](../nn/grid.md#activation)；有限网格下的[求积范围、混叠和等变误差](grid.md#quadrature)见网格原语页。
