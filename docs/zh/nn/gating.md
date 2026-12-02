# 标量函数、值门打包与逐阶门控

在核心[不变标量门与标量原语](../primitives/activations.md)之上，本页模块负责线性生成标量门、同张量值门打包，以及按球面布局切分与逐阶门控的组合。

## 线性标量激活组合 {#scalar}

`LinearSwiGLU` 和 `LinearPairProduct` 先用普通 `nn.Linear` 生成两半标量，再分别执行 `SwiGLU` 或 `PairProduct`，输入 `(...,in_features)` 对应输出 `(...,out_features)`，参数由线性层持有。

::: equitorch.nn.LinearSwiGLU
    options:
      heading_level: 3

::: equitorch.nn.LinearPairProduct
    options:
      heading_level: 3

## 值与门的输入打包 {#compositions}

`IrrepsGatedActivation` 为任意输出 irreps 组织标量激活与高阶门。每个高阶基础副本需要一个偶标量或 SO(3) 标量门，输入表示在规范平凡标量块内追加这些门，实际标量特征位于门之前。普通输入为 `(...,D_in)`，显式通道输入为 `(...,D_in,C)`，输出使用声明的 `D_out` 与相同布局。

`scalar_activations` 按宇称标签选择零阶激活，`gate_activation` 处理独立门。输出表示仍按构造器声明，奇标量激活的宇称须由调用方保证。

`GlobalGatedLinear` 将 `PerIrrepLinear` 与该激活组合，消费含标量的普通 SO(3) 特征 `(...,D)`，生成值与门后恢复同形输出。标量分支为 SiLU，门分支为 Sigmoid，该组合适用于需要一并学习值投影与门生成的普通 SO(3) 特征。

## 标量激活与逐阶门控 {#spherical}

`SphericalGate(L,M,C,order=...)` 要求每阶一个副本，接收系数 `(...,D,C)` 与独立门源 `(...,L,C)`，按以下分割连接两个分支：

- `inputs[..., :1, :]` 为全局 $l=0$ 槽，单独执行标量激活 $\phi_0$（默认 SiLU）。
- `inputs[..., 1:, :]` 为全局 $l>0$ 的全部保留系数（局部 $m=0$ 中来自 $l>0$ 的副本也在其中）。
- `scalars[..., l-1, c]` 为单独传入的第 $l$ 阶第 $c$ 通道门，经 $\phi_g$（默认 Sigmoid）后按来源阶数 $l$ 广播到该阶保留分量：

$$
 y^{(0)}=\phi_0(x^{(0)}),\qquad
 y^{(l)}_{mc}=x^{(l)}_{mc}\phi_g(g_{lc}),\quad l>0.
$$

完整 `l_major` 系数使用核心 [Gate](../primitives/activations.md#contract)，局部或截断系数使用实模式 [SO2RealGate](../primitives/o2_ops.md#gate)，最后沿系数轴拼接。注意区分这一双输入分割与 `IrrepsGatedActivation` 在同一张量的平凡表示块末尾追加门槽的打包方式。EquiformerV2 来源中的 `GateActivation` 对应这里的标量激活与逐阶门控组合（而其论文中的 Separable $S^2$ Activation 对应独立标量支路替换球面网格投影零阶槽）。

```python
import torch
from equitorch.nn import SphericalGate

activation = SphericalGate(3, 1, 8, order="m_block")
features = torch.randn(2, 10, 8)
gates = torch.randn(2, 3, 8)
assert activation(features, gates).shape == features.shape
```

`spherical_tensor_gate` 是构造上述纯门的共享工厂，声明 $L,M,C$、分量顺序和可选共享组。`include_scalar` 决定是否将全局零阶也纳入受门控特征。

## API {#api}

::: equitorch.nn.IrrepsGatedActivation
    options:
      heading_level: 3

::: equitorch.nn.gating.GlobalGatedLinear
    options:
      heading_level: 3

::: equitorch.nn.SphericalGate
    options:
      heading_level: 3

::: equitorch.nn.gating.spherical_tensor_gate
    options:
      heading_level: 3
