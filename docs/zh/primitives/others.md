# 表示拆分与分组组合

同一特征张量可以连接多个不可约表示块。需要对不同阶数使用不同映射时，`SplitIrreps` 将规范块分成连续组，`Separable` 在各组上调用模块，再按声明返回分组或拼接结果。输入布局由构造器确定。

## 以规范块定义分组 {#blocks}

普通表示 `Irreps` 使用 `(...,D)`，`ChanneledIrreps(base,C)` 或等价元组声明使用 `(...,D,C)`。$D$ 包含基础副本和 $m$ 分量，独立通道 $C$ 单独保留。分量轴分别固定为末轴和倒数第二轴。

分组中的一个单位是一个规范 `(l,p)` 块，包含该块的全部基础副本和 $m$ 分量。`split_num_irreps` 中的非负整数指定各组包含多少个块。没有占位符时，组大小总和须等于规范块数。存在一个 `-1` 或 `Ellipsis` 时，其余组大小总和不得超过规范块数，占位符接收剩余块。零大小组产生形状中 $D=0$ 的空表示。

例如 `3x0e+2x1o` 有两个规范块。`[1,-1]` 将全部标量副本作为一组，全部向量副本作为另一组，分量长度分别为三和六。

$$
 \operatorname{Split}(x)=(x_{I_1},\ldots,x_{I_K}),\qquad
 I_1\mathbin{\dot\cup}\cdots\mathbin{\dot\cup}I_K=\{1,\ldots,D\}.
$$

`SplitIrreps` 返回元组，元素为输入的切片视图，保留全部前导轴及独立通道。对返回视图的原位修改会影响共享存储。构造期元数据 `output_layouts`、`irreps_out` 和 `split_sizes` 分别给出输出布局、表示与分量长度。

```python
import torch
from equitorch import ChanneledIrreps, Irreps, SplitIrreps

irreps = ChanneledIrreps(Irreps("3x0e+2x1o"), 10)
split = SplitIrreps(irreps, [1, -1])
scalars, vectors = split(torch.randn(5, 9, 10))
# scalars 为 (5,3,10)，vectors 为 (5,6,10)
```

## 对各组应用模块 {#composition}

`Separable` 接受与拆分组数相同的 `sub_modules`，其中 `None` 表示恒等映射。每个模块消费相同位置的分组张量，各组之间独立计算

$$
 y=\operatorname{concat}\bigl(f_1(x_{I_1}),\ldots,f_K(x_{I_K})\bigr).
$$

默认 `cat_after=True` 沿原声明的分量轴拼接结果。子模块可以改变分组宽度，拼接要求其余轴一致。`cat_after=False` 返回结果列表，允许各组使用不同输出形状。拼接模式要求至少一个分组，单组的分量长度可以为零。空表示配合空分组序列时，`SplitIrreps` 返回空元组，`Separable(cat_after=False)` 返回空列表，拼接模式会因 `torch.cat([])` 失败。子模块的输出表示由调用方及子模块共同声明，组合器直接连接返回值。

拆分与拼接保留群作用，各子模块仍须满足自身的等变性契约（参见[表示拆分任务编排](../nn/interactions.md#separable-orchestration)）。例如偶标量组可使用普通标量激活，高阶表示可使用[标量门](activations.md)、[逐表示线性](linears.md)或[等变归一化](normalization.md)。直接对高阶分量逐元素施加任意非线性通常不满足旋转等变性。

来源转换需要解析分组计数和存储语义，映射时需依据来源表示恢复真实分组与副本次序。规范块布局见[存储布局](../irreps/layout.md)。

## API {#api}

::: equitorch.SplitIrreps
    options:
      heading_level: 3

::: equitorch.Separable
    options:
      heading_level: 3
