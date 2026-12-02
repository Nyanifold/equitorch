# 球面布局与特征组线性组合

在通用[逐表示线性原语](../primitives/linears.md)之上，本页模块针对单副本球面布局、截断频率或特征组轴 $F$ 声明了具体的形状契约与权重共享策略。

## 逐角阶混合球面系数通道 {#degree-channel}

`SphericalChannelLinear` 接收完整 SO(3) 球面系数 `(...,(L+1)^2,C_in)`，每阶一个基础副本，输出 `(...,(L+1)^2,C_out)`。同阶各分量共享通道矩阵，可选偏置只作用于零阶。Equiformer V2、V3 和 UMA 的线性使用这一实现。

`DegreeChannelLinear` 接收显式特征组 `(...,D,F,C_in)`，输出 `(...,D,F,C_out)`。同阶的各副本和保留分量共享通道矩阵，`num_focus=None` 时各组也共享矩阵，指定 $F$ 时各组持有独立参数。启用偏置要求恰有一个零阶副本。完整布局按 SO(3) 作用，截断布局按局部 SO(2) 作用。网格组合可将坐标架与通道合入该矩阵的末轴。

两个组合均复用 `PerIrrepLinear`。需要在同一表示标签内混合基础副本时，直接使用 [PerIrrepLinear](../primitives/linears.md#so3)。

## 特征组内的独立 SO(2) 映射 {#feature-groups}

`FocusSO2Linear` 将特征组轴保留为独立参数索引。两端均须声明通道，输入 `(...,D_in,F,C_in)` 对应输出 `(...,D_out,F,C_out)`。每个频率保存 $F$ 份矩阵，以 [SO2Linear](../primitives/o2_ops.md#linear) 的外部权重、`joint` 和 `einsum` 表达逐组计算。

各组权重按频率原语的相同尺度正态初始化。`bias_copy` 可选择一个零频输出副本，为每组和输出通道提供偏置，默认无偏置。该组合用于 SeZM 的独立特征组变换，组、头及通道的关系见[表示布局](../irreps/layout.md#feature-groups)。

## API {#api}

::: equitorch.nn.FocusSO2Linear
    options:
      heading_level: 3

::: equitorch.nn.linears.SphericalChannelLinear
    options:
      heading_level: 3

::: equitorch.nn.linears.DegreeChannelLinear
    options:
      heading_level: 3
