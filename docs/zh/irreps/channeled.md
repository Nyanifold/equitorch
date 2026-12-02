# 基础副本与独立通道

等变表示中的同阶副本可以按操作需要分解为基础副本与独立通道。`ChanneledIrreps` 将基础表示与正整数通道数 $C$ 配对，使张量积的通道连接、逐副本参数和存储布局都能在构造时确定。它同时适用于 SO(3)/O(3) 和 SO(2) 实表示。

## 数学分解与存储 {#definition}

设基础表示为 $\mathcal I=\bigoplus_a\mu_aV_a$，$d_a=\dim V_a$，则带通道空间为

$$
 V=\left(\bigoplus_a V_a\otimes\mathbb R^{\mu_a}\right)\otimes\mathbb R^C,
 \qquad \dim V=C\sum_a\mu_ad_a.
$$

SO(3)/O(3) 的 $d_a=2l_a+1$，SO(2) 的零频维数为一，正频维数为二。群作用在 $V_a$ 上，基础副本 $\mu_a$ 和通道 $C$ 均保持不变。不同阶数可以拥有不同基础副本数。

规范显式通道存储为 `(...,D,C)`，$D=\sum_a\mu_ad_a$，各块的概念视图为 `(...,d_a,mu_a,C)`。普通表示通常采用 `(...,D)`。即使 $C=1$，显式通道声明仍保留通道轴。具体模块的接口还可声明扁平存储，例如 `PerIrrepLinear` 消费 `(...,D*C)`，使用前应核对该模块的形状契约。

将基础副本与通道明确分开，还能指定逐通道张量积的 `uuu`、`u1u` 或 `uu1` 连接。线性映射可按其定义混合副本与通道，这一数学分解并不要求所有算子逐通道独立。

## 构造与表示体系 {#construction}

容器接受已有表示对象，或在构造时将字符串、整数上限或块集合解析为具体表示。第三个参数 `group` 接受 `"O2"`、`"SO2"`、`"O3"`、`"SO3"` 或对应的表示类（`Irreps`、`IrrepsO2`）。省略时，已有对象沿用自身体系，带 `"o2:"` / `"so2:"` 前缀的字符串自动由 `IrrepsO2` 解析，其他输入按 `Irreps` 解析。显式声明与已有对象的类型不一致时抛出类型错误。

```python
from equitorch import ChanneledIrreps, Irreps, IrrepsO2

spec = ChanneledIrreps("2x0+3x1+2x2", 64, "SO2")
base, channels = spec
assert base == IrrepsO2("2x0+3x1+2x2")
# D = 2 + 3*2 + 2*2 = 12，显式通道布局为 (...,12,64)

o2 = ChanneledIrreps("o2:2x0e+1x0o+3x1", 64)  # 前缀自动推断为 O(2)
so3 = ChanneledIrreps(3, 64, "SO3")  # 基础表示为 0+1+2+3
o3 = ChanneledIrreps(Irreps.spherical(3), 64, "O3")  # 基础表示为 0e+1o+2e+3o
```

对象验证 $C$ 为正整数，可解包为 `(irreps,num_channels)`，支持复制、pickle 和带通道校验的 `_replace`。`channeled_coerce` 也接受二元组 `(表示声明, 通道数)`，并按其 `group` 参数解析。

相同字符串在不同群下可以有不同维数。`IrrepsLayout` 按声明校验输入末轴。布局构造器默认 `group=Irreps`，SO(2) 布局使用 `group=SO2RealIrreps`。

## 从实际 multiplicity 声明通道 {#actual}

`ChanneledIrreps.from_actual(actual,C)` 将每块实际副本数 $\nu_a$ 分解为 $\mu_aC$。给定的 $C$ 必须整除每个实际副本数，返回基础副本数 $\mu_a=\nu_a/C$ 的同体系表示。

```python
from equitorch import ChanneledIrreps, Irreps

spec = ChanneledIrreps.from_actual(Irreps("6x0e+3x1o"), 3)
# base 为 2x0e+1x1o，C=3
```

该方法接受规范 SO(3)/O(3) 或 SO(2) 表示对象，字符串按 SO(3)/O(3) 解析。空表示也可与合法的 $C$ 配对。方法只构造元数据，张量重排及来源副本顺序由[存储布局计划](layout.md)完成。

## API {#api}

::: equitorch.ChanneledIrreps
    options:
      docstring_options:
        warn_unknown_params: false

::: equitorch.channeled_coerce
