# 表示布局、来源次序与球面截断

表示类型给出群作用和副本数，布局计划进一步确定各分量在张量中的位置。构造网络时，需要区分规范块布局、独立通道重塑、来源块序映射和球面频率截断。各计划在构造期生成切片或索引，运行时模块按这些声明执行。

## 规范块与独立通道 {#canonical}

`IrrepsLayout` 为 SO(3)/O(3) 或 SO(2) 表示建立规范块列表。普通声明使用 `(...,D)`，显式 `ChanneledIrreps` 或 `(base,C)` 使用 `(...,D,C)`，包括 $C=1$。默认 `group=Irreps`，SO(2) 对象与字符串须显式使用 `group=SO2RealIrreps`。

每个 `IrrepBlock` 记录标签、基础副本数 $\mu$、分量半开区间 `[start,stop)` 和副本半开区间 `[copy_start,copy_stop)`。块内分量位置为

$$
 j=\operatorname{start}+m_{\rm index}\mu+a,
 \qquad 0\le a<\mu,\quad 0\le m_{\rm index}<d.
$$

SO(3)/O(3) 的 $m_{\rm index}$ 按 $-l,\ldots,l$ 编号，SO(2) 的正频块按余弦、正弦编号。`dim` 为 $D$，`num_copies` 为基础副本总数，`channels` 为 $C$，`flat_dim=D*C`。`component_copies` 标记每个分量所属的全局基础副本，可用于把逐副本标量广播到表示系数。

`validate(x)` 仅校验张量末轴与声明一致。前导样本轴、数据类型、设备与物理含义由消费模块声明。

`IrrepsReshape` 为 SO(3)/O(3) 系数显式展开或合并通道

$$
 x_{\rm flat}[jC+c]=x_{\rm channels}[j,c].
$$

它要求带通道声明，`to_channels` 将 `(...,D*C)` 转为 `(...,D,C)`，`to_flat` 执行逆操作。两方向校验形状，支持非均匀基础副本数、非连续输入与空前导轴。实际采用 `reshape`，可在布局允许时返回视图，也可生成重塑副本。

```python
import torch
from equitorch import ChanneledIrreps, Irreps, IrrepsReshape

reshape = IrrepsReshape(ChanneledIrreps(Irreps("2x0e+3x1o"), 4))
flat = torch.randn(2, 44)
channels = reshape.to_channels(flat)  # (2,11,4)
assert torch.equal(reshape.to_flat(channels), flat)
```

## 来源块序与块内转置 {#source-order}

`IrrepsOrderPlan` 将实际来源的有序块序列映射到规范表示。它保留非相邻重复块、零大小块和原始副本身份。直接构造时，块标签须提供 `l`、`p` 属性。字符串或 `(l,p)` 等标签可通过 `from_spec` 逐项解析，保留规范化前的顺序。

`storage="ir_mul"` 声明来源块内为 `(m,copy)`，`"mul_ir"` 为 `(copy,m)`。规范目标始终为 `(m,copy)`。数学上，两方向为

$$
 x_{\rm canonical}=Px_{\rm source},\qquad
 x_{\rm source}=P^{\mathsf T}x_{\rm canonical}.
$$

`to_canonical` 给出每个规范位置读取的来源索引，`from_canonical` 为反向索引。计划保存 Python 元数据，调用方将索引用于实际张量操作。`source_block_slices` 记录来源系数区间，`source_copy_slices` 记录来源副本区间，零大小块保留空区间。`copy_ranges` 则记录各来源块在相同 irrep 合并后的副本区间，`copy_totals` 给出每种标签的实际副本总数。

已规范化的 `Irreps` 仅保有规范块序。需要来源顺序时，应传实际来源块或未规范化字符串。

`TransposeIrrepsLayout` 处理规范块内部的 `ir_mul` 与 `mul_ir` 转置，两方向输入输出均为 `(...,D)`。它在构造时保存双向 INT64 索引和固定块元数据，前向通过块视图、转置和拼接执行。`forward` 默认为 `ir_mul_to_mul_ir`。恒等置换直接返回输入。

对于多个独立段拼接的特征，`from_segments` 分别保留各段边界，避免将不同层的同名 irrep 合并。例如多个交互层输出拼接而成的节点特征，需要各段分别转置。来源块重排和网络权重映射还须保持副本身份一致，见[转换与验证](../conversion/index.md)。

## 固定副本路由 {#routing}

选择、嵌入或相加相同 irrep 的副本可使用 `CopyRoute`、`IrrepsRoutingPlan` 和可执行模块 `IrrepsRoute`。它们用于 SO(3)/O(3)，输入输出须有相同的通道声明及通道数，且同属 SO(3) 或同属 O(3)。混用群类型会在构造时报错。

$$
 y_{jmc}=\sum_{i:(i,j)\in\mathcal R}s_{ij}x_{imc}.
$$

每条 `CopyRoute` 指定共同 irrep、块内来源副本、目标副本和有限实系数。多个路由指向同一副本时相加，无覆盖的输出为零。省略路由时依次匹配同标签的前若干副本，舍去多余输入并补零缺失输出。系数在全部 $m$ 与通道上共享，前导轴保持独立。

规划器在构造时展开来源索引、目标索引与系数。`IrrepsRoute` 在运行时读取系数并按目标归约，恒等路由直接返回输入。该组合可用于稀疏球谐阶数选择或复制基础副本，避免为固定等变映射另建可训练线性层。

## 球面系数及其 SO(2) 限制 {#spherical}

`SphericalLayout` 描述完整或截断球面系数。单一截断配置对每份角动量副本保留 $|m|\le\min(l,M)$

$$
 \mathcal J=\{(l,a,m):0\le a<\mu_l,\ |m|\le\min(l,M)\},\qquad
 D_{\rm kept}=\sum_l\mu_l[2\min(l,M)+1].
$$

`SphericalLayout(L,M,multiplicities=...)` 要求整数 $0\le M\le L$，各阶副本数为长度 $L+1$ 的非负整数序列，默认每阶一个副本。该入口生成无宇称完整来源表示。`from_irreps(irreps,M)` 接受规范 SO(3)/O(3) 来源，保留不同宇称块的来源身份。

| `order` | 系数排列 |
|---|---|
| `l_major` | 来源规范块序，块内为 `(m,copy)`，有符号 $m$ 升序 |
| `m_block` | 先零频，再各 $+m$ 余弦与 $-m$ 正弦段，各段按角动量及来源副本排列 |
| `m_negative` | 先零频，再各 $-m$、$+m$ 段 |

局部轴固定后，多个来源角动量可贡献相同 SO(2) 频率，`so2_irreps` 将这些副本组成频率直和。`SphericalCopy` 对每份 SO(2) 副本记录原 irrep、规范来源块、块内副本与绝对频率。`components` 中同一 $l$ 的副本号跨不同宇称块连续编号，`copy_sources` 保留原始宇称身份。

| 字段 | 定义 |
|---|---|
| `components` | 当前存储的 `(l,copy,signed_m)` 序列 |
| `component_order[j]` | 当前存储位置 $j$ 对应的规范 SO(2) 位置 |
| `inverse_component_order[k]` | 规范 SO(2) 位置 $k$ 对应的当前存储位置 |
| `order_multiplicities` | 每个绝对频率的副本数，包含可能的零项 |
| `order_sizes` | 每频率的分量数，正频为副本数的两倍 |
| `full_indices` | 当前每个系数在完整来源规范存储中的位置 |
| `full_dim` | 未截断的完整来源系数维数 |
| `copy_mmax` | 每份完整来源副本实际保留的最大频率 |

因此 `x_stored[j]=x_so2[component_order[j]]`，`x_so2[k]=x_stored[inverse_component_order[k]]`。从完整存储提取时使用 `full_indices`，逆嵌入向缺失位置填零。旋转逆映射的幅度缩放由 [RotationBlockPlan](../nn/edge_frames.md) 声明。

```python
from equitorch import Irreps
from equitorch.irreps import SphericalLayout

layout = SphericalLayout.from_irreps(
    Irreps("2x0e+1x1e+2x1o+1x3o"), 1, order="m_block"
)
assert layout.order_multiplicities == (6, 4)
```

## 不同副本的独立截断 {#resolutions}

`from_resolutions(lmax_list,mmax_list)` 为每个分辨率分别声明 $L$ 与 $M$。同一角动量的不同副本可以保留不同频率，计划按实际支撑域建立索引。

```python
from equitorch.irreps import SphericalLayout

layout = SphericalLayout.from_resolutions([3, 1], [2, 0])
assert layout.order_multiplicities == (6, 3, 2)
assert layout.dim == 16 and layout.full_dim == 20
assert not layout.is_full_so3
```

`resolution_components` 记录来源分辨率优先的 $l$ 主序位置，仅该构造入口提供此字段。`is_full_so3` 比较每份来源副本的完整分量是否保留，单看全局最大 $M=L$ 无法决定完整性。`so3_irreps` 还要求 `order="l_major"`，完整性或顺序条件不满足时抛出错误。

`require` 校验最高阶、最大保留频率、顺序及可选逐阶副本数，返回验证通过的计划。模型组合还可增加自身结构约束，例如要求每阶一个副本或指定各分辨率匹配。通道、特征组、注意力头和空间坐标系均由调用方另行声明。

## 特征组与注意力头 {#feature-groups}

**特征组**对应 SeZM 源码的 `focus`，组数由 `n_focus` 或 equitorch 接口的 `num_focus` 声明。消息形状 `(E,D,F,C_f)` 中，$E$ 是边数，$D$ 是表示系数轴，$F$ 是组数，$C_f$ 是每组的通道数。每个组都有完整的 $D$ 轴，群作用在每组的表示系数上，组索引和通道索引在该作用下保持原值。组数由网络声明，表示的角动量、宇称与基础副本数由 `Irreps` 声明。

例如，把 64 个通道重排成 `(F=4,C_f=16)` 会为每个通道标出所属组。分组的计算含义由接下来的算子决定。固定共享条件 $z$（例如边几何）后，逐组算子满足

$$
 y_f=T_f(x_f;z).
$$

这里 $f$ 是组编号，$x_f$ 和 $y_f$ 是该组的输入和输出。改变另一组 $x_g$（$g\ne f$），保持 $x_f$ 和 $z$ 固定，$y_f$ 保持原值。各组可以使用独立参数，也可以复用同一套参数。例如，输入输出各为 16 通道且参数独立的逐组线性保存 `(4,16,16)` 的权重，合并组与通道轴后等价于一个有四个 $16\times16$ 对角块的矩阵。逐组归一化和从本组标量生成的门也遵循同样的依赖关系。

组间竞争和邻居注意力沿不同的轴归一化。

- **组间竞争**固定一条边，沿 $F$ 个特征组做 softmax。每组一个权重，乘到该组所有表示分量和通道上。各组的分数通过 softmax 的分母影响彼此的权重，输出继续保留组轴。详见[特征组竞争](../nn/interactions.md#competition)。
- **邻居注意力**在逐组打分的配置下，将每组通道进一步划分成 $H_a$ 个头，每头宽度为 $d_a$，满足 $C_f=H_a d_a$。注意力固定组、头和接收节点，沿该节点的入边归一化。若合并组进行注意力，则先把 $FC_f$ 个通道合成一个注意力组，再划分头。详见[边注意力](../nn/interactions.md#edge-attention)。

SeZM 的组轴在局部消息分支中生成，经逐组运算和邻居聚合后，由输出线性将各组融合回节点宽度。[SeZM 水模型的实际配置与形状](../networks/dpa4.md#message-feature-groups)展示了这条路径。

张量积的基础块、副本路径与执行分组见[耦合计划](coupling.md)。

## API {#api}

::: equitorch.irreps.IrrepBlock
::: equitorch.irreps.IrrepsLayout
::: equitorch.irreps.IrrepsOrderPlan
::: equitorch.TransposeIrrepsLayout
::: equitorch.IrrepsReshape
::: equitorch.irreps.CopyRoute
::: equitorch.irreps.IrrepsRoutingPlan
::: equitorch.nn.IrrepsRoute
::: equitorch.irreps.SphericalLayout
::: equitorch.irreps.SphericalCopy
