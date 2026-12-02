# 张量积、内积与带权消息

张量积把两个表示中的信息耦合到允许的输出表示。选择算子时，需要分别确定表示路径、基础副本连接和通道匹配。带权张量积在这些连接上学习系数，完整张量积为每个输入副本对保留独立输出，内积则把对应分量缩并为不变量。

## 表示路径与副本连接 {#paths}

对 SO(3)，输入 degree $l_1,l_2$ 可以耦合到 $|l_1-l_2|\le l_3\le l_1+l_2$。O(3) 还要求输出宇称为输入宇称的乘积。`TensorProductPlan` 根据这些规则建立路径、输出副本及固定布局。

`paths=[(i,j,k), ...]` 选择基础表示块，`copy_paths=[(I,J,K), ...]` 选择规范全局副本。两者分别表达各自表示序列从零开始的规范块号连接与全局副本号连接。以下表为例：

| 端点 | 表示 | 指定块及其规范全局副本编号 |
|---|---|---|
| 第一输入 | `2x0e+3x1o` | 块 `1` 是 `3x1o`，全局副本为 `2, 3, 4` |
| 第二输入 | `0e+1o` | 块 `1` 是 `1o`，全局副本为 `1` |
| 输出 | `0e+2x1o+2e` | 块 `2` 是 `2e`，全局副本为 `3` |

`paths=[(1,1,2)]` 保留 $1o\otimes 1o\to 2e$ 这一个块三元组，默认展开为 `(2,1,3)`、`(3,1,3)`、`(4,1,3)` 三条副本路径；`copy_paths=[(3,1,3)]` 则只取其中间一条连接。`weight_paths` 给出实际参数列的顺序，带权算子的 `weight_numel` 是包括通道的总参数数，生成外部权重时应以 `weight_paths` 的副本列顺序为准。

设 $\alpha$ 标识一条副本路径，$c$ 为独立通道，带权 uuu 耦合为

$$
y^{l_3,K}_{n,m_3,c}=
\sum_{\alpha:(I,J,K)} w_{n,c,\alpha}
\sum_{m_1,m_2} C^{\alpha}_{m_1m_2m_3}
 x^{l_1,I}_{n,m_1,c}z^{l_2,J}_{n,m_2,c}.
$$

固定系数 $C^\alpha$ 包含 CG 分量归一化与逐输出副本的入路径归一化。不同 degree 的基础 multiplicity 可以不同，独立通道的角色由模式统一声明。

CG 映射满足交织关系 $C^\alpha(\rho_1(g)\otimes\rho_2(g))=\rho_3(g)C^\alpha$。当两输入共同变换、路径权重保持不变时，逐路径加权和因此满足

$$
 \operatorname{TP}(\rho_1(g)x,\rho_2(g)z;w)
 =\rho_3(g)\operatorname{TP}(x,z;w).
$$

外部权重的每个坐标承载平凡表示，O(3) 下为偶标量，SO(3) 或 SO(2) 下为不变标量。若权重由输入生成，还须满足 $w(\rho_1(g)x,\rho_2(g)z)=w(x,z)$。逐样本或逐通道使用不同权重与这一要求相容。

## 通道模式和形状 {#channel-modes}

`ChanneledIrreps` 把基础 multiplicity 与独立 C 轴分开。SO(3)/O(3) 张量积第一输入始终保留显式 C 轴，两输入共用首维 N。

| 模式 | 第一输入 | 第二输入 | 通道作用 |
|---|---|---|---|
| `uuu` | `(N,D1,C)` | `(N,D2,C)` | 三端通道逐一对应 |
| `u1u` | `(N,D1,C)` | `(N,D2)` 或 `(N,D2,1)` | 第二输入单通道，由全部 C 共享 |
| `uu1` | `(N,D1,C)` | `(N,D2,C)` | 两输入通道对应并归约为单输出通道 |

u1u 的第二输入形状由普通或显式单通道声明决定。uuu/u1u 输出为 `(N,D3,C)`，uu1 输出按普通或带通道声明采用 `(N,D3)` 或 `(N,D3,1)`。各 D 是相应基础 irreps 的维数，包含基础 multiplicity。

通道逐一对应与基础副本的连接独立。默认带权连接枚举合法块间的副本笛卡尔积，自定义 `copy_paths` 可以表达三端对齐、两个副本轴组合与第三轴对应等关系。这样既能保留所需耦合，也能按参数列准确组织权重。

!!! note "与 e3nn instruction 的对应"
    将 equitorch 某个基础副本在 e3nn 侧展开为一个 multiplicity 等于独立通道数 $C$ 的重复块时，对应关系如下（注意“轴长度为 1”与“索引等于 1”的区别）：

    | equitorch 模式 | e3nn 连接模式及约束 | 同一条具体副本连接的参数形状 |
    |---|---|---|
    | `uuu` | `uuu`，三端 multiplicity 轴按通道逐一对应 | `(C,)` |
    | `u1u` | `uvu`，第二输入的 multiplicity 轴 $v$ 长度为 `1` | `(C, 1)` |
    | `uu1` | `uuw`，输出 multiplicity 轴 $w$ 长度为 `1`，输入共同通道被归约 | `(C, 1)` |

    该对应仅描述通道连接语义，不决定路径归一化、路径排序或扁平权重存储次序。

## 带权和完整张量积 {#weighted-and-full}

`TensorProduct` 显式声明输出表示。内部参数形状为 `(C,P)`，也可以在前向提供共享 `(C,P)` 或逐样本 `(N,C,P)` 权重。`internal_weights=False` 声明外部权重。路径数 P 来自实际副本连接，独立于输入行数 N。

```python
import torch
from equitorch.irreps import Irreps, ChanneledIrreps
from equitorch.core import TensorProduct

spec = ChanneledIrreps(Irreps("1x0+1x1"), 4)
product = TensorProduct(spec, spec, spec, mode="uuu")
x = torch.randn(2,4,4)
z = torch.randn(2,4,4)
y = product(x,z)
assert y.shape == (2,4,4)
```

`FullTensorProduct` 根据每个输入副本对生成完整耦合输出，通过 `irreps_out_filter` 选择保留的表示。输出的不同副本保留独立坐标，随后可使用逐表示线性进行混合。uuu 和 u1u 保留 C，uu1 对共同通道归约并采用相应的 $\frac{1}{\sqrt C}$ 归一化。

当下游只消费指定输出副本且权重需要参与该耦合时，直接用带权路径表达相应映射。完整张量积适合保留独立乘积信息，再由后续运算选择或混合。参数空间和输出副本含义随这两个构造分别确定。O(2)/SO(2) 频率与宇称耦合 `TensorProductO2`、`FullTensorProductO2` 见[O(2) / SO(2) 张量积](o2_ops.md#tensor-product)。

## 对应副本的内积 {#inner-products}

`TensorDot(x,z)` 接收相同表示和存储声明的两个输入，分别缩并对应副本、对应通道中的表示分量。

$$
d_{a,c}(x,z)=\sum_mx_{a,m,c}z_{a,m,c}.
$$

输出是每个副本、每个通道的不变量。普通布局输出 `(...,K)`，带通道布局输出 `(...,K,C)`，K 为输入基础副本总数。前导轴按 PyTorch 规则广播。需要交叉副本或交叉通道 Gram 信息时，应按目标配对关系组织输入。

`TensorNorm(x)` 是归一化平方缩并，其定义为

$$
n_{a,c}(x)=\frac{\sum_mx_{a,m,c}^2}{\sqrt{2l_a+1}}.
$$

模长门的开方和零模长导数约定由相应组合声明，归一化平方缩并可直接作为不变量消费。

## 从双线性映射到消息 {#messages}

将发送节点读取、带权 `u1u` 耦合与接收端归约组合到图域时，使用共享组合 [TensorProductMessage](../nn/interactions.md#messages)。

对于满足 SO(3) 无宇称声明、单通道边方向球谐的 `u1u` 路径且最高角动量 $l_{\max}\le 8$ 的高阶方向消息，可优先考虑使用等价的局部 SO(2) 对齐执行算子 [AlignedSO3Convolution](aligned_convolution.md)。

同一环境的对称幂与高阶缩并见[对称缩并](irreps_product.md)，跨消息层保存的局部 pair 特征的表示作用见[局部坐标架](../nn/edge_frames.md)。

## 路径执行和参数坐标 {#execution}

路径计划在构造期确定连接及参数列。实现根据实际连接选择分组分段多项式或通用后端，数学计划与设备执行对象分别持有。结构化的笛卡尔积、对齐和两轴积关系可以批量执行，稀疏连接保持其声明路径。

`EQT_WEIGHTED_TP_GROUPING` 在构造时读取，缺省为开启，接受 `1/0`、`true/false`、`on/off`。切换执行分组后，参数列与归一化继续由同一计划定义。设备与精度迁移、深拷贝和执行策略按共享执行生命周期处理，参数梯度验证使用实际参数坐标。

## API {#api}

::: equitorch.core.TensorProduct

::: equitorch.core.FullTensorProduct

::: equitorch.core.TensorDot

::: equitorch.core.TensorNorm

路径构造、记录及执行分组的完整接口见[耦合计划](../irreps/coupling.md)。
