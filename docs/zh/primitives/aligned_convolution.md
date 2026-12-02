# 球谐张量积的局部 SO(2) 卷积

`AlignedSO3Convolution` 将声明的 SO(3) 球谐 `u1u` 加权张量积写成边对齐、局部同频线性映射和逆旋转。该模块适合在同一表示与路径契约下连接两种执行形式，提供逐边消息及路径权重的双向映射。

!!! note "与通用方向消息的选用边界"
    在高角阶方向消息中可优先考虑对齐执行，但须满足全部契约条件：SO(3) 无宇称声明、第二输入为同一归一化的有限非零单位边方向球谐（$l_{\max}\le 8$）、且为 `u1u` 路径。算子只输出逐边值，节点消息仍需外部显式 gather 与 scatter；若涉及任意边 irreps 特征、O(3) 宇称、其他通道模式或额外频率截断，仍应使用通用[张量积](tensor_product.md)或 [TensorProductMessage](../nn/interactions.md#messages)。

## 等价的数学作用 {#definition}

设输入、边球谐和输出表示为 $\mathcal I_x,\mathcal I_Y,\mathcal I_z$，路径集为 $\mathcal P$，逐通道加权张量积为

$$
 z_{kmc}=\sum_{(i,j,k)\in\mathcal P}w_{c,ijk}
       [x_{ic}\otimes Y_j(\widehat{\mathbf r})]_{km}.
$$

边球谐按单位方向求值，相同角动量的多个边副本使用相同球谐值。将方向对齐到局部 +Z 后，球谐只含零磁量子数，CG 耦合保持输入与输出的相同局部频率。因此可写成

$$
 z=D_{out}(R)^{-1}\mathcal K_{SO(2)}[D_{in}(R)x;u],
 \qquad R\widehat{\mathbf r}=\widehat{\mathbf z},\qquad u=Aw.
$$

$A$ 为构造期由同一 CG 路径和轴上球谐得到的固定映射。局部核采用 SO2Linear 的实零频与正频复线性，全部频率保留。数学等价性对应给定路径、球谐归一化及权重映射，实际浮点误差随矩阵精度和收缩次序变化。

## 表示、路径与输入输出 {#shapes}

构造器接受三个非空 SO(3) 表示，输入输出声明相同独立通道 C，边表示为单通道，其最高角动量须不超过 8，对应构造器使用的球谐多项式表范围。输入与输出旋转由 Wigner 计算器生成。基础 multiplicity 可按各阶不同，`paths` 与 `copy_paths` 遵循[TensorProductPlan](tensor_product.md#api) 的块与副本连接契约。

| 输入或输出 | 形状 |
|---|---|
| features | `(E,D_in,C)` |
| edge_vectors | 有限非零笛卡尔向量 `(E,3)` |
| weights | 共享 `(C,K)` 或逐边 `(E,C,K)` 局部权重 |
| 返回消息 | `(E,D_out,C)` |

即使构造时使用普通 Irreps，特征仍显式保留 C=1 的末轴。输入的边行相互对应，输出保持同一边顺序。模块直接消费张量，节点端点读取、径向网络和图归约由外层组合。

`normalization` 选择边球谐的 component、norm 或 integral 归一化，路径及耦合尺度由模块的 `TensorProductPlan` 定义。方向的长度通过单位化移除，距离依赖可进入外部权重生成器。按不变标量生成的逐边权重在旋转下保持原值。

## 两种权重坐标 {#weights}

令 P 为实际副本路径数，K 为局部线性的扁平权重数。SO(3) 权重按 `plan.copy_paths` 排列，形状为 `(...,C,P)`。SO(2) 权重按频率顺序拼接，正频每块先存实矩阵，再存虚矩阵，形状为 `(...,C,K)`。

- `to_so2_weights(w)` 计算 $u=wA^{\mathsf T}$，支持任意前导轴并保留梯度。
- `to_so3_weights(u)` 计算伪逆原像，并检查唯一性及回代值域约束。

模块公开 `weight_numel=C*P`、`local_weight_numel=K`、`weight_map`、`inverse_weight_map` 和 `has_unique_inverse`。

唯一逆要求 A 具有满列秩，局部权重还须位于 A 的值域。重复边球谐副本等声明可产生相同映射列，正向转换仍成立，反向则因缺少唯一原像而拒绝。稀疏 SO(3) 路径也会限制可表示的局部权重，任意学习的独立局部矩阵须按其实际值域判断。

反向检查使用调用方 atol/rtol，默认二者均为输入 dtype 的 `256*eps`。该阈值是权重回代的数值判定，输出及导数等价性还需按实际特征和权重规模另行验证。

```python
import torch
from equitorch import AlignedSO3Convolution, ChanneledIrreps, Irreps

features_irreps = Irreps("1x0+1x1")
edge_irreps = Irreps("1x0+1x1+1x2")
spec = ChanneledIrreps(features_irreps, 2)
conv = AlignedSO3Convolution(spec, edge_irreps, spec).double()
w = torch.randn(2, len(conv.plan.copy_paths), dtype=torch.float64)
u = conv.to_so2_weights(w)
x = torch.randn(3, features_irreps.dim, 2, dtype=torch.float64)
r = torch.randn(3, 3, dtype=torch.float64)
y = conv(x, r, u)
assert y.shape == x.shape
recovered = conv.to_so3_weights(u)
assert recovered.shape == w.shape
```

需要保留来源路径参数的训练坐标时，可在前向对原权重调用 `to_so2_weights`。将局部矩阵另建为自由 Parameter 会采用局部权重坐标，参数空间与原始路径声明的关系由映射的秩和约束决定。

## 几何与执行结构 {#execution}

前向先单位化边方向，选取与其最不平行的笛卡尔参考轴，通过叉积构造正交局部架。该确定性选择按离散图册分支执行，方向输入要求非零。

共享 RepresentationMatrix/RepresentationAction 完成全局至局部作用，固定索引将系数改为 m_block。局部 SO2Linear 将 C 作为批次轴，逐通道应用矩阵。输出中超出输入频率上限的槽填零，再恢复 l 主序并逆旋转。

模块无学习参数，权重由调用方提供。表示计算器保存其固定数值状态，路径映射与重排索引为非持久缓冲区。权重映射和伪逆在构造时用 FP64 计算，之后的模块 dtype 迁移转换已保存数值。运行前应使模块、特征、向量和权重具有兼容的设备与精度。

边方向及 source/target 的物理约定由输入数据和外部组合声明，给定方向下的换参按本页定义执行。一般局部消息网络可复用[坐标架与限制/提升](../nn/edge_frames.md)组合，图聚合则复用[分组求和](scatter.md)。

## API {#api}

::: equitorch.AlignedSO3Convolution
    options:
      heading_level: 3
