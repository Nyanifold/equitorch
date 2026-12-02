# QHNet 的节点、原子对与轨道展开

QHNet 将节点方向特征逐层更新，再建立对角节点特征和有向原子对特征，通过轨道展开预测实数无自旋 Hamiltonian。节点消息复用带权 u1u，原子对组合使用通道对齐的 uuu，轨道头由外部权重 Linear 和固定 Factorize 组成。

实现对应论文 [Efficient and Equivariant Graph Networks for Predicting Quantum Hamiltonian](https://proceedings.mlr.press/v202/yu23i.html)及 [QHNet 原始实现](https://github.com/divelab/AIRS/blob/594e8bad8cd0b24a207c818e09b39ccc0aebcd4d/OpenDFT/QHNet/models/QHNet.py) 中的 QHNet 类。

## 旋转表示与预测对象 {#symmetry}

模型按 SO(3) 表示组织特征，位置的共同平移保持输出。消息分支使用自然宇称对应的角路径筛选，self/pair 分支使用全部旋转允许的路径，两者共同决定网络的 SO(3)/SE(3) 契约。来源代码对这些分支采用不同宇称标签，其实际纯旋转表示在原生实现中统一为无宇称声明。

对于 pair 的源原子 s 和目标原子 t，轨道矩阵块按

$$
 H_{t,s}\mapsto D_t(R)H_{t,s}D_s(R)^{\mathsf T}
$$

变换。原子重排诱导对应的节点、pair 及完整轨道矩阵轴置换。轨道系数基、壳层顺序与物理输出的旋转必须使用同一约定。

## 输入、消息边与完整 pair 域 {#inputs}

原始输入包含浮点 pos `(N,3)` 和正整数 atomic_numbers `(N,)`，atoms 可以提供同样的原子序数。位置和 max_radius 使用同一长度单位，输出能量单位由训练目标确定。原子序数直接索引 num_nodes 行的嵌入表，需在有效范围内，默认表有 10 行。

`prepare_edge_domain` 返回浅副本，保留位置张量及其 AD 连接，补充图域。只有整矩阵输出还需下表最后两项，可通过 `pair_matrix_indices` 生成。

| 字段 | 形状与行域 |
|---|---|
| batch、ptr | `(N,)`、`(B+1,)`，连续非空分子段 |
| edge_index | `(2,E)`，截断消息域，第一行 source、第二行 target |
| pair_index | `(2,P)`，各分子的完整有向非对角原子对 |
| pair_reverse | `(P,)`，每个有向 pair 的反向位置 |
| matrix_index | 从节点/pair 轨道块到完整矩阵的扁平 gather 索引 |
| matrix_shape | 批矩阵 `(B,O,O)` 或异长轨道数时为 None |

消息几何与方向为

$$
 v_e=r_{target(e)}-r_{source(e)},\qquad
 source=edge[0],\quad target=edge[1].
$$

pair 使用同一端点及位移定义，几何由前向中的当前位置重算。该网络入口针对非周期分子，边位移直接由位置差生成。

缺少图索引时，准备过程在 CPU 调用 torch_cluster。消息搜索使用其 max_num_neighbors 默认值，本环境为 32。pair 搜索半径为 10000，再检查完整矩阵块覆盖。需要自行控制消息邻居数量时可显式提供 edge_index，pair_index 也可预先给出，但必须覆盖所有同图非对角块并包含各反向 pair。

模型直接消费已准备的 atomic_numbers、edge_index、pair_index 和 pair_reverse，缺少时先补齐图域。`keep_blocks=True` 只消费图域，完整矩阵模式缺少 matrix_index 和 matrix_shape 时另建组装计划。完整编译前可以先准备对应输出所需的离散计划。

## 隐藏表示与逐分量匹配 {#representations}

初始节点为 `(0,C_h)`，隐藏节点和 self/pair 特征均为

$$
 \mathcal I_h=0\oplus1\oplus2\oplus3\oplus4,\qquad C_h=hidden\_size.
$$

每阶一个基础副本，基础维数 25，节点特征采用规范扁平 `(N,25*C_h)`，pair 特征为 `(P,25*C_h)`。初始嵌入是 `(N,C_h)`。构造期保持完整隐藏声明，首层实际可达消息由 sh_lmax 及路径筛选确定，FeatureLinear 将结果嵌入声明输出。

sh_lmax 只控制方向球谐的最高阶，球谐为 `(E,(sh_lmax+1)^2)`。输出投影将通道混合到 $C_b=bottle\_hidden\_size$，得到 `(N,25*C_b)` 和 `(P,25*C_b)`。输入/输出 C 由构造参数独立声明。

BlockInnerProduct 对同一表示、相应副本与相应通道计算

$$
 s_{lc}=\frac{1}{2l+1}\sum_m x^{l}_{mc}y^{l}_{mc}.
$$

权重条件仅拼接高阶内积与两端零阶特征，零阶内积的对应切片被移除。首层条件宽度为 `2*C_h`，后续节点层及 pair 层为 `6*C_h`。这些组合使用网络声明的每阶单基础副本与共享 C，标量网络宽度按该结构确定。

## 节点卷积的权重与双残差 {#convolution}

ConvNetLayer 的消息路径满足三角规则，且 $l_{in}+l_{SH}+l_{out}$ 为偶数。由端点不变量与距离编码生成路径系数

$$
 w_e=\operatorname{fc}_{radial}(R_e)\odot\operatorname{fc}_{scalar}(s_e),
 \qquad m_i=\sum_{e:target(e)=i}\operatorname{TP}_{u1u}
 (x'_{source(e)},Y_e;w_e).
$$

TensorProductMessage 处理节点读取、带权耦合和归约，球谐保持单通道。使用范数门时，$x'=L_{node}\operatorname{NormGate}(x)$，端点不变量由另一前置线性结果计算。首层关闭这一门分支。

输入与隐藏声明相同的层执行

$$
 y=L_{out}(m+x')+x,
$$

其他层执行 $y=L_{out}(m)$。双残差中的原节点与门控节点分别进入不同计算位置。FeatureLinear 对匹配表示混合通道，并以固定路由放入完整目标表示，缺少路径的块在该线性贡献中为零。

距离由 ExponentialBernsteinRadialBasis 编码，其平滑包络在 max_radius 外为零。模型使用固定 alpha=1 的配置并保存来源参数坐标，径向定义见[径向函数](../primitives/radials.md)。

## 对角节点与非对角 pair 更新 {#pairs}

从第 4 个节点消息层开始，每层用更新后的节点状态生成一次 self/pair 特征。num_gnn_layers 至少为 4，两个分支的层数均为 num_gnn_layers-3。它们以各自 previous 状态累加，末次状态进入轨道头。

SelfNetLayer 先用两个独立范数门和线性生成 u、v，再执行内部权重 uuu

$$
 f_{ii}^{new}=f_{ii}^{previous}
 +L_3\operatorname{NormGate}\!\left[\operatorname{TP}_{uuu}(u_i,v_i)+x_i\right].
$$

PairNetLayer 对完整有向原子对计算

$$
 \begin{aligned}
 w_{s,t}&=\operatorname{fc}_{radial}(R_{s,t})\odot\operatorname{fc}_{scalar}(s_{s,t}),\\
 f_{t,s}^{new}&=f_{t,s}^{previous}
 +L\operatorname{NormGate}\!\left[\operatorname{TP}_{uuu}(x'_s,x'_t;w_{s,t})\right].
 \end{aligned}
$$

首次调用没有 previous 加项。uuu 的三个通道轴完全对齐，角动量路径枚举全部旋转允许的耦合。原子对状态按 pair_index 的列序保存，接收/发送轨道轴由后续矩阵装配确定。

### QHNet 的模长门 {#norm-gate}

`IrrepsNormGate` 从原始平凡标量与高阶副本模长产生更新值

$$
 n_{ac}=\sqrt{\operatorname{ReLU}(\sum_mx_{amc}^2)},\qquad
 g=\operatorname{MLP}(x^{(0)}\oplus n^{(l>0)}).
$$

零阶输出直接取 g 的对应切片，高阶输出用其余门逐副本缩放原特征。输入须为显式 `ChanneledIrreps`，首块为平凡标量，零阶块具有平凡宇称。输入和输出均采用扁平 `(...,D*C)`，MLP 宽度为基础副本总数乘 C。不同 degree、基础副本和通道分别有门，同一副本的 m 分量共享门。

该组合以两输入 `TensorDot` 对自身缩并，再执行 ReLU 和平方根，零模长的一阶导数遵循该实际分支，该点的二阶 AD 可产生 NaN。QHNet 用它构造节点/self/pair 的不变条件与缩放，范数与门的生成保留在同一计算图中。

## 从不可约特征到轨道矩阵 {#expansion}

两端完整轨道模板均为 $3\times0+2\times1+1\times2$，维数 14。OrbitalExpansion 先以外部不变权重逐 L 混合通道与轨道对副本

$$
 z^{L,\alpha}_M=\sum_cW^L_{\alpha c}x^{L,c}_M+\delta_{L0}b_\alpha.
$$

该部分使用输出通道 C_out=1 的 PerIrrepLinear，alpha 枚举该 L 的壳层对耦合副本。两个独立标量头分别产生矩阵权重与零阶偏置，对角头读取原子嵌入，非对角头拼接目标和源原子嵌入。

随后 IrrepsFactorize 恢复轨道直积，固定布局转换产生壳层副本优先的 `(14,14)` 矩阵。耦合输出表示为

$$
 \mathcal I_z=14\times0+21\times1+15\times2+5\times3+1\times4,
 \qquad \dim\mathcal I_z=196.
$$

默认瓶颈输入为每阶 32 通道，总维数 800。各 L 共享相应的所有 m 分量矩阵，完整展开组合全部 L。来源 Wigner-3j 与通道尺度由头参数的坐标映射吸收，原生初始化采用该参数尺度。完整头消费外部权重，状态中也包含来源协议的独立辅助参数坐标。

原始轨道块由共享的 `OperatorBlockReadout(..., internal_weights=False, symmetrize="sum")`（内部组合 `onsite`/`offsite` 两路 `OrbitalExpansion`）统一展开并按求和约定对称化

$$
 H_{i,i}=A_i+A_i^{\mathsf T},\qquad
 H_{t,s}=B_{t,s}+B_{s,t}^{\mathsf T}.
$$

该求和直接定义输出尺度；`keep_blocks=False` 时已对称化的对角与非对角块直接按槽位拼装为对称整矩阵。轨道基与共享展开细节见[张量读出](../nn/tensor_readout.md#expansion)。

## 返回字典与轨道槽位 {#outputs}

| keep_blocks | 返回键 | 形状 |
|---|---|---|
| True | hamiltonian_diagonal_blocks | `(N,14,14)` |
| True | hamiltonian_non_diagonal_blocks | `(P,14,14)`，对应 pair_index 列序 |
| False | hamiltonian | `(B,O,O)`，要求批内实际轨道数相同 |

块输出总使用完整模板。完整矩阵对原子序数 1、2 选择槽位 `[0,1,3,4,5]`，即两个 s 和一个 p 壳层，其余原子选择全部 14 槽。不同实际轨道数的分子批次使用 keep_blocks=True。forward 返回只含对应物理输出的新字典，特征在局部张量中流动。

```python
import torch
from equitorch.nn.models.qhnet import QHNet
from equitorch.processing import pair_matrix_indices, prepare_edge_domain

model = QHNet(hidden_size=2, bottle_hidden_size=2,
              num_gnn_layers=4, radius_embed_dim=3)
data = {
    "pos": torch.tensor([[0., .1, 0.], [.7, -.2, .3], [.2, .8, -.3]]),
    "atomic_numbers": torch.tensor([1, 8, 1]),
}
prepared = prepare_edge_domain(
    data, cutoff=model.max_radius, shifts_key=None,
    max_num_neighbors=32, flow="target_to_source", contiguous=True,
)
prepared = prepare_edge_domain(
    prepared, edge_index_key="pair_index", shifts_key=None,
    reverse_key="pair_reverse", complete=True, require_complete=True, contiguous=True,
)
blocks = model(prepared, keep_blocks=True)
slots = [(0, 1, 3, 4, 5) if z <= 2 else tuple(range(14)) for z in prepared["atomic_numbers"].tolist()]
plan = pair_matrix_indices(
    prepared["pair_index"], prepared["ptr"], block_width=14, node_slots=slots, layout="stack"
)
index, shape = plan["gather_index"], plan["matrix_shape"]
full = model(dict(prepared, matrix_index=index, matrix_shape=shape))["hamiltonian"]
assert blocks["hamiltonian_diagonal_blocks"].shape == (3, 14, 14)
assert blocks["hamiltonian_non_diagonal_blocks"].shape == (6, 14, 14)
assert full.shape == (1, 24, 24)
```

## 来源输入、参数映射与验证 {#conversion}

`equitorch.convert.models.qhnet.convert_atomic_data` 读取来源位置、原子序数及图段，来源 edge_index/full_edge_index 分别翻转两行后进入原生消息/pair 域，再调用共享准备函数。

from_reference 根据实际来源配置构造模型，迁移 dtype/device、训练模式和参数冻结标志，再调用 convert_weights。线性指令确定块矩阵转置及尺度，TP 指令确定真实路径权重和径向头列，Expansion 计划确定轨道耦合坐标。ConversionSession 在结构和覆盖核对后提交状态。

路径与展开计划的直接调用、实际来源整网构造及参数目标回调见[轨道矩阵转换](../conversion/orbital_models.md)。

verify_conversion 默认检查物理输出、位置梯度与输入 HVP，parameter_check 可接入来源参数坐标的额外检查。参考 Expansion 在前向中依赖全局默认 dtype，来源对照需按相同构造和求值精度运行。参数映射及报告见[转换与验证](../conversion/index.md)。

## API {#api}

::: equitorch.nn.models.qhnet.QHNet
::: equitorch.nn.models.qhnet.blocks.features
::: equitorch.nn.models.qhnet.blocks.channel_product
::: equitorch.nn.models.qhnet.blocks.FeatureLinear
::: equitorch.nn.models.qhnet.blocks.BlockInnerProduct
::: equitorch.nn.models.qhnet.blocks.ConvNetLayer
::: equitorch.nn.models.qhnet.blocks.SelfNetLayer
::: equitorch.nn.models.qhnet.blocks.PairNetLayer
::: equitorch.nn.gating.IrrepsNormGate

轨道展开和准备入口见[OrbitalExpansion](../nn/tensor_readout.md#expansion)与[QHNet 图域](../data/processing.md#qhnet-matrix-plan)。
