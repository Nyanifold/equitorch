# 球面与坐标架网格的固定基转换

网格网络由系数布局、采样基、分析权重和标量操作共同定义。转换分别登记实际来源的合成/分析矩阵与学习参数，使函数副本、特征组、坐标架和通道按声明连接。

## 合成、分析与来源数值状态 {#matrices}

设系数为 x、网格值为 f，合成和分析矩阵分别为 S、A

$$
 f=Sx,\qquad x'=Af.
$$

map_spherical_grid 面向 Equiformer/UMA 的实际缓冲区格式。它核对 L/M、目标 normalization、projection_scale=e3nn、单函数副本以及截断回投影的缩放选项。除 UMA 预排序格式外，还核对经纬采样分辨率。

| storage | 来源合成缓冲区到目标 `(G,D)` | 来源分析缓冲区到目标 `(D,G)` |
|---|---|---|
| flattened | to_grid_mat 直接使用 | from_grid_mat 直接使用 |
| coefficient_last | to_grid_mat 的前两轴展平 | from_grid_mat 的前两轴展平后转置 |
| uma_preordered | to_grid_mat_m 的后两轴展平后转置 | from_grid_mat_m 的前两轴展平后转置 |

flattened 的次序由 source.use_m_primary 决定，coefficient_last 要求 l_major，uma_preordered 要求 m_block。来源 normalization 由所属框架的调用入口声明，实际矩阵值经 constant_buffer 转移，构造或序列化产生的舍入随其数值保存。

给定映射规范系数到来源系数的固定正交基矩阵 B 时

$$
 S_{native}=S_{source}B,\qquad A_{native}=B^{\mathsf T}A_{source}.
$$

固定基作用吸收进合成/分析矩阵。网格实际支持域与近似求积的对称性范围见[网格原语](../primitives/grid.md#quadrature)。

## SeZM 的 S² 与 SO(3) 系数空间 {#sezm}

map_sezm_grid 读取来源 projector 的 coefficient_layout。packed 对应目标 l_major，m_major 对应 m_negative，L/M 与 n_frames 逐项匹配。S² 和 SO(3) 坐标架由实际 frame_set 与目标 SO3FrameLayout 识别。

S² 分支核对等角或 Lebedev 采样、normalization=component、projection_scale=e3nn，以及 M<L 时的 rescale_truncated。SO(3) 分支核对 frame_set、目标 basis=sezm、Lebedev 精度和第三角采样数。

两端 to_grid_mat/from_grid_mat 的实际尺寸匹配后，直接登记来源合成矩阵与带求积权重的分析矩阵。convert_grid_projection 组织完整状态提交，目标采样点、Haar/求积权重及 support 按其数学计划分类。

```python
import torch
from deepmd.pt.model.descriptor.sezm_nn.projection import S2GridProjector
from equitorch import ToSphericalGrid
from equitorch.convert.modules.grid import convert_grid_projection
from equitorch.convert.base.verification import compare_tensor

source = S2GridProjector(lmax=2,mmax=1,dtype=torch.float64,grid_method="lebedev")
target = ToSphericalGrid(
    "1x0+1x1+1x2",mmax=1,grid="lebedev",grid_precision=source.lebedev_precision,
    projection_scale="e3nn",dtype=torch.float64,
)
conversion = convert_grid_projection(source,target)
x = torch.randn(3,target.coefficient_dim,2,dtype=torch.float64)
metric = compare_tensor(
    source.to_grid(x),target(x),representation_axes=(-2,),atol=1e-10,rtol=1e-8,
)
assert conversion.complete
```

该示例使用实际来源 deepmd 的 SeZM projector，导入环境需提供对应参考包。截断系数的维数由目标 coefficient_dim 声明，通道轴独立于网格点轴。

## 网格网络的运行坐标 {#runtime-layout}

来源 BaseGridNet 把输入统一为节点/系数/特征组/通道布局 ndfc。记 $N$ 为合并后的采样行数，$D$ 为球面系数数，$F$ 为特征组数，$K$ 为 n_frames，$C$ 为每个坐标架通道数。SO(3) 场的坐标架次序由两端已匹配的 frame_set 决定，末轴的 $K C$ 按 `(k,c)` 展平。

在 self 模式中，末轴依次放左操作数的整个 K*C 区块和右操作数的整个 K*C 区块。普通 cross 的 query/context 各有 K*C 通道，启用坐标架展开的 cross 在输入/输出边界各用 C 通道。令输入宽度为 W，输出宽度为 W_out，具体为

| 模式 | W | W_out |
|---|---:|---:|
| self | 2*K*C | K*C |
| cross | K*C | K*C |
| cross 且展开/收缩坐标架 | C | C |

来源布局只改变外部轴组织，目标消费 `(...,D,F,W)`，对应关系为

| 来源 layout | 来源输入 | 变为目标输入 | 目标结果恢复来源布局 |
|---|---|---|---|
| ndfc | `(N,D,F,W)` | 直接使用 | 直接使用 |
| nfdc | `(N,F,D,W)` | transpose(1,2) | transpose(1,2) |
| flat，cross 模式 | `(N,D,F*W)` | reshape(N,D,F,W) | reshape(N,D,F*W_out) |

这些转置/重塑保留已经匹配的球面与坐标架系数次序。参数转换后，完整函数的比较先按表连接两个输入，计算后再恢复输出布局，权重与运行坐标由此属于同一个网络函数。

## 二次网格网络的参数链 {#polynomial}

map_polynomial_grid 将来源 S2GridNet/SO3GridNet 连接到 PolynomialGridNetwork。来源 op_type 的 glu、mlp、branch 分别映射为目标 product、mlp、branch，mode、通道 C、特征组 F、坐标架展开、标量偏置及分支数分别核对。

投影器先通过 map_sezm_grid 登记。标量门矩阵由来源 `(2*C,F*C)` 重塑、排列为目标 `(F,C,2*C)`，偏置映射为 `(F,C)`。坐标架展开/收缩的逐阶矩阵及网格通道投影矩阵转置到目标输出在前的存储。

branch 的 router 与其他通道投影采用同一矩阵转置。来源和目标 residual_scale 同时存在时直接映射其实际参数，状态角色和完整覆盖由会话检查。

目标 self 与 cross 的输入宽度由前面的运行坐标表确定。各轴与非线性公式见[多项式网格网络](../nn/grid.md#polynomial)，下面的 cross 示例把实际来源 nfdc 输入与目标的系数优先输入显式连接。

```python
import torch
from deepmd.pt.model.descriptor.sezm_nn.grid_net import S2GridNet
from equitorch import ToSphericalGrid
from equitorch.nn.grid_network import PolynomialGridNetwork
from equitorch.convert.modules.grid import convert_polynomial_grid
from equitorch.convert.base.verification import compare_tensor

source_net = S2GridNet(
    lmax=1,mmax=1,channels=2,n_focus=2,mode="cross",op_type="glu",
    dtype=torch.float64,layout="nfdc",grid_method="lebedev",trainable=True,
).cpu()
projection = ToSphericalGrid(
    "1x0+1x1",mmax=1,grid="lebedev",
    grid_precision=source_net.projector.lebedev_precision,
    projection_scale="e3nn",dtype=torch.float64,
)
target_net = PolynomialGridNetwork(projection,channels=2,num_focus=2,mode="cross")
conversion = convert_polynomial_grid(source_net,target_net)
query = torch.randn(3,2,4,2,dtype=torch.float64)
context = torch.randn_like(query)
source_result = source_net(query,context)
target_result = target_net(query.transpose(1,2),context.transpose(1,2)).transpose(1,2)
metric = compare_tensor(
    source_result,target_result,representation_axes=(-2,),atol=1e-10,rtol=1e-8,
)
assert conversion.complete
```

此例为 K=1 的 S² 场。flat 的同一外部连接按 F/W 行主次序展开，输出使用自己的 W_out 恢复。

## 组合与独立入口 {#session}

map_spherical_grid、map_sezm_grid 和 map_polynomial_grid 供完整框架会话登记固定矩阵与参数。convert_grid_projection、convert_polynomial_grid 构造会话、检查覆盖并提交状态。

矩阵尺寸、系数标签和采样配置共同确定有效映射，学习参数经实际重塑/转置保留可微坐标。数值检查可在合成、分析及完整网络输出上分别定义 schema，具体方法见[来源坐标验证](verification.md)。

## API {#api}

::: equitorch.convert.modules.grid.map_spherical_grid
::: equitorch.convert.modules.grid.map_sezm_grid
::: equitorch.convert.modules.grid.map_polynomial_grid
::: equitorch.convert.modules.grid.convert_grid_projection
::: equitorch.convert.modules.grid.convert_polynomial_grid
