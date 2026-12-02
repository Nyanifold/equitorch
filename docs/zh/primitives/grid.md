# 网格投影与函数空间非线性

函数空间表示可将不可约系数合成为采样场，在采样域计算，再分析回系数。固定投影层负责基、采样与积分权重，网络组合负责通道映射、标量条件和乘积。选择时先确定函数域为圆、球面或 SO(3)，再声明副本、坐标架和通道的独立含义。

## 合成与分析的共同接口 {#projection}

`GridProjection(A,B)` 保存合成矩阵 $A\in\mathbb R^{G\times J}$ 与分析矩阵 $B\in\mathbb R^{J\times G}$。对单函数副本，设基函数为 $\phi_j$、采样点为 $\omega_g$、数值求积权重为 $q_g$，$\phi_j^*$ 为相对于所用球面测度的对偶基（实基中不需要复共轭），则

$$
 A_{gj}=\phi_j(\omega_g),\quad
 f_g=\sum_j A_{gj}x_j,\quad
 B_{jg}=q_g\,\phi_j^*(\omega_g),\quad
 x'_j=\sum_g B_{jg}\operatorname{act}(f_g).
$$

在归一化测度 $\frac{d\Omega}{4\pi}$ 下，完整 `component` 基的对偶与原基相同；合成矩阵每列为一个基函数的采样值，分析矩阵每行对应一个输出系数的加权内积。`to_grid` 将 `(...,J,C)` 映射为 `(...,G,C)`，`from_grid` 执行反向形状映射，前导轴和通道独立保留。矩阵作为持久缓冲区保存，构造器校验形状和有限性。`grid_shape` 指定采样轴的分解，维数乘积须为 $G$，可选 `layout.dim` 须为 $J$。

输入、矩阵须采用可共同收缩的设备和浮点精度。通用矩阵层直接执行提供的线性映射，$BA$ 的恢复性质由具体基、e3nn 尺度、截断补偿与求积确定。若已有采样域上的球面标量信号 $f_g$ 且只需在同一采样域更新值，可直接使用 `torch.nn.functional.silu(f)` 等逐点标量激活（作用于每个采样点上的标量通道，与直接对高阶表示分量逐元素激活不同），需要回到有限阶系数时再做分析。

## 球面函数的系数与副本 {#spherical-layout}

`SphericalGridLayout` 接受非空、无宇称的 SO(3) 基础表示，允许缺少阶数及不同 multiplicity。最高阶为 $L$，每阶副本数为 $\mu_l$，令 $P=\max_l\mu_l$，则每个副本索引对应一个球面函数，缺少的阶数或副本槽为零。

系数遵循 `SphericalLayout` 的 `l_major`、`m_block` 或 `m_negative` 次序。`mmax=M` 保留 $|m|\le\min(l,M)$，系数宽度为

$$
 J=\sum_l\mu_l[2\min(l,M)+1].
$$

例如 `3x0+2x1+1x2` 的完整系数宽度为 14，对应三个独立函数。网格场将 `(point,function_copy)` 展平为一轴，形状为 `(...,G_s*P,C)`。独立通道 $C$ 与函数副本分别声明。

## S² 采样、实基与归一化 {#spherical}

`ToSphericalGrid` 与 `FromSphericalGrid` 在构造期生成同一类矩阵对，`forward` 分别调用合成和分析。两个模块均保留 `to_grid` 与 `from_grid` 方法。S² 构造入口接受 SO(3) 字符串或 `Irreps`，通道轴由实际输入单独提供。

采样点 `points` 使用物理 xyz 顺序，极角 $\theta$ 从 $+Z$ 起算，方位角 $\phi$ 从 $+X$ 向 $+Y$ 增长

$$
 (x,y,z)=(\sin\theta\cos\phi,\sin\theta\sin\phi,\cos\theta).
$$

`projection_scale="harmonic"` 时，未截断单副本的合成列等于原生实球谐在这些点的取值。`normalization` 使用 [component、norm 或 integral](spherical_harmonics.md#definition)。分析按相应对偶尺度和归一化求积权重生成。

`projection_scale="e3nn"` 使用其网格方差尺度，相对于相同 normalization 的 harmonic 合成列，逐阶乘以下系数，分析使用倒数尺度。

| `normalization` | 相对 harmonic 的合成尺度 |
|---|---|
| `component` | $[(L+1)(2l+1)]^{-\frac{1}{2}}$ |
| `norm` | $\sqrt{\frac{2l+1}{L+1}}$ |
| `integral` | $1$ |

`rescale_truncated=True` 为默认值，对 $l>M$ 的合成列及分析行同时乘

$$
 s_l=\sqrt{\frac{2l+1}{2M+1}}.
$$

因此即使求积精确，线性往返在该阶也带 $s_l^2$，与未缩放坐标的恒等恢复分别定义。设为 `False` 可采用未附加该尺度的截断投影。

### Lebedev 与等角采样

`grid="lebedev"` 的 `grid_precision` 为内置规则的代数精度。默认选取至少达到 $3L$ 的最小规则，规则最高精度为 131。`quadrature_weights` 满足和为一，球面积分为 $4\pi\sum_gw_gf_g$。规则数据来源为 deepmd-kit 的 Lebedev 数据，许可与来源记录随内置数据保存。

`grid="equiangular"` 按 `(theta_index,phi_index)` 展平，极角取区间中点，方位角均匀采样。默认纬向分辨率为 $2(L+1)\,\mathrm{grid\_scale}$。经向默认在 $L=0$ 时为 3，截断 $M<L$ 时为 $2M+1$，完整时为 $2L+3$，再乘同一正整数倍数。`grid_precision=(lat,lon)` 显式覆盖两轴，单个整数同时覆盖两轴。

矩阵在 CPU FP64 中构造后转换为 `dtype`，省略时使用默认浮点类型。球面构造依赖 e3nn，来源采样坐标经固定循环置换解释为上述物理坐标。矩阵、采样点和求积权重均作为实际状态保存。

```python
import torch
from equitorch import ToSphericalGrid

projection = ToSphericalGrid(
    "1x0+1x1+1x2", grid="lebedev", grid_precision=7,
    rescale_truncated=False,
)
x = torch.randn(4, 9, 8)
field = projection(x)  # (4,26,8)
recovered = projection.from_grid(field)  # (4,9,8)
```

## SO(3) 坐标架与 Haar 网格 {#so3}

`SO3FrameLayout` 在球面系数 $(l,a,m)$ 后添加右侧坐标架索引 $k$。`kmax=K_{max}` 定义顺序 $0,-1,+1,-2,+2,\ldots$，坐标架数为 $K=2K_{max}+1$。规则存储包含每个球面系数的全部 $K$ 个槽，`support` 标记 $|k|\le l$ 的有效槽，系数宽度为 $J_{SO3}=J_{S2}K$。

`SO3GridProjection` 以 Lebedev 方向与均匀第三角生成 `sample_quaternions`，`basis="equitorch"` 使用

$$
 f_{gac}=\sum_{l,m,k}D^l_{km}(R_g)x^l_{makc},\qquad
 x^{l,a,\prime}_{mkc}=(2l+1)\sum_gw_gD^l_{km}(R_g)f_{gac}.
$$

$R_g$ 是采样四元数的全局至局部主动旋转，$w_g$ 为归一化 Haar 求积权重。第三角采样数 `gamma_samples` 默认在 $K_{max}=0$ 时为一，其余为 $3K_{max}+1$。球面代数精度默认至少为 $3L$。

输入为 `(...,J_SO3,C)`，输出为 `(...,G_SO3*P,C)`。`frame_support` 的无效系数列及分析行保持零，因此无效槽输入不贡献采样场，分析返回相同规则存储中的零槽。

`basis="sezm"` 采用来源的固定实基约定，在构造期改变 Wigner 求值参数并合入矩阵。`sample_quaternions` 保存物理采样架，`haar_weights` 保存每个 SO(3) 点的权重，`grid_shape=(sphere_points,gamma_samples,P)` 记录采样分解。坐标架索引与函数副本、特征组和通道分别定义。

## 网络组合扩展 {#compositions}

连接特征组/坐标架通道投影的 `FocusFrameProjection`、带独立标量分支的 `SphericalGridActivation`、`GatedSphericalGridActivation` 以及二次多项式网络 `PolynomialGridNetwork` 属于共享网络组合，见[网格非线性与多项式网络](../nn/grid.md)。

## 求积与对称性边界 {#quadrature}

线性恢复要求求积覆盖合成和分析基的乘积。若两个输入均截止 $L$，将二次乘积分析回最高 $L$ 时，球面被积多项式的最高阶可达 $3L$，因此需覆盖这一代数精度。SO(3) 还需第三角采样覆盖相应频率。

截断 $m$ 的空间对绕固定轴的 SO(2) 旋转封闭，完整 SO(3) 旋转还需要完整各阶分量。有限网格上的 SiLU 等非多项式含超出固定带宽的内容，分析具有求积与混叠误差。线性恢复和来源数值对齐各自验证对应契约。

来源转换将实际投影矩阵和网络参数映射到相同布局与求积声明，包含固定基、归一化、参数转置及冻结状态。具体入口见[转换与验证](../conversion/index.md)。

## 圆上的角度编码 {#fourier}

`FourierBasis(M,with_one=True)` 对角度 `(...)` 生成 `(...,1+2*M)`

$$
 (1,\sqrt2\cos\phi,\sqrt2\sin\phi,\ldots,\sqrt2\cos M\phi,\sqrt2\sin M\phi).
$$

`ZRotation` 对相同频率输出零频块及各正频旋转的行优先拼接，每块为 $[\cos m\phi,-\sin m\phi,\sin m\phi,\cos m\phi]$，末轴长度为 $1+4M$。`with_one=False` 去掉零频项或块。$M$ 须为非负整数，空频率集合保留末轴长度零。

## 原始规则数组 {#rule-data}

`load_lebedev_rule(precision)` 直接从内置 NPZ 读取原始规则，返回 NumPy 点数组 `(G_s,3)` 和权重 `(G_s,)`，权重和为一。键按 precision 转为整数后以三位数格式构造，指定规则须存在。投影构造器另行验证合法整数精度，并执行相应基与坐标处理。

## API {#api}

::: equitorch.GridProjection
::: equitorch.ToSphericalGrid
::: equitorch.FromSphericalGrid
::: equitorch.SO3GridProjection
::: equitorch.irreps.grid.SphericalGridLayout
::: equitorch.irreps.grid.SO3FrameLayout
::: equitorch.FourierBasis
::: equitorch.ZRotation

::: equitorch.core.spherical_grid.load_lebedev_rule
