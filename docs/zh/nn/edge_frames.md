# 边方向与局部坐标架

边对齐网络把全局 SO(3) 特征旋转到以边为轴的局部坐标系，在局部执行 SO(2) 运算，再将结果旋回全局。这个过程同时涉及有向图、欧氏几何、表示系数和存储布局。构造网络时应分别声明这些对象，随后通过共享模块连接它们。

## 从有向图得到几何 {#directed-geometry}

规范边索引为 `edge_index=[src,dst]`，消息从发送节点读取，按接收节点聚合。周期边的位移定义为

$$
\mathbf r_e=\mathbf r_{t(e)}-\mathbf r_{s(e)}
+\mathbf n_e^{\mathsf T}\mathbf A_{b(e)}.
$$

其中 $s(e)$、$t(e)$ 是发送与接收节点，$b(e)$ 是边所属图，$\mathbf n_e$ 是整数平移系数，$\mathbf A_b$ 是该图的行向量晶胞矩阵。

实现中晶格向量按 `cell` 的行存储，`unit_shifts` 是与该有向边绑定的整数系数。因此实际张量表达式为 `unit_shifts @ cell`。批图根据边所属图选择晶胞。交换端点时，整数平移也取负，以描述同一个周期镜像对。

`edge_displacements` 负责位置差和周期位移，返回 `(E,3)` 欧氏向量，并保留位置与晶胞的自动微分连接。邻居搜索与浮点几何分开，固定图前向可以反复更新位置和晶胞。图字段及准备接口见[图处理](../data/processing.md)。

```python
from equitorch.processing import edge_displacements

vectors = edge_displacements(
    data["pos"], data["edge_index"],
    unit_shifts=data["unit_shifts"],
    cell=data["cell"], batch=data["batch"],
)
```

## 坐标架与表示矩阵 {#frame-contract}

`EdgeFrame` 接收欧氏边向量和构造期持有的 `WignerD` 计算器，返回全局至局部的表示矩阵及逆向矩阵。规范局部坐标的 Z 轴沿边方向。绕该轴的横向朝向由基础参考架与附加 roll 共同确定。同一坐标架上的输入应共享同一份旋转矩阵。

设 $L$ 为最高 degree，$M$ 为最高保留绝对磁量子数。在 canonical 基中，$R_e$ 是主动全局至局部旋转，理想对齐满足 $R_e\hat{\mathbf r}_e=\mathbf e_z$。正则化与掩码策略使用其各自定义的方向。设 $D_e=\bigoplus_lD^l(R_e)$，$P_M$ 选择 $|m|\le M$ 的局部分量，$S_M$ 是保留分量上的分块缩放，则

$$
x_{e,\mathrm{local}}=P_MD_e x_{e,\mathrm{global}},\qquad
x_{e,\mathrm{global}}'=D_e^{\mathsf T}P_M^{\mathsf T}S_Mx_{e,\mathrm{local}}'.
$$

$M=L$ 时 $S_M=I$，两步组合为完整旋转及其逆。$M<L$ 且关闭逆向缩放时，组合为正交投影。启用 `inverse_rescale` 时，$S_M$ 在 $l>M$ 的保留分量上取 $\sqrt{(2l+1)/(2M+1)}$，其余分量取 1；组合为带缩放的恢复映射。

几何旋转对同一 `(l,p)` 的所有副本和通道共享。若特征声明为 `2x0+3x1+1x2`，其普通布局维数为 16，但几何矩阵只需为三个 degree 分别保存一份块。矩阵维数与特征 multiplicity 的区别决定了共享坐标架的复用方式。

| 输出格式 | 正向形状 | 逆向形状 | 适用操作 |
|---|---|---|---|
| `dense` | `(...,D_M,D)` | `(...,D,D_M)` | 球面特征的稠密旋转和边卷积 |
| `packed` | `(...,K)` | `(...,K)` | 全频 M=L 时供 `RepresentationAction` 按 irrep 作用 |

这里 $D=\sum_{(l,p)}(2l+1)$，$D_M=\sum_{(l,p)}(2\min(M,l)+1)$，$K=\sum_{(l,p)}(2l+1)(2\min(M,l)+1)$，各求和对不同 `(l,p)` 块进行，multiplicity 由后续表示作用广播。

## 选择基础架、roll 与导数 {#frame-policies}

`EdgeFrame` 将基础横向参考、附加 roll、基础架的自动微分和全局系数基分别声明。默认使用 `reference="euler"`、`roll_mode="fixed"`、`gradient_mode="autograd"` 和规范全局基。

| `reference` | 零附加 roll 时的横向参考 |
|---|---|
| `euler` | 由规范物理 $+Z/+X$ 角度坐标建立 Euler 基础旋转 |
| `least_aligned` | 从与边最不平行的笛卡尔轴通过叉积得到精确正交架 |
| `smooth` | 由正则化双图册和四元数平滑混合确定 |
| `sampled_cartesian` | 由来源定义的随机参考向量确定，先构造 $+Y$ 中间架 |

`roll_mode="fixed"` 在没有传入角度时以零作为附加 roll。`"uniform"` 在没有传入角度时按 `roll_interval` 采样，默认区间为 $[0,2\pi)$。`"explicit"` 要求传入形状为 `vectors.shape[:-1]` 的角度。显式角度总是优先于附加角采样。随机笛卡尔参考仍会采样其基础架，随后按同一规则施加附加 roll。

`gradient_mode="autograd"` 对基础架保留导数。Euler 在极轴附近停止角度导数，最不平行轴在分区交界切换。`"detached"` 分离基础架和边向量的自动微分连接，仍可对显式 roll 求导。`"masked"` 只用于随机笛卡尔参考，按来源规则对近 $Y$ 极轴的方向限幅后保留导数。

### 极角、方位角与 roll {#angle-origins}

**equitorch 默认从物理 $+Z$ 量极角 $\theta$，从物理 $+X$ 量方位角 $\phi$，朝 $+Y$ 增大。** 对非零方向 $\hat{\mathbf r}=(\hat x,\hat y,\hat z)$：

$$
 \theta=\arccos(\hat z),\qquad
 \phi=\operatorname{atan2}(\hat y,\hat x).
$$

极角零点由极轴决定。方位角零点由垂直于极轴的参考方向决定，默认使用 $xy$ 平面里的 $+X$ 半轴。在正负 $Z$ 极点，方位角没有唯一值。这一约定同时用于 `EdgeFrame(reference="euler")` 和球面角坐标。参考实现若使用不同角度约定，应在对应的来源边界明确声明。

角度坐标描述的是**对齐前**的方向。局部架对齐完成后，还可以围绕局部 $Z$ 轴施加 roll。默认 Euler 参考下，主动全局至局部旋转为 $R_z(\mathrm{roll})R_y(-\theta)R_z(-\phi)$。实一阶系数的 $(y,z,x)$ 顺序是一种存储约定，极轴和方位零线仍按物理轴定义。

`compute_dtype` 声明几何计算精度，返回矩阵恢复为输入精度。`LocalFrameMap` 显式选用 `least_aligned` 和 FP64 几何。完整对照模型各自在构造时声明所需的基础架和 roll 取值，以保留来源定义。

随机笛卡尔策略直接用边和随机参考方向构造中间架 $R_Y$，使边沿中间架 $+Y$。固定坐标置换把中间架的 $+Y$ 送到最终局部架的 $+Z$。这里的 $+Y$ 是中间架的对齐轴，角度定义仍采用上面的默认约定。

$$
B=\begin{pmatrix}0&0&1\\1&0&0\\0&1&0\end{pmatrix},\qquad B(x,y,z)^{\mathsf T}=(z,x,y)^{\mathsf T}.
$$

canonical 策略使用 $BR_Y$，cyclic 策略使用 $BR_YB^{\mathsf T}$。`global_basis="canonical"` 将其组织为规范全局系数到局部系数的旋转；`cyclic` 则作用于固定循环坐标基中的全局特征。全局基始终缺省为 canonical，来源需要循环基时显式指定 cyclic。这个选择必须与输入特征的实际系数基一致。欧氏向量与 l=1 实球谐分量之间使用 `FromEuc`、`ToEuc`，副本与分量的存储重排使用 `TransposeIrrepsLayout`。

对于严格 SO(2) 等变的谱域算子，改变局部 roll 后再旋回全局会得到相同的数学结果。有限球面网格上的非线性具有离散采样定义，其结果可能依赖局部架。因此网格、roll、掩码和梯度分离都应作为该算子的具体契约保留。

## 与特征运算组合 {#composition}

全局节点特征先按边读取，再由 `SO3ToSO2Aligned` 完成旋转与局部频率排列。局部线性、张量积、门控和注意力消费这一频率表示，`SO2AlignedToSO3` 将结果恢复为全局特征。表示与存储计划在构造期建立。每次图前向计算几何矩阵，所有消息层消费同一组几何。

需要不同 degree 宽度或持久局部 pair 状态时，`LocalFrameMap` 组合 `EdgeFrame`、`RepresentationAction` 和 SO(3)↔SO(2) 重排。该接口接受非空、无宇称的 SO(3) 表示，并保留全部频率。它的 `to_local`、`to_global` 声明特征作用及完整局部表示转换，`matrices` 提供可重复使用的打包矩阵。节点与 pair 的 multiplicity 可以不同，几何方向和 roll 的定义应一致。

```python
import torch
from equitorch.irreps import Irreps
from equitorch.core.wigner_d import WignerD
from equitorch.nn import EdgeFrame

irreps = Irreps("2x0+3x1+1x2")
calculator = WignerD(2, irreps=irreps)
frame = EdgeFrame(
    irreps, 2, reference="least_aligned", matrix_format="packed",
    compute_dtype=torch.float64, inverse_rescale=False,
)
vectors = torch.tensor([[1., .3, -.2], [-.4, .8, .5]])
forward, inverse = frame(vectors, calculator)
assert forward.shape == inverse.shape == (2, 35)
```

## 多输入与导数 {#matching-and-derivatives}

两端特征共同进入局部张量积或注意力时，使用同一条边的正向矩阵。逆旋转与产生该局部特征的坐标架对应。局部 pair 跨层保存时，其坐标架定义也跨层固定；重新定义 roll 时，应同步变换 pair 特征。

位置、晶胞和连续 roll 的梯度连接由几何策略保留。离散邻居指派、参考轴选择和极点掩码具有各自的分区定义。导数验证应使用声明的损失协向量与作用方向，并按表示维度比较二范数。零长度边使方向无定义，坐标架接口要求有限非零边向量。

## 低层几何函数 {#geometry-functions}

`smooth_edge_quaternion` 接受浮点 `(E,3)` 向量及可选 `(E,1)` 外部长度，返回 w/x/y/z 顺序的 `(E,4)` 平滑全局至局部 +Z 四元数。外部长度保留计算图，继续经过原语的 epsilon 正则化。`random_roll=True` 在给定设备和精度下按边采样局部 Z 角，函数按显式开关执行。

`random_edge_frame` 接受有限非零 `(E,3)` 向量，返回 `(E,3,3)` 主动全局至局部 +Y 笛卡尔矩阵，每次调用采样一次 rand_like(E,3)。`rotation_mask=False` 返回分离计算图的矩阵，True 按来源极轴掩码保留几何导数。EdgeFrame 的随机策略在该矩阵之后应用声明的基转换，得到相应局部约定。

两函数直接提供几何张量，表示矩阵、存储格式与后续作用由调用方组合。复用已声明的矩阵计划时，可通过 EdgeFrame 统一几何和表示阶段。

## API {#api}

::: equitorch.nn.EdgeFrame

::: equitorch.nn.LocalFrameMap

::: equitorch.core.RotationBlockPlan

::: equitorch.nn.geometry.smooth_edge_quaternion

::: equitorch.nn.geometry.random_edge_frame
