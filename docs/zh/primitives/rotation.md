# 表示旋转、坐标映射与局部对齐

旋转计算包含三个相连的契约。几何输入确定主动旋转，表示计算器生成各阶 Wigner-D 矩阵，作用模块将矩阵应用到特征并按需保留局部频率。纯坐标重排可独立复用，边坐标架的几何策略见[边方向与局部坐标系](../nn/edge_frames.md)。

## 主动旋转与表示基 {#convention}

物理向量使用 xyz 顺序，实球谐一阶系数使用 y/z/x 顺序。对同一主动旋转 $R$，表示矩阵满足

$$
 \mathbf Y^l(R\widehat{\mathbf r})=D^l(R)\mathbf Y^l(\widehat{\mathbf r}),\qquad
 D^l(R_1R_2)=D^l(R_1)D^l(R_2).
$$

四元数采用 $(w,x,y,z)$，欧拉角采用主动 ZYZ 约定 $R=Z(\alpha)Y(\beta)Z(\gamma)$。特征的基础副本与通道共享表示矩阵。

O(3) 的非正旋转矩阵可写为 $G=(-I)(-G)$，其中 $-G\in SO(3)$。带宇称矩阵入口计算

$$
 \rho_{l,p}(G)=
 \begin{cases}D^l(G),&\det G>0,\\pD^l(-G),&\det G<0.\end{cases}
$$

SO(3) 无宇称声明的群输入域为正旋转。矩阵调用方须提供合法正交矩阵，四元数的精确群作用要求所选策略处理后得到单位四元数。

## 构造表示矩阵 {#matrices}

`RepresentationMatrix(irreps)` 在构造期准备 `WignerD` 及固定角动量表。它提供下列共享输出布局的入口。

| 入口 | 几何输入 |
|---|---|
| `forward(R)`、`from_matrix(R)` | 主动笛卡尔矩阵 `(...,3,3)` |
| `from_quaternion(q)` | 四元数 `(...,4)` |
| `from_eulers(alpha,beta,gamma)` | 形状可广播的三个角度张量 |
| `from_vector(v)` | 笛卡尔向量 `(...,3)`，经平滑边四元数确定坐标架 |

默认输出为逐规范 `(l,p)` 方阵的行优先拼接。令每块 $d_b=2l_b+1$，则末轴长度为

$$
 Q=\sum_b d_b^2.
$$

每种 `(l,p)` 保存一个矩阵，multiplicity 不重复矩阵。同阶不同宇称分别占一个块。输入和输出的前导轴及浮点精度按相应计算器保留，执行前将模块移动到输入设备。

构造时可指定 `mmax=M`、`inverse` 和 `flat`，得到下文的截断矩阵格式。`inverse=True` 或 `flat=True` 要求显式 `mmax`。`mmax` 为非负整数，实际截至最大角动量，bool 与浮点截断被拒绝。

一次性函数 `representation_from_quaternion`、`representation_from_eulers`、`representation_from_matrix` 和 `representation_from_vector` 在调用时构造计算器。后三者接受可选截断参数，`mmax=None` 时直接返回打包方阵，此时 `inverse`、`flat` 不参与格式选择。重复计算可构造 `RepresentationMatrix` 复用固定表。

```python
import torch
from equitorch import Irreps, RepresentationAction, RepresentationMatrix

irreps = Irreps("2x0e+3x1o")
matrices = RepresentationMatrix(irreps)
action = RepresentationAction(irreps)
x = torch.randn(4, 11)
identity = matrices(torch.eye(3))  # (10,)，2个标量副本与3个向量副本共享矩阵
assert action(x, identity).shape == x.shape
```

## Wigner 多项式与数值策略 {#wigner}

`WignerD(L,irreps=...)` 以四元数生成相同打包方阵。未给出表示时输出 $l=0,\ldots,L$，显式表示按规范块输出，最高阶须不超过 $L$。显式空表示输出末轴长度零，`WignerD(0)` 输出零阶单位块。

零阶为单位矩阵，一阶直接计算 y/z/x 基的旋转矩阵，二阶及以上采用 Cayley–Klein 多项式与固定复基到实基变换。默认 `polynomial_evaluation="cartesian"` 使用笛卡尔单项式，保留极轴处横向导数。`"polar"` 使用极坐标与 Horner 表达式，极点导数遵循该执行分支。

| `normalization` | 四元数处理 |
|---|---|
| `unit` | 在 FP64 中计算 $\frac{q}{\max(\lVert q\rVert,10^{-10})}$ |
| `epsilon` | 在输入或声明计算精度中使用带 epsilon 的平滑范数 |
| `none` | 使用调用方提供的值 |

`unit` 在 $\lVert q\rVert\ge10^{-10}$ 时将非零输入单位化。低于该下限时，处理结果仍可能非单位，此时与 `epsilon`、`none` 的非单位输入一样，按所声明的多项式延拓求值。正交性、群复合以及以转置作为逆的性质要求实际求值四元数为单位四元数。

`compute_dtype` 控制输入、范数和一阶块的计算策略，`complex_dtype` 控制实基变换前的实部及虚部转换，`compute_dtype=None` 时输出使用输入浮点精度，显式指定计算精度时输出也采用该精度。

`polynomial_blocks` 可按角动量提供固定实多项式表，每项为指数 `(K,4)` 与系数 `((2*l+1)**2,K)`。显式表以注册的实际数值求值。缺少固定表的阶使用解析构造，`analytic_lmin` 给出解析部分起点。`norm_powers` 可为每阶追加四元数平方范数的非负整数幂，零阶和一阶要求为零，默认全零。

默认解析常量随设备和精度迁移按数学值重建，来源固定多项式表保留检查点实际状态。构造配置、物理基与固定系数共同决定转换契约。

## 共享块矩阵及截断缩放 {#blocks}

`RotationBlockPlan(irreps,M)` 将打包方阵截取为每块保留行 $|m|\le\min(l,M)$。记 $r_b=2\min(l_b,M)+1$，其矩阵维数为

$$
 F=\sum_bd_b,\qquad S=\sum_br_b,\qquad T=\sum_br_bd_b.
$$

这些维数各包含一次规范表示块，独立于基础 multiplicity 和通道。

| `matrix(packed,inverse=...,flat=...)` | 末部形状 |
|---|---|
| 正向稠密 | `(S,F)` |
| 逆向稠密 | `(F,S)` |
| 正向或逆向打包矩形 | `(T,)`，各块按对应方向行优先拼接 |

`forward(packed)` 返回稠密正向与逆向矩阵对。正向为 $P_MD$，逆向为 $D^{\mathsf T}P_M^{\mathsf T}S_M$。默认 `inverse_rescale=True` 对 $l>M$ 的块使用

$$
 s_l=\sqrt{\frac{2l+1}{2M+1}},
$$

其余块为一。关闭时 $S_M=I$。完整恢复、截断投影与带尺度恢复对应不同算子，复合运算应使用明确的缩放声明。

索引与逆缩放缓冲区为非持久状态，迁移时逆缩放从构造期数值重建。`RepresentationMatrix` 的截断模式使用默认缩放，需要独立控制缩放时可构造该计划或使用 `EdgeFrame`。

## 将打包方阵作用于特征 {#action}

`RepresentationAction` 按声明表示计算

$$
 y^{(l,p)}_{amc}=\sum_nD^l_{mn}x^{(l,p)}_{anc}.
$$

普通存储为 `(...,D)`，显式通道为 `(...,D,C)`，$D=\sum_b\mu_bd_b$。输入矩阵为 `(...,Q)`，矩阵前导轴可广播到已有特征前导轴，例如一个全局矩阵可作用于全部样本。广播结果须保持特征的前导形状。

`forward` 可以接收 `rep`，也可通过三个欧拉角先构造矩阵。无前导轴特征和空表示均有明确形状，空表示通过零维矩阵乘法保留输入及矩阵的梯度连接。该接口消费打包方阵，O(3)↔O(2) 对齐与二维 O(2) 群作用见[O(2) 群作用与 O(3)↔O(2) 对齐](o2_alignment.md)。

## 笛卡尔坐标顺序 {#remapping}

`ToEuc` 将每个一阶块的 y/z/x 系数改为 xyz 顺序，`FromEuc` 为逆置换，其他阶透传。普通与显式通道输入均保留原形状、基础副本及通道。这两个模块只改变坐标顺序，球谐的一阶归一化尺度由调用方声明。

## 边四元数 {#geometry}

`build_edge_quaternion` 将 `(...,3)` 边向量映射为平滑双图册四元数 `(...,4)`。可提供同前导轴的 `edge_len (...,1)`，内部使用 $\sqrt{\mathrm{edge\_len}^2+\epsilon^2}$。向量与四元数范数均受平滑策略影响，具体对齐精度与导数约定见[EdgeFrame](../nn/edge_frames.md)。

## API {#api}

::: equitorch.RepresentationMatrix
::: equitorch.RotationBlockPlan
::: equitorch.RepresentationAction
::: equitorch.core.wigner_d.WignerD
::: equitorch.core.rotation.representation_from_quaternion
::: equitorch.core.rotation.representation_from_eulers
::: equitorch.core.rotation.representation_from_matrix
::: equitorch.core.rotation.representation_from_vector
::: equitorch.core.rotation.build_edge_quaternion
::: equitorch.ToEuc
::: equitorch.FromEuc
