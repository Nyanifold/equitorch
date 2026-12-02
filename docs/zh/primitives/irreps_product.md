# 直积分解与对称多体缩并

多个表示可以先组成直积坐标，再变换到不可约表示基，也可以直接将同一输入的对称幂与可训练路径权重收缩。前者提供固定的基变换和轨道矩阵展开，后者提供逐通道多体非线性。选择时需先明确输入已经包含的乘积轴、输出实际坐标和需要保留的参数自由度。

## 完整直积的固定基变换 {#product}

`IrrepsProduct(*factors)` 接受一个或多个 `Irrep`、`Irreps` 对象，也可将这些对象作为一个列表或元组传入。每个 `Irreps` 因子表示自身的直和，因子之间取直积。所有因子须同属 SO(3) 或 O(3)，O(3) 输出按因子宇称相乘。

设第 $i$ 个因子维数为 $D_i$，乘积维数为 $D_\times=\prod_iD_i$。每个因子使用规范 `(m,copy)` 坐标，按给定因子次序嵌套展平，最后一个因子的索引变化最快。模块消费已组成的乘积张量。

完整 CG 变换 $C$ 将乘积正交基映到完整耦合正交基，因此 $C^{\mathsf T}C=CC^{\mathsf T}=I$。可选置换对称子空间由正交投影 $P$ 选择，其条件为 $P^{\mathsf T}=P$、$P^2=P$。完整空间取 $P=I$。

模块把这两个固定作用合成为矩阵 $M$，两个方向为

$$
 M=CP,\qquad y=Mx,\qquad x'=M^{\mathsf T}y.
$$

`IrrepsProduct` 实现正向，`IrrepsFactorize` 实现转置方向。由上述正交条件，完整直积时两者互逆。指定投影时，乘积域往返为 $M^{\mathsf T}M=P$，耦合域往返为 $MM^{\mathsf T}=CPC^{\mathsf T}$。两个往返分别保留所选子空间在乘积坐标和耦合坐标中的分量。

| `channeled` | Product 输入与输出 | Factorize 输入与输出 |
|---|---|---|
| `False` | `(...,D_product)` → `(...,D_irreps)` | 相反方向 |
| `True` | `(...,D_product,C)` → `(...,D_irreps,C)` | 相反方向 |

分量轴由布尔声明固定，输入分量长度必须精确匹配。显式通道宽度可随调用改变，全部通道使用同一矩阵。前导轴完整保留。

```python
import torch
from equitorch import Irrep, Irreps
from equitorch.core.irreps_product import IrrepsProduct, IrrepsFactorize

# 例 1：二阶向量矩阵 T in R^{3x3} (1o x 1o -> 0e + 1e + 2e)
vec = Irrep(1, -1)
prod_mat = IrrepsProduct(vec, vec, dtype=torch.float64)
fact_mat = IrrepsFactorize(vec, vec, dtype=torch.float64)
T = torch.randn(2, 3, 3, dtype=torch.float64)
y = prod_mat(T.reshape(2, 9))  # (2, 9)：0e(迹) + 1e(反对称) + 2e(无迹对称)
T_rec = fact_mat(y).reshape(2, 3, 3)
assert torch.allclose(T_rec, T)

# 例 2：混合轴矩阵 (0e+1o) x (1o) -> 0e + 1e + 1o + 2e（总维数 12）
A, B = Irreps("0e+1o"), Irreps("1o")
prod_mix = IrrepsProduct(A, B, dtype=torch.float64)
fact_mix = IrrepsFactorize(A, B, dtype=torch.float64)
M = torch.randn(2, A.dim, B.dim, dtype=torch.float64)
M_rec = fact_mix(prod_mix(M.reshape(2, -1))).reshape(2, A.dim, B.dim)
assert torch.allclose(M_rec, M)
```

### 置换对称子空间

指定 `symmetry` 要求每个因子均为相同的单个 irrep，且 multiplicity 为一。设有 $k$ 个因子，$U_\pi$ 为其直积轴置换。

从群论上讲，一个和为 $k$ 的非递增正整数划分 $\lambda = [\lambda_1, \lambda_2, \dots, \lambda_r]$（满足 $\lambda_1 \ge \lambda_2 \ge \cdots \ge \lambda_r \ge 1,\; \sum_{i=1}^r \lambda_i = k$）对应一个**杨图（Young diagram）**，即 $k$ 元置换群 $S_k$ 的一个不可约表示（维数为 $d_\lambda = \chi^\lambda(e)$，特征标为 $\chi^\lambda$）。传入该划分即表示保留 $V^{\otimes k}$ 中属于该 $S_k$ 不可约等型（isotypic）子空间的分量，其正交投影算子为：

$$
 P_\lambda = \frac{d_\lambda}{k!}\sum_{\pi\in S_k}\chi^\lambda(\pi)\,U_\pi, \qquad \sum_{\lambda\vdash k} P_\lambda = I,\quad P_\lambda P_\mu = \delta_{\lambda\mu}P_\lambda.
$$

其中常见划分的对应关系为：
- **`[k]`（单行杨图，即 `"sym"`）**：全对称子空间（$d_\lambda=1,\; \chi(\pi)=1$），$P_{\rm sym}=\frac{1}{k!}\sum_{\pi\in S_k}U_\pi$；
- **`[1, 1, ..., 1]`（单列杨图，即 `"alt"`）**：全反对称子空间（$d_\lambda=1,\; \chi(\pi)=\operatorname{sgn}(\pi)$），$P_{\rm alt}=\frac{1}{k!}\sum_{\pi\in S_k}\operatorname{sgn}(\pi)U_\pi$；
- **`[2, 1]`（$k=3$ 的钩形混合对称杨图）**：对应 $S_3$ 的二维标准不可约表示（$d_{[2,1]}=2$，对换特征标为 $0$、三轮换特征标为 $-1$），投影出三因子的完整混合对称等型分量：

$$
 P_{[2,1]}=\frac{1}{3}\bigl(2I-U_{(123)}-U_{(132)}\bigr),\qquad k=3.
$$

当前实现直接支持 `"sym"`、`"alt"` 与 `[2, 1]`（其余一般划分需自行传入或由上层构造投影）。构造期通过子空间正交基 $Q$ 表达 $P=QQ^{\mathsf T}$，合成为 $M$。

`irreps_out` 描述实际返回的完整耦合坐标，维数等于 $D_\times$。投影后该空间中的部分坐标受线性约束。`active_irreps` 给出投影子空间的抽象分解，`symmetry_dim` 给出其维数，二者用于描述可达子空间。输出切片仍须依据完整 `irreps_out`。Factorize 同样接收完整耦合坐标。

### 矩阵构造与执行

构造时通过 e3nn `FullTensorProduct` 的实际路径定义生成 CG 变换，因子列置换和输出规范块序同时合入矩阵。`factor_order_plans`、`product_input_order` 与 `output_order_plan` 公开这些固定坐标关系。

显式 `dtype` 决定 CG 数据的求值精度，随后在 FP64 中组合各因子变换及投影，最终保存为指定精度。省略时先使用默认精度 FullTP 的实际求值结果，再进行 FP64 组合。构造后的 `.to(dtype=...)` 转换已保存数值。

唯一持久变换为 `to_irreps`，形状 `(D_irreps,D_product)`，`from_irreps` 返回其转置视图。前向一次矩阵乘法完成变换。构造依赖 e3nn，运行时使用保存的矩阵。轨道基、笛卡尔分量和自旋算子基的具体组合见[张量读出](../nn/tensor_readout.md)。

## 同一输入的对称幂 {#contraction}

`SymmetricContraction` 直接消费特征并计算

$$
 y_{kmc}=\sum_{\nu\in\mathcal C_k}\sum_\alpha w_{k\nu\alpha c}
 \sum_{a_1\cdots a_\nu}U^{km,\nu\alpha}_{a_1\cdots a_\nu}
 \prod_{q=1}^{\nu}x_{a_qc}.
$$

$k$ 标记输出 irrep 及其基础副本，$\nu$ 为多项式次数，$\alpha$ 枚举基路径。每个乘积因子使用同一样本、同一通道的输入，基础副本和表示分量纳入 $a_q$，通道之间独立。

输入始终为 `(...,D_in,C)`，输出为 `(...,D_out,C)`，包括普通表示构造时的 $C=1$。两端可按各阶声明不同基础 multiplicity，显式输出通道须与输入一致。输入输出表示须非空且同属 SO(3) 或 O(3)。

`correlation=n` 为每个输出标签选择次数 $1,\ldots,n$，允许 $n=1,\ldots,8$。`correlation=0` 只选择常量次数，常量仅能生成平凡标量。字典可按输出 irrep 标签分别声明最大次数，必须覆盖全部输出标签。正最大次数的展开包含各正次数。

## 基、路径与输出可达性 {#basis}

`ContractionPlan` 将数学基、输入输出次序和参数段固定下来，提供三种基模式。

| `basis_mode` | 参数路径 |
|---|---|
| `per_irrep` | 按输出 irrep 单独构造约简对称基，不可达输出保留零列 |
| `joint` | 对全部输出标签联合选择约简对称基，正次数省略不可达路径列 |
| `recursive` | 左结合 CG 路径，保留原始非零基中的冗余坐标及多项式抵消路径 |

三种基模式的零次非平凡输出均保留一条全零占位列，`joint` 也为该段保存逻辑权重坐标。

`recursive` 的四次基在每次耦合后使用 $l<12$ 且宇称为 $(-1)^l$ 的筛选，包含中间表示及最终输出。四次 O(3) 段的输出也须满足这一条件。无宇称标签无法通过筛选，因此 SO(3) 的四次段全部为零，`correlation=4` 的一至三次段仍按各自规则生成。需要四次 SO(3) 对称幂时，可选择约简基模式。

`basis_order` 是全部规范输入 `(l,p)` 块标签的一个排列，决定基构造的顺序。`basis_input_order` 返回实际顺序，特征张量仍采用规范存储，执行索引在构造时生成。各阶的 multiplicity 作为独立基础副本参与基输入。

每个 `ContractionSegment` 对应一个次数、输出标签和输出副本，记录路径数、逻辑权重区间、归一化和活跃性。段按次数、规范输出块及副本顺序排列，权重段内部为 `(path,C)`。`segment.active` 表示原始基含非零系数，`polynomial_active` 表示对相同可交换输入对称化后仍非零。递归反对称路径可满足前者而在多项式中抵消。

执行基使用段归一化系数

$$
 s=\left(\frac{\|U\|_F^2}{2l_{out}+1}\right)^{-\frac{1}{2}}
$$

缩放原始基，零基取系数一。`plan.basis(segment,normalized=True)` 返回归一化后的 CPU FP64 副本，默认返回原始基副本，修改返回值保持缓存数据独立。

`irreps_out` 对应完整输出存储，`active_irreps` 保留至少有一个多项式活跃段的标签及其输出副本。不可达输出块保持零。`symmetrize_coupling_basis` 可对显式基执行输入轴对称投影，使用逐阶插入平均计算全置换平均。

## 逻辑权重与条件表 {#weights}

`weight_numel` 为全部段的逻辑坐标长度。内部权重模式将原始非零基的坐标存为可训练 `weights`，初始化为 $U(-0.5,0.5)$，零基占位坐标存为零值 `frozen_weights` 固定 Parameter。实际可训练参数数可小于逻辑长度。

`forward(x,weight=...)` 可提供完整逻辑外部权重，覆盖内部权重。`internal_weights=False` 要求调用时传入，形状为 `(...,weight_numel)`，前导轴可广播到输入已有轴。权重广播须保持输入样本及特征组形状。整个输出不可达时返回与输入和权重保持零导数连接的零算子。

按元素表索引或软系数混合生成多体权重表的 `ContractionWeights`，以及封装布局与缩并策略的 `SymmetricPolynomial` 属于共享网络组合，见[条件对称多项式与表权重](../nn/interactions.md#symmetric-polynomial)。来源网络的基转换见[多体参数映射](../conversion/contractions.md)。

## API {#api}

::: equitorch.core.irreps_product.IrrepsProduct
::: equitorch.core.irreps_product.IrrepsFactorize
::: equitorch.irreps.contraction.ContractionSegment
::: equitorch.irreps.contraction.ContractionPlan
::: equitorch.irreps.contraction.symmetrize_coupling_basis
::: equitorch.core.symmetric_contraction.SymmetricContraction
