# 笛卡尔张量与轨道矩阵读出

张量任务可以先预测不可约系数，再通过固定基变换恢复观测坐标。对称二阶笛卡尔张量需要标量与四极矩，轨道矩阵需要两端轨道表示的直积，自旋算子还需独立的整数阶算子空间。共享读出将这些基变换与学习投影、元素掩码及 Hermitian 约束连接起来。

## 对称二阶张量的表示 {#symmetric}

`SymmetricTensorReadout` 消费一个完整的零、一、二阶系数槽，形状为 `(...,9)`。实际使用零阶标量 $s$ 和二阶系数 $q_m$，一阶的三个输入槽结构性屏蔽。输出为

$$
 T_{ij}=\frac{s}{\sqrt3}\delta_{ij}+\sum_{m=-2}^2C^{(2m)}_{ij}q_m.
$$

$C^{(2m)}$ 为实不可约基到对称无迹笛卡尔矩阵的固定映射，由 `IrrepsFactorize` 的双向量对称直积定义。因而 $s=\operatorname{tr}(T)/\sqrt3$，二阶部分无迹，输出按行优先顺序 `(xx,xy,xz,yx,yy,yz,zx,zy,zz)` 展平为 `(...,9)`。

在匹配的系数基下，该映射满足

$$
 T'=RTR^{\mathsf T}.
$$

它适用于 SO(3)，也可用偶宇称 `0e+1e+2e` 的对应张量空间表达 O(3)。一阶被屏蔽槽对输出没有贡献。输入的前导样本轴完整保留，固定恢复层直接消费张量并返回张量。

## 系数基、精度与执行 {#basis}

`coefficient_basis="native"` 使用 equitorch 实球谐基。`"cyclic"` 使用循环坐标旋转对应的系数基，令

$$
 B=\begin{pmatrix}0&0&1\\1&0&0\\0&1&0\end{pmatrix},\qquad
 \mathcal B=\operatorname{diag}(D^0(B),D^1(B),D^2(B)).
$$

两种输入系数的关系为 $c_{cyclic}=\mathcal Bc_{native}$。读出按该基声明恢复相同物理 xyz 张量。cyclic 配置用于采用这一坐标约定的来源输出头。

| `execution` | 实际运算与类型 |
|---|---|
| `matrix` | 构造期合并固定变换，前向执行 `coefficients @ matrix`，要求输入与矩阵类型及设备匹配 |
| `factorized` | 输入转为 `compute_dtype`，屏蔽一阶槽，可选系数换基，再调用 Factorize 和笛卡尔索引选择 |

默认采用 factorized。matrix 路线以真实 FP64 基变换构造，再一次转换为指定 `dtype`。factorized 路线按指定精度构造 Factorize，之后的模块精度迁移转换已保存的变换。`compute_dtype` 返回当前固定恢复矩阵的精度。

`parts(scalar,quadrupole)` 接受 `(...,1)` 和 `(...,5)`，两者前导轴必须完全一致。方法先插入零一阶槽并转换到 `compute_dtype`，再应用所选恢复路线。

```python
import torch
from equitorch.nn import SymmetricTensorReadout

readout = SymmetricTensorReadout(
    coefficient_basis="native", execution="matrix", dtype=torch.float64,
)
coefficients = torch.randn(4, 9, dtype=torch.float64)
tensor = readout(coefficients).reshape(4, 3, 3)
assert tensor.shape == (4, 3, 3)
```

UMA 的应力头使用 native/factorized 恢复并单独声明图级 FP64 归约，Equiformer V3 的应力头使用 matrix。eSEN 的可选分解二阶头使用 cyclic/factorized。重建层的等变性由固定基保证，生成标量与四极矩的上游网络仍须满足相应表示作用。

转换器按来源实例的实际 CG 表、系数基、激活、epsilon 与随机失活配置映射，来源常量的构造舍入作为模型状态保留。固定恢复映射和上游学习参数分别具有各自的坐标契约，见[转换与验证](../conversion/index.md)。

## 统一轨道算子展开基座 {#expansion}

`OrbitalExpansion` 是面向轨道矩阵块的纯代数单块展开基座，不经过 `Rank2TensorReadout`（无自旋时为 Rank-2 直积 $\mathcal O_L \otimes \mathcal O_R$，有自旋时为 Rank-3 直积 $\mathcal O_L \otimes \mathcal O_R \otimes \mathcal S$），并且不耦合多元素表、图截断、`pair_reverse` 对称化或全图稠密拼接。它在同一接口下正交支持四个维度：

- **$SO(3)$ 与 $O(3)$ 一致群支持**：`irreps_in`、`orbitals_left`、`orbitals_right` 与（`spinful=True` 时的）自旋轴必须同属 `SO(3)` 或同属 `O(3)`。`O(3)` 下真标量偏置严格仅作用于 `0e`，绝不作用于赝标量 `0o`。
- **动/静权重统一（`internal_weights`）**：`internal_weights=True` 持有内部静态 `PerIrrepLinear` 权重与可选静态 `bias`；`internal_weights=False` 消费外部动态 `weights` 与可选外部 `bias_weights`（无自旋单支下同时保留原版 QHNet 协议的辅助 `weights` 坐标）。
- **无自旋与有自旋（`spinful`）**：`spinful=False` 输出实矩阵 `(..., D_left, D_right)`；`spinful=True` 自动耦合自旋算子轴（`SO(3)` 下 `1x0+1x1`，`O(3)` 下 `1x0e+1x1e`），以实/虚双支投影并经 Pauli 基收缩为复矩阵 `(..., 2*D_left, 2*D_right)`。
- **耦合 irreps 空间掩码（irreps-level masking）**：由于 `IrrepsFactorize` 在不同轨道壳层对之间严格块对角，每个耦合输出分量 $k$ 唯一归属于左/右单个壳层对 $(s_L(k), s_R(k))$。通过 `irrep_mask(mask_left, mask_right)` 直接构造耦合空间布尔掩码 $M^{\mathrm{irrep}}_k = M_L(s_L(k)) \wedge M_R(s_R(k))$ 并在展开前置零：

$$
 z^{L,\alpha}_M=\left(\sum_c W^L_{\alpha c} x^{L,c}_M + \mathbf{1}_{L=0,\,p\ne -1} b_\alpha\right) M^{\mathrm{irrep}}_{L,\alpha},
 \qquad H_{\mu\nu}=\sum_{L,M,\alpha} C^{LM\alpha}_{\mu\nu}\, z^{L,\alpha}_M.
$$

该掩码严格保持 $SO(3)/O(3)$ 等变性，在展开后与矩阵级后置掩码数学恒等，同时允许通过 `factorize=False`（不保留大块 `IrrepsFactorize` 矩阵，前向直接返回已施加掩码的耦合 irreps）、`project(...)` 或 `forward(..., return_irreps=True)` 直接在耦合 irreps 空间消费 masked 系数。`expand(...)` 将耦合系数经 `IrrepsFactorize` 与壳层重排恢复为 `(copy, m)` 壳层优先块；当 `orbitals_left == orbitals_right` 时，`transpose_irreps(...)` 以带符号置换在耦合 irreps 空间精确完成转置/共轭转置。设备或精度迁移时，`_apply` 在 dtype 变化时以 FP64 重新构造数学 `IrrepsFactorize` 后再转换到目标精度。

## 两端轨道表示与图级块读出 {#orbitals}

`OperatorBlockReadout` 在 `OrbitalExpansion` 之上提供薄图级物理外壳，内部组合 `onsite`（节点）和 `offsite`（有向 pair）两路 `OrbitalExpansion`，不再重复实现线性投影、逆 CG 展开或 Pauli 收缩。

`orbitals` 支持两种声明方式：

- **多元素字典 `Mapping[int, Irreps | str]`**（DeepH-2、QHNetV2 及任意多元素 $SO(3)/O(3)$ 模型）：所有元素轨道必须同群，按规范 `(l, p)`（同阶 `e < o`）分别取最大 multiplicity 形成公共填充表示

$$
 \mathcal O=\bigoplus_{(l,p)}\left(\max_Z\mu_{Z,l,p}\right)V_{l,p},\qquad
 O=\dim\mathcal O,
$$

并预计算 `type_orbital_mask` 与 `type_shell_mask`。前向时按 `atomic_numbers` 查出壳层掩码并传给两路 `OrbitalExpansion`，在**耦合 irreps 空间**直接完成元素掩码。
- **单一公共 `Irreps | str`**（QHNet、QHFlow2 等固定模板模型）：全元素共享公共轨道槽，不构造或施加 `orbital_mask`。

`internal_weights`、`bias`、`spinful` 与 `factorize` 均直接透传给 `onsite` 和 `offsite`。静态模式（`internal_weights=True`）只需传入 `(nodes, pairs, data)`；动态模式（`internal_weights=False`）另通过关键字传入 `onsite_weights`、`offsite_weights`、`onsite_bias`、`offsite_bias`（以及自旋模式下的 `*_imag_*`）。当 `factorize=False` 时，不展开为矩阵块，元素掩码与 `symmetrize`（通过 `transpose_irreps`）均在耦合 irreps 空间照常精确完成。

## 自旋算子空间与复矩阵 {#spin}

`spinful=True` 在两个轨道因子之外再耦合自旋算子表示：

- $SO(3)$ 下为 `1x0+1x1`；
- $O(3)$ 下为 **`1x0e+1x1e`**（单位算符 $I$ 为真标量 `0e`，Pauli 自旋算符 $\boldsymbol\sigma$ 为轴矢量 `1e`，在空间反演下保持 $U(-I)=I_2$）。

自旋二分量空间上的共轭作用满足 $\tfrac12\otimes(\tfrac12)^*\cong 0\oplus 1$。算子基采用 $(I,\sigma_y,\sigma_z,\sigma_x)$，与 equitorch 的一阶 y/z/x 顺序匹配。实部和虚部分别通过 `OrbitalExpansion` 的双支投影、irreps 掩码及同一 `IrrepsFactorize` 得到复系数 $T_{\mu\nu q}$，再经 `irreps_to_spin_matrix` 计算

$$
 H_{\mu s,\nu s'}=\sum_{q=0}^3T_{\mu\nu q}(\sigma_q)_{ss'}.
$$

输出轨道轴为每轨道连续的 $\uparrow,\downarrow$，矩阵宽度由 $O$ 变为 $2O$。在联合轨道与自旋变换下满足 $(D_{\mathcal O_L}(g)\otimes U(g))\,H\,(D_{\mathcal O_R}(g)\otimes U(g))^\dagger$。无自旋输出为实浮点矩阵，有自旋输出为对应复精度（`complex64` / `complex128`）。

## 字典、反向 pair 与 Hermitian 约束 {#dictionary}

`OperatorBlockReadout.forward(nodes, pairs, data, ...)` 的显式字典契约如下。

| 字段 | 形状与作用 |
|---|---|
| `pair_index` | `(2,P)`，必需，发送端 `src` 在前、接收端 `dst` 在后 |
| `atomic_numbers` | `(N,)`，多元素字典 `orbitals` 模式必需，用于查表构造壳层掩码 |
| `pair_reverse` | `(P,)`，`symmetrize != None` 时必需，每个 pair 对应的反向 pair 行号 |
| `pair_shifts` | `(P,3)`，可选，每个有向 pair 的整数值晶格平移系数，存在时随结果透传 |

行归属于接收端 `dst`，列归属于发送端 `src`。反向 pair 需同时反向端点及晶格系数，满足 `pair_reverse[pair_reverse[e]] == e`。

在两路 `OrbitalExpansion` 完成耦合 irreps 空间掩码与展开后，读出按 `symmetrize` 执行图级 Hermitian 对称化：

$$
 H_{ii} \leftarrow s\,(H_{ii} + H_{ii}^\dagger),\qquad
 H_e \leftarrow s\,(H_e + H_{\mathrm{rev}(e)}^\dagger),
$$

其中 `symmetrize="mean"` 取 $s=\tfrac12$（DeepH-2、QHNetV2、QHFlow2），`"sum"` 取 $s=1$（QHNet），`None` 不做对称化。由于 `pair_reverse` 互换 `src` 与 `dst`，irreps 掩码在共轭转置配对下严格闭合，无需在矩阵上执行二次掩码。返回仅含下列字段的新字典：

| 返回键（支持自定义） | 无自旋形状 | 自旋形状 |
|---|---|---|
| `onsite_key`（默认 `onsite_blocks`） | `(N,O,O)` | `(N,2O,2O)` |
| `offsite_key`（默认 `offsite_blocks`） | `(P,O,O)` | `(P,2O,2O)` |
| `mask_key`（默认 `orbital_mask`，仅多元素字典模式） | `(N,O)` bool | `(N,2O)` bool，轨道掩码重复到两自旋 |
| `pair_index`、可选 `pair_shifts` | 与输入相同 | 与输入相同 |

```python
import torch
from equitorch.nn import OperatorBlockReadout

readout = OperatorBlockReadout(
    "2x0e+2x1e+2x1o+2x2e", "2x0e+2x1e+2x1o+2x2e",
    {1: "1x0e", 6: "1x0e+1x1o"},
)
data = {
    "atomic_numbers": torch.tensor([1, 6]),
    "pair_index": torch.tensor([[0, 1], [1, 0]]),
    "pair_reverse": torch.tensor([1, 0]),
    "pair_shifts": torch.zeros(2, 3),
}
output = readout(torch.randn(2, 24), torch.randn(2, 24), data)
assert output["offsite_blocks"].shape == (2, 4, 4)
```

DeepH2、QHNetV2、QHNet 与 QHFlow2 四个原生 Hamiltonian 模型全部统一经 `OperatorBlockReadout` 消费 `OrbitalExpansion`（DeepH2/QHNetV2 采用静态权重与多元素表；QHNet/QHFlow2 采用动态权重与公共模板）。

## API {#api}

::: equitorch.nn.readouts.tensor_readout.SymmetricTensorReadout
::: equitorch.nn.Rank2TensorReadout
::: equitorch.nn.PairMatrixReadout
::: equitorch.nn.OperatorBlockReadout

::: equitorch.nn.readouts.hamiltonian.OrbitalExpansion
