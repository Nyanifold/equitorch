# 实球谐与方向嵌入

球谐函数将笛卡尔方向映射到有限阶 SO(3) 表示，为方向条件张量积提供几何输入。`SphericalHarmonics` 生成从零阶到最高阶的完整序列，`SphericalHarmonicEmbedding` 进一步声明输出阶数、副本和坐标基。构造方向消息时，先确定这一表示契约，再选择与其匹配的[张量积路径](tensor_product.md)。

## 数学定义与实基 {#definition}

设 $\mathbf r=(x,y,z)$，$\widehat{\mathbf r}=(\widehat x,\widehat y,\widehat z)=\frac{\mathbf r}{\|\mathbf r\|}$。各阶按 $l=0,\ldots,L$ 连接，阶内按 $m=-l,\ldots,l$ 排列，完整输出维数为 $(L+1)^2$。在 `phase="real"` 与 `normalization="component"` 约定下，低阶实球谐为

$$
 \mathbf Y^0=\begin{pmatrix} 1 \end{pmatrix},\qquad
 \mathbf Y^1=\sqrt3\begin{pmatrix} \widehat y \\ \widehat z \\ \widehat x \end{pmatrix},\qquad
 \mathbf Y^2=\begin{pmatrix}
 \sqrt{15}\,\widehat x\widehat y\\
 \sqrt{15}\,\widehat y\widehat z\\
 \dfrac{\sqrt5(2\widehat z^2-\widehat x^2-\widehat y^2)}{2}\\
 \sqrt{15}\,\widehat x\widehat z\\
 \dfrac{\sqrt{15}(\widehat x^2-\widehat y^2)}{2}
 \end{pmatrix},
$$

$$
 \mathbf Y^3=\begin{pmatrix}
 \dfrac{\sqrt{70}\,\widehat y(3\widehat x^2-\widehat y^2)}{4}\\
 \sqrt{105}\,\widehat x\widehat y\widehat z\\
 \dfrac{\sqrt{42}\,\widehat y(4\widehat z^2-\widehat x^2-\widehat y^2)}{4}\\
 \dfrac{\sqrt7\,\widehat z(2\widehat z^2-3\widehat x^2-3\widehat y^2)}{2}\\
 \dfrac{\sqrt{42}\,\widehat x(4\widehat z^2-\widehat x^2-\widehat y^2)}{4}\\
 \dfrac{\sqrt{105}\,\widehat z(\widehat x^2-\widehat y^2)}{2}\\
 \dfrac{\sqrt{70}\,\widehat x(\widehat x^2-3\widehat y^2)}{4}
 \end{pmatrix}.
$$

在相同实基的 Wigner 表示下，球谐满足旋转协变性与空间反演律：

$$
 \mathbf Y^l(R\widehat{\mathbf r})=D^l(R)\mathbf Y^l(\widehat{\mathbf r}),\qquad
 \mathbf Y^l(-\widehat{\mathbf r})=(-1)^l\mathbf Y^l(\widehat{\mathbf r}).
$$

原语的 `o3_irreps` 和默认 `irreps_out` 为 `1x0e+1x1o+1x2e+...`，`so3_irreps` 提供相同阶数的无宇称声明。

归一化以单位方向为基准。设 $\mathbf Y^l_{\rm component}$ 为上述实基，球面测度为 $d\Omega$（$\int_{S^2}d\Omega=4\pi$），$P_l$ 为满足 $P_l(1)=1$ 的 Legendre 多项式，则

$$
 \mathbf Y^l_{\rm norm}=\frac{\mathbf Y^l_{\rm component}}{\sqrt{2l+1}},\qquad
 \mathbf Y^l_{\rm integral}=\frac{\mathbf Y^l_{\rm component}}{\sqrt{4\pi}}.
$$

在 `component` 约定下，实球谐满足以下基本恒等式：

| 恒等式 | `component` 约定下的写法及用途 |
|---|---|
| 加法定理 | $\sum_{m=-l}^l Y_m^l(\widehat{\mathbf r})Y_m^l(\widehat{\mathbf s})=(2l+1)P_l(\widehat{\mathbf r}\cdot\widehat{\mathbf s})$；取 $\widehat{\mathbf r}=\widehat{\mathbf s}$ 得各阶平方和 $\|\mathbf Y^l\|^2=2l+1$。 |
| 正交性 | $\frac{1}{4\pi}\int_{S^2}Y_m^l(\widehat{\mathbf r})Y_{m'}^{l'}(\widehat{\mathbf r})\,d\Omega=\delta_{ll'}\delta_{mm'}$，决定[网格分析矩阵](grid.md#spherical)的测度与归一化因子。 |
| 球面与实体调和 | $\Delta_{S^2}Y_m^l=-l(l+1)Y_m^l$；实体球谐 $\mathcal Y_m^l(\mathbf r)=\|\mathbf r\|^l Y_m^l(\widehat{\mathbf r})$ 为 $l$ 次齐次多项式且满足 $\Delta_{\mathbb R^3}\mathcal Y_m^l=0$。 |
| 反演与旋转 | $Y^l(-\widehat{\mathbf r})=(-1)^l Y^l(\widehat{\mathbf r})$ 用于校验 O(3) 宇称，$Y^l(R\widehat{\mathbf r})=D^l(R)Y^l(\widehat{\mathbf r})$ 用于校验 SO(3) 等变性。 |

## 求值域与自动微分 {#evaluation}

默认 `evaluation="polynomial"` 以笛卡尔齐次多项式求值，系数表支持 $L=0,\ldots,8$。开启 `normalize_input=True` 时先使用 `torch.nn.functional.normalize`，保留全部前导轴。关闭时得到实体球谐

$$
 \mathcal Y^l(\mathbf r)=\|\mathbf r\|^l\mathbf Y^l(\widehat{\mathbf r}).
$$

零向量经默认单位化仍为零，多项式输出的零阶为相应归一化常数，正阶为零。接近原点时单位化遵循 `F.normalize` 的 epsilon 规则。笛卡尔多项式路线适合需要极点处梯度、位置导数或高阶自动微分的计算。

`evaluation="legendre"` 按[默认角度约定](../nn/edge_frames.md#angle-origins)从物理 $+Z$ 计极角、从 $+X$ 朝 $+Y$ 计方位角。它通过 $z$ 分量、$\phi=\operatorname{atan2}(y,x)$ 和关联 Legendre 递推求值，构造器接受任意非负 $L$。该路线的角度与平方根表达式在极点含导数奇异性。关闭单位化时，实际使用 $\operatorname{clip}(z,-1,1)$ 作为极角余弦，并使用输入的平面方位角，对所有输入按这一角度规则求值，仅在单位球面上与方向球谐定义一致。零向量也按该角度表达式求值。

`phase="real"` 使用上述原生实基。`condon_shortley` 对每个分量乘以 $(-1)^{|m|}$。若以 $S_l$ 表示这个对角符号矩阵，匹配的旋转表示为 $S_lD^l(R)S_l^{-1}$。后续旋转和张量积需采用与所选基匹配的表示矩阵与耦合系数。

输入输出使用相同浮点类型，系数缩放缓冲区随模块迁移到目标设备。运行时按输入精度执行多项式或 Legendre 运算。

## 稀疏阶数、副本与坐标声明 {#embedding}

需要在完整球谐之外指定稀疏阶数、副本复制或坐标系置换（如 `cartesian_order=(2,0,1)` 对齐 e3nn 基）时，使用共享网络组合 [SphericalHarmonicEmbedding](../nn/interactions.md#sh-embedding)。

## API {#api}

::: equitorch.SphericalHarmonics
    options:
      heading_level: 3
