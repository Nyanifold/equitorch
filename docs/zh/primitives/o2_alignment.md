# O(2) 群作用与 O(3)↔O(2) 对齐

本页汇总二维正交/旋转群 $O(2)/SO(2)$ 的表示作用原语，以及将全局 $O(3)/SO(3)$ 表示对齐到局部 $O(2)/SO(2)$ 表示的边界重排与旋转投影算子。

## O(2) / SO(2) 二维正交群作用 {#o2-action}

对任意二维正交矩阵 $Q\in O(2)$（`(..., 2, 2)`，`cos/sin` 顺序），按 $s = \det Q \in \{+1, -1\}$ 与 $\phi = \operatorname{atan2}(Q_{10}, Q_{00})$ 分解为：

$$
\rho_{0e}(Q)=1,\qquad \rho_{0o}(Q)=s,\qquad
\rho_m(Q)=\begin{pmatrix}\cos(m\phi)&-s\sin(m\phi)\\\sin(m\phi)&s\cos(m\phi)\end{pmatrix}\quad(m>0).
$$

`RepresentationMatrixO2` 构建分块对角矩阵 `(..., D, D)`，`RepresentationActionO2` 直接将 $Q$ 作用于 `(..., D)` 或 `(..., D, C)` 特征；若输入为 `SO(2)` 表示且 $\det Q < 0$ 则直接报错。

## 纯 O(3)↔O(2) / SO(3)↔SO(2) 重排 {#remapping}

`O3ToO2` 与 `O2ToO3`（别名 `SO3ToSO2`、`SO2ToSO3`）在 $l$-主序与局部 `IrrepsO2` 块序之间执行索引重排。
- **$SO(2)$ 模式**：纯索引置换（正频按先 `+m` 余弦、后 `-m` 正弦）。
- **$O(2)$ 模式**（当目标或来源为 `"o2:..."` / 含 `0e`/`0o` 的 `IrrepsO2`，或在 `O3ToO2` 传 `o2=True`）：
  - $m=0$ 按相对自然宇称符号 $s_0 = p(-1)^l \in \{+1, -1\}$ 拆分为 `0e`（$s_0=+1$）与 `0o`（$s_0=-1$）；
  - $m>0$ 对 $s_0=-1$ 的二维块执行 $J$-twist（索引交换 `(+m, -m)` 并乘符号掩码 `(-1, +1)`，即 $(u_c, u_s) = (-\tilde{x}_{-m}, \tilde{x}_{+m})$），使所有 $m>0$ 块统一到标准 $O(2)$ 表示下；`O2ToO3` 执行严格可逆的逆置换与 $J^{-1}$ 还原。

## 局部旋转对齐、保留频率与逆提升 {#aligned}

`O3ToO2Aligned` 与 `O2AlignedToO3`（别名 `SO3ToSO2Aligned`、`SO2AlignedToSO3`）组合 $\det R = +1$ 的 $SO(3)$ 对齐旋转 $D^l(R)$（`dense`/`packed`/`full` 格式）与局部频率截断重排；开启 `o2=True` 时在重排阶段同步完成 `0e`/`0o` 拆分与 $J$-twist，从而严格保持全局 $O(3)$ 等变性。

`lift_zonal(radial, inverse, alignment)` 将 `(..., Z, C)` 局部零频径向系数填零提升并逆旋转回全局 `(..., D, C)`。

## API {#api}

::: equitorch.RepresentationMatrixO2
    options:
      heading_level: 3

::: equitorch.RepresentationActionO2
    options:
      heading_level: 3

::: equitorch.core.representation_from_matrix_o2
    options:
      heading_level: 3

::: equitorch.O3ToO2Aligned
    options:
      heading_level: 3

::: equitorch.O2AlignedToO3
    options:
      heading_level: 3

::: equitorch.O3ToO2
    options:
      heading_level: 3

::: equitorch.O2ToO3
    options:
      heading_level: 3

::: equitorch.SO3ToSO2Aligned
    options:
      heading_level: 3

::: equitorch.SO2AlignedToSO3
    options:
      heading_level: 3

::: equitorch.SO3ToSO2
    options:
      heading_level: 3

::: equitorch.SO2ToSO3
    options:
      heading_level: 3

::: equitorch.nn.lift_zonal
    options:
      heading_level: 3
