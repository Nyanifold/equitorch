# Fairchem eSCN

equitorch 复现 Fairchem 固定提交中的 eSCN 主干、系统能量和直接力读出。整网与 Hydra 命名头共用球面主干。来源的正式入口见 [eSCN 模型定义](https://github.com/FAIR-Chem/fairchem/blob/977a80328f2be44649b414a9907a1d6ef2f81e95/src/fairchem/core/models/escn/escn.py)。

## 图域与输入

原生入口使用显式图。边表的第零行是发送节点，第一行是接收节点。

| 字段 | 形状与用途 |
|---|---|
| `atomic_numbers`、`edge_index` | `(N,)` 原子序数，`(2,E)` 有向边表 |
| `edge_vectors`、`edge_lengths` | 可提供 `(E,3)` 规范边位移和 `(E,)` 或 `(E,1)` 边长 |
| `pos`、`edge_cell_shift` | 缺少预给位移时读取 `(N,3)` 位置和可选笛卡尔周期平移，也可用 `unit_shifts` 和 `cell` |
| `batch`、`natoms` | 能量头使用的 `(N,)` 节点归属和 `(B,)` 图计数 |

规范位移为接收端减发送端加周期平移。主干求边架时使用来源的反方向。转换输入通过来源构图策略生成边表、边长和位移，再交给显式图入口。

## 双端消息与球面更新

每条边先沿通道索引连接两端。设 $X_s,X_t$ 为发送和接收端的全局系数，$R_e$ 为该边的 Wigner-D 旋转，$P_M$ 选择局部保留频率，则共享对齐计算

$$
 P_M R_e [X_s\mid X_t]
 = [P_M R_e X_s\mid P_M R_e X_t].
$$

两端对齐结果分别消费各自的径向门和 SO(2) 权重。对正频率，实、虚两条瓶颈各自执行降维、径向门和升维，再组成复线性结果。两端消息相加后，在各分辨率的球面网格上应用 SiLU，再逆对齐并按接收节点求和。

节点与聚合消息投影到共同球面网格，在采样点上拼接通道并应用三层标量网络，随后恢复各分辨率的系数。首块用结果初始化节点状态，后续各块执行残差相加。多个分辨率可分别声明角动量和局部频率上限。正向与逆向旋转复用共享坐标架，逆旋转和局部网格均使用来源的截断尺度。

## 固定球面采样与任务头

最终节点系数在 $P$ 个固定球面点处求值，各分辨率沿通道拼接为 `sphere_values (N,P,C_total)`。主干同时返回全局节点系数和 `sphere_points (P,3)`。采样向量保留来源的密度权重。

能量头逐点生成标量，先求每个原子的点均值。整网和 Hydra 的 `sum` 头将原子值按图相加，再乘 $0.001$。Hydra 的 `mean` 头直接取原子均值。直接力头逐点输出标量并乘对应采样向量，再沿采样点求均值，返回 `forces (N,3)`。

## 转换与端到端验证

在可导入 Fairchem 固定来源的进程中调用以下入口，`reference` 为加载了权重的来源模型，`data` 为同一来源图。

```python
from equitorch.convert.models.escn import convert_atomic_data, from_reference, verify_conversion

model, report = from_reference(reference)
native_data = convert_atomic_data(data, reference=reference)
outputs = model(native_data)
verification = verify_conversion(reference, model, data, conversion=report)
```

权重转换保留两端及实、虚路径的参数，按各频率的实际分辨率副本顺序重排矩阵。固定采样向量和球谐求值系数从来源状态迁移。验证固定两端的边坐标架随机数，比较原版与原生输出、位置梯度及 HVP。传入转换报告后，另在来源参数坐标比较参数梯度、混合导数及参数 HVP。

## API

::: equitorch.nn.models.escn.ESCN
::: equitorch.nn.models.escn.ESCNBackbone
::: equitorch.nn.models.escn.ESCNHydra
::: equitorch.nn.models.escn.ESCNEnergyHead
::: equitorch.nn.models.escn.ESCNForceHead
::: equitorch.convert.models.escn.from_reference
::: equitorch.convert.models.escn.convert_weights
::: equitorch.convert.models.escn.convert_atomic_data
::: equitorch.convert.models.escn.verify_conversion
