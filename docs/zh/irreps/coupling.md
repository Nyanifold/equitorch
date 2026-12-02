# 耦合选择、副本路径与执行分组

张量积的构造计划确定哪些表示可以耦合、哪些基础副本相连，以及每条权重的坐标。执行器随后将同一计划组织成具体收缩。构造网络或外部权重生成器时，应读取实际路径元数据，使标量输出列与张量积参数列对应。

## 三种编号与标签规则 {#coordinates}

一个输入表示由规范块组成，每块具有 multiplicity。需要区分基础块编号、块内副本编号和规范全局副本编号。`representation_copies(irreps)` 按规范块及块内副本次序返回 `(block,local_copy,irrep_dimension)`，列表位置就是全局副本编号，独立通道另行声明。

`cg_couplings(left,right)` 为 SO(3)/O(3) 标签生成允许的输出

$$
 |l_1-l_2|\le l_3\le l_1+l_2,\qquad
 p_3=p_1p_2\quad\text{对于 O(3)}.
$$

两端须同属 SO(3) 或 O(3)。输出按角动量升序，每个合法阶一个标签。

`o2_couplings`（别名 `so2_couplings`）返回输出表示及独立实分支。

| 输入表示 | 分支 | SO(2) 输出 | O(2) 输出 |
|---|---|---|---|
| `0`、`0` / `0e/o`、`0e/o` | `product` | `0` | `0e`（同宇称）或 `0o`（异宇称） |
| `0` / `0e`、`m`（$m>0$） | `product` | `m` | `m` |
| `0o`、`m`（$m>0$） | `pseudoproduct` | — | `m` |
| 相等且非零（$m=n>0$） | `dot`、`cross`、`sum` | `0`、`0`、`2*m` | `0e`、`0o`、`2*m` |
| 不等且非零（$m\ne n>0$） | `difference`、`sum` | `|m-n|`、`m+n` | `|m-n|`、`m+n` |

各分支的实数公式与归一化见[O(2) / SO(2) 张量积](../primitives/o2_ops.md#tensor-product)。两个零频输出分别拥有独立路径坐标。

## 固定输出与显式选路 {#weighted}

`TensorProductPlan(in1,in2,out,...)` 声明 SO(3)/O(3) 带权路径，`SO2TensorProductPlan` 采用相同层次并增加分支名称。输入输出使用基础表示，`channels=C` 另给独立通道数，须为正整数。

| 计划 | `paths` | `copy_paths` |
|---|---|---|
| SO(3)/O(3) | `(i,j,k)` 规范块编号 | `(I,J,K)` 全局副本编号 |
| SO(2) | `(i,j,k,branch)` | `(I,J,K,branch)` |

省略 paths 时选择全部合法基础耦合。省略 copy_paths 时，在选中基础块间生成三端副本笛卡尔积。显式副本路径必须唯一、在声明域内，并满足基础选路、群与分支规则。最终没有有效路径时构造失败。

模式 uuu、u1u、uu1 规定独立通道的连接，副本连接由路径控制。计划保存 C 和路径数学，实际输入输出通道角色由[张量积模块](../primitives/tensor_product.md#channel-modes)验证。

```python
from equitorch.irreps import TensorProductPlan

plan = TensorProductPlan(
    "2x1", "1x0", "2x1", channels=4, mode="u1u",
    copy_paths=[(0, 0, 1), (1, 0, 0)],
)
assert plan.weight_paths == ((0, 0, 1), (1, 0, 0))
```

SO(3) 的显式基础 paths 保留声明顺序并移除无实际副本路径的基础项，权重列则按规范全局副本三元组排列。SO(2) 的实际权重列按 `(I,J,K,branch)` 排序，paths 汇总为实际使用的规范块与分支。生成权重时使用 `weight_paths` 或 `copy_paths` 的实际顺序。

## 自动独立输出 {#full}

省略 irreps_out 时，计划为每个输入副本对及允许耦合产生独立输出副本，`full=True`。相同输出标签规范合并，但保留各输入对的独立身份。该模式不接受显式 paths/copy_paths，可用 output_filter 选择输出标签。

SO(3) 过滤器采用 Irrep 或标签字符串，SO(2) 采用非负整数频率或 SO2Irrep。`output_blocks` 保存合并前的逐耦合输出块，`irreps_out` 与 `output_layout` 描述规范合并存储。

自动输出的两类计划具有如下元数据约定。

- SO(3) 的 paths 输出编号指向未合并 output_blocks，copy_paths.output_block 指向规范合并输出。
- SO(2) 的 paths 输出编号指向规范合并块，output_blocks 单独保留逐分支原块。

SO(3) 自动输出的 `segment_to_canonical` 给出逐输出副本分段系数到规范 `(m,copy)` 系数的读取索引，固定输出计划的该属性为 None。索引与原始路径表有各自作用，转换来源块序还需结合[布局计划](layout.md#source-order)。

## 路径数据与归一化 {#records}

`ProductCopyPath` 和 `SO2ProductCopyPath` 是不可变记录。共同字段包括两个全局输入副本、全局输出副本、两端基础块及块内副本、输出块与块内副本，以及三端标签。SO(2) 还保存 branch。

对于固定的 SO(3) 角阶三元组 $(l_1,l_2,l_{out})$，耦合张量把两个输入的分量乘积映到输出分量。取本库一致实基与相位下的单位 Frobenius 范数张量 $C^{3j}$，component 参照张量为

$$
 \|C^{3j}\|_F=1,\qquad
 C^{component}=\sqrt{2l_{out}+1}\,C^{3j}.
$$

component 参照中，每个固定输出分量对全部输入分量的系数平方和为一，整个张量的平方范数为 $2l_{out}+1$。O(3) 采用相同旋转耦合张量，宇称由前面的标签规则筛选。

设某个输出副本实际收到 n 条路径，令 $q=C$ 对 uu1，其他模式取一。SO(3) 路径记录的缩放为

$$
 s_{component}=\frac1{\sqrt{nq}},\qquad
 s_{3j}=\sqrt{\frac{2l_{out}+1}{nq}}.
$$

两种参照的最终耦合系数满足 $s_{component}C^{component}=s_{3j}C^{3j}$。路径数和通道求和的归一化按实际选中副本连接计算。

SO(2) 的 `irrep_normalization="component"` 在两端正频时额外乘 $1/\sqrt2$，其余为一。`path_normalization="element"` 再乘 $1/\sqrt{nq}$，两个选项各可设为 none 关闭。最终值保存于 `coefficient_scale`，相对于张量积页定义的原始实耦合公式。

`copy_paths` 是路径记录元组，`weight_paths` 给出对应全局编号。路径数 P 与通道 C 决定每通道带权模块的完整权重数 C*P。自动无权完整乘积也用这些记录组织其独立输出。

## 从连接集合识别收缩结构 {#execution}

`tensor_product_execution_groups(paths)` 按同一基础耦合块及 SO(2) 分支分组，返回 `TensorProductExecutionGroup`。对一组路径的三端副本集合 A、B、T，识别以下结构。

| pattern | 条件与组织 |
|---|---|
| cartesian | 路径为完整 A×B×T |
| aligned | 每条路径在三端各使用一个独立副本，三端一一对应 |
| pair_to_output | A×B 的每对映到唯一输出，输出副本也逐路径唯一 |
| pair_to_first | B×T 与第一端副本建立相同双射 |
| pair_to_second | A×T 与第二端副本建立相同双射 |
| sparse | 保存其余显式连接 |

判定依次尝试 cartesian、aligned、三个 pair 方向，再采用 sparse。双射可含固定排列。副本编号为该基础块内的局部编号，`copies` 给出各端有序副本列表，`path_indices` 把执行张量顺序映回原始权重列，sparse 的 `local_paths` 进一步给出列表位置三元组。

这些分组保持原始数学路径和参数身份，为实际执行器提供批量收缩布局。构造计划持有 Python 元数据，张量缓冲区和可学习参数由消费模块建立。分组开关及执行策略见[运行配置](../nn/regularization.md#execution)。

## API {#api}

::: equitorch.irreps.cg_couplings
::: equitorch.irreps.tensor_product.representation_copies
::: equitorch.irreps.ProductCopyPath
::: equitorch.irreps.TensorProductPlan
::: equitorch.irreps.o2_couplings
::: equitorch.irreps.ProductCopyPathO2
::: equitorch.irreps.TensorProductPlanO2
::: equitorch.irreps.SO2ProductCopyPath
::: equitorch.irreps.SO2TensorProductPlan
::: equitorch.irreps.tp_execution.TensorProductExecutionGroup
::: equitorch.irreps.tp_execution.tensor_product_execution_groups
