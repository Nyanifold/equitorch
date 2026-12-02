# 权重侧低秩参数化与合并

低秩适配可以在已有等变线性层的参数坐标上添加学习增量。共享组合先合成有效矩阵，再由原有逐表示或 SO(2) 线性层消费，表示变换、特征布局和消息聚合仍由这些算子声明。

## 因子、输出组与共享 {#definition}

`LowRankWeight` 定义

$$
 W_{eff}=W_{base}+sBA,
$$

其中输入宽度为 $I$，秩参数为 $r$，输出组形状为 `output_shape`，令 $O=\prod\mathrm{output\_shape}$。各参数的完整形状为

| 对象 | 形状 |
|---|---|
| 基础与有效矩阵 | `(*batch_shape,*output_shape,I)` |
| 输入基 A | `(*batch_shape,r,I)` |
| 输出因子 B | `(*batch_shape,O,r)` |

所有维数须为正整数，`output_shape` 非空。批次轴为独立参数域，输出组共同使用该批次的输入基 A。例如逐角动量、逐特征组线性使用 `batch_shape=(L+1,)`、`output_shape=(F,O_channel)`，同一角动量的各组共享 A。SO(2) 频率的实部、虚部输出也可放入同一输出组，共享对应输入基。

A 以标准差 $r^{-1/2}$ 的正态分布初始化，B 初始化为零，初始有效矩阵等于基础矩阵。`scale` 为有限 Python 实数，可为零或负值。增量对 A 的初始一阶梯度为零，B 的梯度由实际损失决定。

`delta()` 返回与基础矩阵同形的 $sBA$，`forward(base)` 校验基础形状后求和。`contraction="output_first"` 使用 B、A 收缩，`"input_first"` 按 A、B 的相反输出轴顺序收缩后转置。两种表达式均在权重侧合成矩阵，其浮点执行顺序可影响舍入。

## 安装到已有线性层 {#install}

`parametrize_low_rank(module,name,...)` 将适配器注册到已有的公开 Parameter。基础张量形状须与声明完全一致，且该参数尚无参数化。适配器的设备和 dtype 跟随基础权重。

返回值为已注册 `LowRankWeight`，有效参数仍通过 `getattr(module,name)` 读取。PyTorch 参数路径为

| 路径 | 保存内容 |
|---|---|
| `parametrizations.<name>.original` | 基础权重 |
| `parametrizations.<name>.0.A` | 输入因子 |
| `parametrizations.<name>.0.B` | 输出因子 |

默认 `freeze_base=True` 冻结基础矩阵。设为 False 时保留其已有训练标志。A 和 B 构造为可训练 Parameter，其他参数保持原训练标志，后续微调范围由调用方设置。

```python
import torch
from equitorch.irreps import SphericalLayout
from equitorch.nn import DegreeChannelLinear, parametrize_low_rank, merge_low_rank

layout = SphericalLayout(2, 2)
linear = DegreeChannelLinear(layout, 3, 4, num_focus=2)
adapter = parametrize_low_rank(
    linear, "weight", input_size=3, output_shape=(2, 4),
    batch_shape=(3,), rank=2, scale=1.5,
)
features = torch.randn(5, layout.dim, 2, 3)
output = linear(features)  # (5,9,2,4)
plain = merge_low_rank(linear)
assert torch.equal(plain(features), output)
```

`low_rank_adapter(module,name)` 解析已注册的单个适配器。未参数化时返回 None，存在其他参数化或堆叠时抛出错误。该接口也可读取 ParameterList 的数字成员名称。

适配器保存因子参数，形状、秩、缩放和收缩方式属于构造配置。加载 state_dict 时应先按相同配置建立参数化拓扑。已有编译结果需要按参数拓扑变化重新准备，具有显式缓存钩子的模型可调用共享的 [clear_execution_caches](execution.md#cache-clearing) 清理。

## 显式合并与可训练性 {#merge}

`merge_low_rank(module,inplace=False,trainable=None)` 将当前有效矩阵导出为普通 Parameter，并移除 A/B 参数化。

$$
 W_{merged}\leftarrow W_{base}+sBA.
$$

默认先深拷贝模块树，返回合并副本。`inplace=True` 修改传入树。`trainable=None` 保留各基础矩阵的训练标志，显式 bool 设置合并出的矩阵，其余参数的标志保持原值。原始基础已被冻结时，默认合并矩阵也被冻结。

合并要求每个遇到的参数化均为单个 `LowRankWeight`。在移除参数化前，先收集并校验全部有效权重的有限性。非法的 inplace/trainable 类型、其他参数化或非有限有效权重会在修改目标参数化之前被拒绝。

合并改变参数坐标，保留的是当前有效线性映射。继续训练时应为新参数集合构造优化器，合并前的参数转换报告也须根据新坐标重建。

## 共享参数与缓存 {#sharing}

合并使用基础、A、B 的对象身份以及形状、秩、缩放和收缩配置共同决定合并坐标。

- 基础、因子和配置全部共享时，合并结果继续共享一个 Parameter。
- 仅共享基础而使用不同因子或配置的层生成各自的合并参数。
- 未安装适配器但引用同一基础的普通层保留基础原值与训练标志。
- 数值相等的独立参数保持独立坐标。

工具先保存各有效矩阵快照，再恢复原基础并安装合并参数。对 deepcopy 共享的动态参数化类，先隔离类对象再移除参数化属性，保留原模型与其他副本的可用性。

合并结束后调用模块树中实际提供的 `clear_execution_cache` 钩子。合并缓存清理与[多项式执行策略](regularization.md#execution)分别声明，固定数学计划和可重建后端仍由所属模块管理。

## 等变网络与来源转换 {#conversion}

当基础线性层在每个 irrep 的全部表示分量上共享矩阵时，权重侧低秩增量保持同一连接结构。副本、通道与特征组的划分由该层的权重形状确定，输入基的共享范围由本页形状契约确定。

SeZM 的 SO(3)/SO(2) 适配线性、网格 FFN 和注意力投影可通过这一参数化连接共享算子。转换按实际基础、A、B、缩放、因子轴和训练标志映射，保持来源参数的独立性。来源前向使用的 Python 缩放与检查点折叠缓冲区可能代表不同浮点计算路径，转换及显式合并应匹配所声明的目标行为。

值与输入导数的等价性、A/B 参数梯度及合并后的参数空间分别核对。转换配置与报告见[转换与验证](../conversion/index.md)。

## API {#api}

::: equitorch.nn.LowRankWeight
::: equitorch.nn.parametrize_low_rank
::: equitorch.nn.low_rank_adapter
::: equitorch.nn.merge_low_rank
