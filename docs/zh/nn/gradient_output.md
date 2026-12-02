# 命名字段的负梯度读出

`GradientOutput` 对字典中已经计算的标量目标求负梯度，将结果写入声明的键。它适合在已有可微计算链末尾暴露某个输入的导数。需要包裹能量前向、施加应变或组织体积归一化时，使用[物理导数读出](physical_readout.md)的组合。

## 数学作用与变换律 {#definition}

设字典标量字段为 $s$，待求导字段为 $x_k$，输出为

$$
 g_k=-\frac{\partial\sum s}{\partial x_k}.
$$

目标张量的全部元素共同求和。导数与相应输入同形。若目标在群作用下不变，输入按 $x'_k=T_kx_k$ 变换，则导数按对偶作用变换

$$
 g'_k=T_k^{-\mathsf T}g_k.
$$

SO(3)/O(3) 的正交实基中，对偶可用相同表示矩阵表达。位置的负梯度是笛卡尔向量，平移不变的目标给出平移不变的梯度，节点置换同步重排节点导数。高阶导数的表示由各被微分轴的对偶作用共同决定。

## 输入输出与键 {#dictionary}

构造器以 `scalar_key`、`keys`、`prefix` 和 `suffix` 声明字典契约。

| 项目 | 实际行为 |
|---|---|
| 读取目标 | 存在至少一个待求导输入时读取 `data[scalar_key]`，默认 `total_energy` |
| 读取变量 | 按 `keys` 顺序消费实际存在的输入字段，缺失字段跳过 |
| 写入字段 | 对非 None 导数写入 `prefix+k+suffix`，默认如 `grad_pos` |
| 返回对象 | 输入字典的浅副本，原有条目继续保留，已写输出覆盖同名条目 |
| 共享张量副作用 | 对实际变量调用 `requires_grad_(True)`，该张量与输入字典共享 |

`keys=None` 或空列表时不读取目标，直接返回浅副本。未连接输入的导数为 `None`，对应输出键保持已有状态。如果需要为未连接输入产生显式零张量，应由调用方声明这一输出策略。

目标可以是 `(...)` 张量，变量可为任意支持自动微分的张量形状。模块按输入的实际图连接求导，表示、物理量及单位由字段定义。

## 自动微分连接与执行模式 {#autograd}

待求导变量必须在产生目标的计算发生时已经启用梯度，并且目标图实际连接到该张量。前向中的 `requires_grad_(True)` 只作用于现有变量状态，已有目标的依赖关系由此前计算决定。变量还须满足 PyTorch 对原位设置梯度属性的要求。

目标须为可微张量。`allow_unused=True` 允许可微目标不依赖某个变量，其对应梯度返回 None。标量目标本身没有自动微分图时，求导会报错。调用应处于允许求导的梯度上下文，模块按当前上下文执行。

`self.training` 决定 `create_graph`。训练模式设置 `create_graph=True`，为可微的导数运算构建计算图。线性目标的梯度可能为无 grad_fn 的常量，继续求导时需处理这一情况。评估模式使用 `create_graph=False`。两种模式均使用 `retain_graph=True`，保留目标图供后续求导。

```python
import torch
from equitorch import GradientOutput

pos = torch.tensor([[1., 2., 3.]], requires_grad=True)
energy = 0.5 * pos.square().sum().reshape(1)
readout = GradientOutput(keys=["pos"])
result = readout({"pos": pos, "total_energy": energy})
assert torch.equal(result["grad_pos"], -pos)  # (1,3)
```

## 共享 VJP 接口 {#vjp}

`scalar_gradients` 提供同一自动微分调用的显式接口。默认求 `scalar.sum()` 对变量序列的梯度，返回值顺序与变量相同。传入 `grad_outputs` 时执行指定种子的 VJP

$$
 g_k=\left(\frac{\partial s}{\partial x_k}\right)^{\mathsf T}v.
$$

`grad_outputs` 的形状须与目标张量一致。一般等变目标按 $s′=Ss$ 变换时，种子须按 $v′=S^{-\mathsf T}v$ 变换，VJP 才遵循输入的对偶作用。固定种子时需核对该收缩是否不变。

调用方明确选择 `create_graph`、`retain_graph` 和 `allow_unused`。该函数返回直接梯度，负号、应变、力、应力和图归约由相应读出组合定义。输入、目标与种子须按该物理任务保留一致的图连接。

## API {#api}

::: equitorch.GradientOutput
    options:
      heading_level: 3

::: equitorch.nn.readouts.physical_readout.scalar_gradients
    options:
      heading_level: 3
