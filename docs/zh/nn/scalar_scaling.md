# 标量系数表与表示仿射

模型标定和类型条件读出需要保留缩放、偏移及其真实参数身份。`scale_shift` 提供标量运算，`ScalarScaleShift` 管理共享或查表系数，`AtomwiseAffine` 将其连接到原子字典。对一般 SO(3)/O(3) 特征的减除归一化由 `IrrepsScaleShift` 按表示块约束。

## 乘加、减除与等变条件 {#arithmetic}

共享运算的两种定义为

$$
 y=sx+b\quad\text{(affine)},\qquad
 y=(x-b)/s\quad\text{(normalize)}.
$$

`scale=None` 或 `shift=None` 省略相应运算。affine 允许零缩放，normalize 的除数须按任务保持合法，模块直接执行除法。

`fused=True` 仅用于 affine，并在两个系数均存在时调用 `torch.addcmul(shift,scale,x)`，该路径要求系数为相应张量。其他情况按乘法再加法求值。运算保留实际 dtype 提升和浮点顺序。

对不可约特征应用缩放时，同一副本的全部表示分量须共享同一不变系数，非零偏移只用于平凡表示。通用标量函数直接消费张量与系数，表示约束由上层组合声明。

## 系数表、查询与参数角色 {#tables}

`ScalarScaleShift` 分别保存 scale 和 shift，二者可采用不同查询方式、参数角色与形状。构造时复制实际数值，None 或空张量表示关闭对应系数。

| `scale_mode`、`shift_mode` | 系数读取 |
|---|---|
| `shared` | 直接按 PyTorch 规则向输入广播 |
| `indexed` | 以整数索引选择首轴，零维表先视为一行 |
| `embedding` | 对二维表调用 `F.embedding` |

非空 indexed/embedding 查询的索引须为 `(N,)` INT32 或 INT64 张量，行数与输入首轴一致。仅使用 shared 或关闭系数时，传入索引只校验行形状，其数值不参与运算。indexed 保留表内 Python 负索引语义，embedding 使用非负类型编号。查表后在张量尾部追加单例轴，直到与输入秩相同，再应用运算。因此非标量表的轴需与目标特征显式匹配。

`forward(x,indices=None)` 可先按 `compute_dtype` 转换输入，再读取各系数。结果须与转换后的输入形状完全相同，禁止系数广播引入额外样本或特征轴。输出类型由实际参与运算的张量决定。

| `*_trainable` | 非空系数注册方式 |
|---|---|
| `None` | 持久缓冲区 |
| `True` | 可训练 Parameter |
| `False` | 冻结 Parameter |

空值保存为缓冲区或 None，不创建空学习参数。可训练系数须具有支持梯度的 dtype。冻结 Parameter 与缓冲区的角色分别保留，转换时需核对其身份与训练标志。

```python
import torch
from equitorch.nn import ScalarScaleShift

transform = ScalarScaleShift(
    scale=torch.tensor([2., -1.]), shift=torch.tensor(0.5),
    scale_mode="indexed", scale_trainable=True,
)
x = torch.ones(3, 1)
y = transform(x, torch.tensor([0, 1, -1]))
assert y.shape == x.shape
```

## 原子类型条件仿射 {#atomwise}

`AtomwiseAffine` 读取 `field` 对应的 `(N,1)` 标量，写入 `out_field`，默认覆盖原键。`type_names` 固定模型全局类型顺序，要求唯一且非空。scales 和 shifts 分别接受数值、完整类型名字典或 None。

数值初值在系数可训练时展开为每类型独立坐标，不可训练时保留共享标量。字典必须与全部类型名精确匹配，按 `type_names` 顺序生成表。None 生成关闭该运算的空表。

`type_scalar_table` 返回实际表与查询模式，单个数值坐标采用 shared，其余采用 embedding。`AtomwiseAffine` 使用该函数以 `compute_dtype` 构造系数表，再连接融合 `ScalarScaleShift`。默认计算精度为 FP64。

该组合的 `scales_trainable` 和 `shifts_trainable` 为各自的开关，True 注册可训练参数，False 注册缓冲区。输入已有冻结 Parameter 的低层保持需求可直接使用 `ScalarScaleShift` 声明。

### 字典消费与写回

| 项目 | 实际行为 |
|---|---|
| 读取标量 | `data[field]`，要求 `(N,1)` |
| 类型字段 | `type_key` 默认 `atom_types`，存在时展平并截取前 N 行 |
| 查询要求 | 任一非空系数采用 embedding 时须有合法整数类型编号 |
| 写入 | `data[out_field]`，原位更新同一字典 |
| 返回 | 与输入为同一个字典对象 |

输入类型字段可包含额外 ghost 行，前向仅消费局部标量对应的前 N 行。若提供类型字段但不足 N 行，行数校验失败。全部系数共享或关闭时可省略类型字段。输入转换、查表和仿射计算成功后才写入输出键。

```python
import torch
from equitorch.nn import AtomwiseAffine

readout = AtomwiseAffine(
    "atomic_energy", type_names=["H", "C"],
    scales={"H": 0.0, "C": -1.2}, shifts=0.3,
    scales_trainable=True, shifts_trainable=False,
)
data = {
    "atomic_energy": torch.ones(2, 1),
    "atom_types": torch.tensor([0, 1]),
}
result = readout(data)
assert result is data
assert result["atomic_energy"].shape == (2, 1)
```

## 不可约特征的减除归一化 {#irreps}

`IrrepsScaleShift` 为各字段声明普通扁平 SO(3)/O(3) 表示。输入为浮点 `(N,D)`，每个字段的表示必须非空。`shift_irreps` 与 `scale_irreps` 可选择不同字段，交集字段的表示声明须一致。

偏移只分配给 O(3) 偶标量或 SO(3) 标量副本。声明 shift 的字段必须包含至少一个这样的副本。缩放默认逐基础副本独立，并在全部 m 上共享，`scale_shared=True` 在该字段的全部副本间共享。

$$
 y_{iam}=\frac{x_{iam}-\mathbf1_{l_a=0,\ p_a\ne-1}b_{z_i,a}}{s_{z_i,a}}.
$$

`per_type=True` 时需要唯一非空类型顺序，前向读取 `type_key` 的 `(N,)` 或 `(N,1)` INT32/INT64 类型，设备及行数须与每个输入字段一致，编号须位于 `[0,num_types)`。逐类型模式下，各字段都与同一个类型向量匹配行数。关闭逐类型查询时，系数在所有行共享，不同字段可各自具有独立行数。

令某系数池宽度为 $Q$，shift 的 $Q$ 为合法标量副本数，scale 的 $Q$ 为全部副本数，跨副本共享时为一。实际表形状为

| 配置 | 表形状 |
|---|---|
| 逐类型且 Q>1 | `(T,Q)` |
| 逐类型且 Q=1 | `(T,)` |
| 全局共享且 Q>1 | `(Q,)` |
| 全局共享且 Q=1 | `(1,)` |

公开的 `input_layouts`、`shift_shapes`、`scale_shapes` 给出各字段实际声明。初始表须可重塑到目标形状，默认 shift 为零、scale 为一。`shifts_trainable=True` 或 `scales_trainable=True` 注册可训练 Parameter，False 保存为缓冲区。输出计算精度 `out_dtype` 默认 FP64。

### 多字段与命名

前向先验证全部字段和类型元数据，再计算结果，完成后统一 `data.update(outputs)`。仅 shift 的字段写入 `shift_prefix+key+shift_suffix`，含 scale 的字段写入 `scale_prefix+key+scale_suffix`，同时 shift/scale 时采用后者命名。

返回与输入为同一字典，原字段按最终键名决定是否覆盖。字段计算都消费更新前的输入或该字段的临时 shift 结果。不同声明生成相同输出键时，按实际写入顺序决定最终条目，调用方应选择能区分所需结果的命名。

## 来源标定与组合顺序 {#sources}

NequIP/Allegro 的原子能量仿射与 GGNN 的逐类型缩放可使用共享系数表组合，来源的类型顺序、共享范围、冻结 Parameter 与缓冲区身份、输入精度和融合顺序均属于转换契约。

MACE 的 `ScaleShiftBlock` 采用标量或输出头系数表。`ScaleShiftMACE` 在 interaction 能量求和后缩放和平移，再图归约，并添加未缩放的原子基线。类型和输出头是两个独立索引域，数据准备与来源权重映射见[转换与验证](../conversion/index.md)。

标量标定之后的能量导数随实际计算图传播，零缩放、冻结状态和加性常量会改变哪些参数与物理损失连接。数学运算次序由组合声明，执行后端选择见[随机正则与执行](regularization.md#execution)。

## API {#api}

::: equitorch.nn.scale_shift
::: equitorch.nn.ScalarScaleShift
::: equitorch.nn.AtomwiseAffine
::: equitorch.nn.readouts.scaling.type_scalar_table
::: equitorch.nn.IrrepsScaleShift
