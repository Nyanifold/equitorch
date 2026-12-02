# 数学计划、索引执行与自动微分

等变算子由表示及耦合计划确定数学映射，再由执行器处理具体设备、精度和导数调用。构造网络时，先按[表示布局](../irreps/layout.md)连接副本、通道及图行域，再选择原语和所需执行域。这里说明这些原语共用的索引、矩阵作用和多项式执行，以及它们如何保留输入与参数的导数。

## 固定计划与连续输入 {#plans}

表示标签、路径、副本路由、邻接和离散索引在一次连续求导中固定。特征、几何、径向值及外部权重沿其实际计算图参与求导。计划声明的数学系数、来源检查点中的固定数值、学习参数和设备执行缓存具有各自的状态角色。

`RebuildableExecution` 保存执行策略，并通过当前设备与dtype锚点重建后端子模块。`configure_execution` 在已有模块树上配置执行器，保持该模块的参数坐标。深拷贝按模块的复制关系处理参数与计划，并在复制后的锚点上构造执行子模块。派生执行缓冲区为非持久状态，来源固定数值状态是否持久化由其所属模块声明。

### 清理执行缓存 {#cache-clearing}

`equitorch.core.clear_execution_caches(module)` 遍历模块树，调用各子模块提供的 `clear_execution_cache()`。执行策略配置、低秩合并和专家导出共用这一入口。每个缓存的重建时机由持有模块声明。

::: equitorch.core.clear_execution_caches

## 选择、复制与补零的伴随 {#indexing}

固定索引 $i_j$ 定义选择矩阵 $G$，使 $y_j=x_{i_j}$。索引可以重复，逆向传播会把所有读取同一输入位置的贡献相加

$$
 y=Gx,\qquad \delta y=G\delta x,\qquad
 \bar x=G^{\mathsf T}\bar y,\qquad
 \bar x_k=\sum_{j:i_j=k}\bar y_j.
$$

上横线表示输出损失的伴随量。固定选择本身是线性映射，其二阶导数为零，后续损失与几何连接仍可产生非零Hessian。当索引算子自身被声明为指定群的等变映射时，计划须满足 $G\rho_{\rm in}(g)=\rho_{\rm out}(g)G$。局部固定轴下的 $|m|$ 截断保留相应SO(2)作用，全局SO(3)性质则结合几何对齐、局部运算及回升共同判断。逐节点读取、完整副本路由和基置换也按各自的输入输出作用解释。

内部 `gather_axis(value,index,dim=...)` 显式指定读取轴。输入可有任意非零秩，索引为同设备的一维INT32或INT64，输出仅将所选轴长度变为索引数。空索引产生该轴长度为零的结果。`wrap_negative=True` 对负索引加一次轴长，合法负索引范围为该轴的Python索引域。

### 低精度的实际归约

| accumulation | FP16/BF16的读取与反向路线 |
|---|---|
| wide | `torch.gather`，反向沿其 `scatter_add` 规则 |
| input | `index_select` 与 `index_add`，配有显式线性JVP/VJP |
| advanced | 高级索引及其 `index_put` 反向归约 |

其他浮点类型均使用共享gather路线。策略名称对应实际表达式，累加精度由所选算子决定。重复索引的加法顺序可以改变低精度舍入，因此各策略共享数学坐标，数值逐位结果按实际执行比较。

### 唯一位置的覆盖

`overwrite_axis(value,index,updates,dim=...)` 用固定唯一索引覆盖轴上位置，其余位置保持原值。updates的其他轴、设备和dtype须与value一致，所选轴长度为索引数，索引唯一性由调用方计划保证。若 $S$ 将updates嵌入所选位置，$Q=SS^{\mathsf T}$，则

$$
 z=(I-Q)x+Su,\qquad
 \bar x=(I-Q)\bar z,\qquad \bar u=S^{\mathsf T}\bar z.
$$

对齐模块以零张量为基值，用这一覆盖操作将逐副本截断系数嵌入统一保留空间。随后执行声明的逆向矩阵作用，具体布局见[旋转与回升](../primitives/o2_alignment.md#aligned)。

## 共享门的参数归约 {#gates}

令 $k$ 为存储分量，$q(k)$ 为所属副本读取的门组。对于不变门源，纯实门计算 $y_{kc}=x_{kc}\phi(g_{q(k),c})$，因此

$$
 \bar g_{rc}
 =\phi'(g_{rc})\sum_{k:q(k)=r}\bar y_{kc}x_{kc}.
$$

多个副本共享同一门组时，它们对同一个门值求和。通道共享时还沿相应通道归约。`_gating.gate_copy_groups` 准备完整连续的组号，`multiply_by_copy` 复用固定索引展开门值。公共 `Gate` 或实模式 `SO2RealGate` 负责检查前导轴、通道及表示布局，门激活也在公共层执行。

同一表示副本的全部分量共享门，保证门作用与群作用对易。门源的不变性、复模式的实二维乘法及广播形状见[标量门](../primitives/activations.md)。上述伴随求和解释了门共享和低精度索引归约之间的联系。

## 矩阵与特征共同参与的导数 {#matrix-ad}

表示矩阵由几何模块生成，特征作用模块消费其当前数值。以 $y=Dx$ 为例，两端同时变化时

$$
 \delta y=(\delta D)x+D\delta x.
$$

该映射对任意一端单独是线性的，矩阵与特征的混合二阶导数仍可非零。若 $D=D(r)$，几何Hessian还依赖矩阵生成过程的一阶与二阶导数。执行器的可微规则沿已经建立的矩阵依赖继续传播，上游几何策略对该依赖的选择见[边坐标架](edge_frames.md)。

### 融合端点读取与逐边回升 {#aligned}

局部运算的两端须使用同一坐标架。设 $G_e x=[x_{s(e)}\oplus x_{t(e)}]$ 为通道拼接，$P$ 为 `l_major` 到 `m_block` 的固定置换，融合读取与回升分别表达

$$
 y_e=P D_eG_ex,\qquad z_e=A_eP^{\mathsf T}u_e.
$$

$A_e$ 是调用方传入的逆向算子，可以已包含边包络或逆向缩放。$z_e$ 仍是逐边全局特征，后续由共享scatter按接收节点归约。

通用 `torch` 路线使用对齐计划及共享索引。`triton_l2` 路线在固定的 $l=0,1,2$ 三块上融合读取、矩阵乘法和置换

| 输入或输出 | triton_l2形状与含义 |
|---|---|
| nodes、edge_index | `(N,9,C)`、`(2,E)`，节点完整角动量序与两个端点 |
| 正向矩阵 | `(E,9,9)`，消费1×1、3×3和5×5对角块 |
| 局部端点结果 | `(E,9,2*C)`，前C通道为source，后C通道为target |
| 逆向局部值、逆向矩阵 | `(E,9,C_out)`、`(E,9,9)` |
| 逆向全局结果 | `(E,9,C_out)`，沿边行域保留 |

这一路线要求每阶一个基础副本、`L=M=2`、显式通道、dense矩阵和局部 `m_block`。特征与矩阵使用同一CUDA设备、匹配FP32或FP64，相关通道数为正的二的幂。包装层检查端点范围并组织连续存储，完整域由构造与运行时守卫共同确定。

### 前向辅助值与导数图

`_aligned_execution` 将同一对齐计划派发到上述两条路线。Triton前向还返回旋转前或重排后的辅助张量，供普通即时一阶反向读取。辅助输出显式标为不可微。

| 导数调用 | 使用的计算路径 |
|---|---|
| 普通即时反向，未记录导数图 | 融合一阶内核及前向辅助值，端点贡献再归约到节点 |
| 记录导数图或编译反向 | 从保存的原始特征和矩阵重算可微块作用与伴随 |
| 前向AD | 同时计算特征切向和矩阵切向的贡献 |

`_triton_wigner.differentiable` 为正向端点读取及逆向回升提供这些规则。矩阵伴随按每阶块形成特征与上游伴随的外积，块外梯度为结构零。`kernels` 与 `custom_ops` 分别组织融合内核和原生算子注册，使用该包保存的常量索引及独立算子命名空间。

内核来源为本地Fairchem的UMA实现，MIT许可与来源记录随执行包保存。该说明给出实际执行及AD路径，具体设备、精度和编译嵌套范围由对应验证记录确定。模型的配置入口见[UMA执行选择](../networks/fairchem.md#aligned-execution)。

## 副本分组与多体张量程序 {#polynomial}

带权TP的输入副本连接与通道匹配由数学计划独立声明。`GroupedWeightedTP` 将笛卡尔积、三端对齐和两轴积对应第三轴的连接按关系组织，再把相同模式的基础耦合块合入分段多项式。归约结果按输出索引累加至规范系数。

公共TP权重为 `(C,P)` 或 `(N,C,P)`。进入内部执行边界时，权重按路径优先、通道在内展平，特征按声明布局展平。分组执行保存权重列选择和路径尺度比，因此组内张量化与公共参数坐标由同一计划连接。数学路径和环境变量开关见[张量积](../primitives/tensor_product.md#execution)。

### 固定基的逐次数缩并

`BasisContractionProgram` 消费 `ContractionPlan` 的归一化固定基。对次数 $\nu$、输出副本 $k$ 和基路径 $\alpha$，计算

$$
 y^{(k,\nu)}_{nmc}
 =\sum_{\alpha,a_1,\ldots,a_\nu}
 U^{k,\nu}_{a_1\cdots a_\nu,m,\alpha}
 w_{n,k,\nu,\alpha,c}\prod_{j=1}^{\nu}x_{na_jc}.
$$

每个活跃次数及输出副本在构造期生成一个张量收缩程序，输入为逻辑权重 `(N,W)` 与基次序特征 `(N,D*C)`，输出为副本优先的 `(N,D_out*C)`。上层模块负责公共布局、前导轴广播和逻辑权重组装。程序在FP32或FP64数学精度下执行，输出恢复权重dtype。

固定基为非持久执行缓冲区。程序通过形状占位与贪心路径规划生成收缩图，前向直接求值。不可达输出保持完整输出布局，并为声明输入与权重保留二阶结构零连接。固定多体基、冗余坐标及可达子空间见[对称缩并](../primitives/irreps_product.md#contraction)。

### 后端派发与固定坐标

`configure_execution(module,policy="autograd")` 在CPU和CUDA上选择普通张量多项式路径。`auto` 结合设备及算子支持域选择执行器。带权TP的融合执行按所选设备后端组织，对称缩并的 `uniform_1d` 前向还要求适用形状、反向梯度模式关闭以及前向AD未激活。`eval()` 修改模块训练标志，执行器按上述独立条件派发。

`FixedParameter` 表达逻辑权重中的固定坐标，保持Parameter的检查点角色，`requires_grad_` 调用继续保留其冻结标志。其保存值可由加载或显式赋值更新，训练属性与数值状态分别管理。

```python
import torch
from equitorch import ChanneledIrreps, Irreps, SymmetricContraction
from equitorch.core import configure_execution

spec = ChanneledIrreps(Irreps("1x0e+1x1o"), 2)
module = SymmetricContraction(spec, spec, correlation=2).double()
configure_execution(module, policy="autograd")
features = torch.randn(3, 4, 2, dtype=torch.float64, requires_grad=True)
output = module(features)
loss = output.square().sum()
gradient = torch.autograd.grad(loss, features, create_graph=True)[0]
direction = torch.randn_like(features)
hvp = torch.autograd.grad((gradient * direction).sum(), features)[0]
assert output.shape == gradient.shape == hvp.shape == features.shape
```

输入和输出携带同一O(3)直和，通道独立，平方范数损失为不变量。梯度位于输入的对偶表示，方向向量按输入表示共同变换时，HVP具有相同对偶作用。该例沿公共构造和前向入口连接损失与二阶方向导数。

### 来源递归CG基的独立核查 {#reference-basis}

`_mace_cg.U_matrix_real` 是来源递归基的独立构造工具，来源为本地MACE的 `tools/cg.py`。一次调用固定一个次数 $\nu$，递归组合实Wigner-3j耦合，按输出标签返回交替列表 `[irrep,U,...]`。基张量的常见非标量形状为 `(d_out,D,...,D,P)`，输入轴重复 $\nu$ 次，单例轴由实际squeeze规则移除。

component模式在每次耦合乘 $\sqrt{d_{\rm out}}$，norm模式乘 $\sqrt{d_{\rm left}d_{\rm right}}$。次数为4时，中间筛选固定为 `l<12` 的自然宇称集合。函数保留递归路径坐标。有递归候选但无目标标签匹配时，返回来源占位字符串与零张量。整个递归候选集合为空时，首记录读取抛出IndexError。正常多体原语使用 `ContractionPlan` 选择的基，来源基比较与参数映射沿[多体基转换](../conversion/contractions.md)建立坐标关系。

## 标量归一化的连续导数 {#scalar-normalization}

`ScalarLayerNorm` 经 `_layer_norm.scalar_layer_norm` 对不变标量的声明末轴执行归一化。设归约均值为 $\langle\cdot\rangle$，$v=\langle(x-\langle x\rangle)^2\rangle$，$s=(v+\epsilon)^{-1/2}$，$u=s(x-\langle x\rangle)$，则

$$
 \delta u=s\left[\delta x-\langle\delta x\rangle-u\langle u\delta x\rangle\right],
 \qquad \delta y=\gamma\delta u+u\delta\gamma+\delta\beta.
$$

前向调用原生 `F.layer_norm`。普通即时一阶反向使用原生内核的统计与归约，记录导数图、编译反向及JVP从保存的原始输入重建可微统计，保留输入与仿射参数的混合项。FP16/BF16的这一路径在FP32中形成统计，结果按前向dtype恢复。

normalized_shape和epsilon为固定元数据，输入形状及仿射兼容性沿原生LayerNorm契约。高阶表示的统计范围与群作用由[等变归一化](../primitives/normalization.md)声明。随机状态重放、重计算和执行配置的调用时机见[随机正则与重计算](regularization.md#execution)。
