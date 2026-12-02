# 对称多项式的耦合基与权重坐标转换

多体缩并的输入分量顺序、耦合基和可训练路径共同定义参数空间。转换先把实际来源系数放到目标输入坐标，再求权重基变换，最后按次数和输出副本登记状态映射。相同输入的交换对称性决定哪些系数可观测，原始参数坐标同时由来源参数化保留。

## 交换输入与系数矩阵 {#coefficients}

CouplingBasisTransform 接收形状 `(D,...,D,d_out,P)` 的实系数张量，前 nu 个等长轴是同一输入的因子，随后为输出分量和路径。degree=nu 的范围为 0..8，输入及输出分量轴为正长度，路径数 P 可为零。

对于同一可交换输入，先取输入轴的置换平均

$$
 U_{sym}=\frac1{\nu!}\sum_{\pi\in S_\nu}\operatorname{Permute}_{\pi}(U),
$$

再展平系数轴，得到来源和目标矩阵 $B_s,B_t\in\mathbb R^{K\times P}$。构造在 CPU FP64 对系数快照求解，调用时参数张量保持其自身 dtype/device。

## 可观测部分与参数零空间 {#nullspace}

目标权重 $w_t=A w_s$ 满足 $B_tA=B_s$。计划要求两端路径数相同，数值多项式秩相同，系数空间可对应，并核对完整 A 的可逆性。

记各矩阵的 SVD 右零空间正交基为 $V_{s,0}$、$V_{t,0}$，实际映射为

$$
 A=B_t^+B_s+V_{t,0}V_{s,0}^{\mathsf T}.
$$

第一项确定可观测多项式，第二项将来源不可观测坐标映射到目标零空间。参数个数仍为 P，数值多项式秩可以小于 P。此处零空间坐标属于原始权重参数化，其状态和导数由同一个 A 处理。

上式中的伪逆及两端右数值零空间按同一阈值截断，奇异值不超过该阈值的方向纳入数值零空间。两端秩采用共同奇异值阈值

$$
 \tau=\max(atol,rtol\max(\sigma_{max}(B_s),\sigma_{max}(B_t))).
$$

系数残差要求 $\|B_tA-B_s\|_F\le atol+rtol\|B_s\|_F$，映射矩阵另须满足 $\sigma_{min}(A)>\max(atol,rtol\,\sigma_{max}(A))$。rank、residual_l2、condition_number 分别记录多项式秩、实际残差与 A 的条件数。P=0 时使用空映射、rank=0、residual_l2=0、condition_number=1。

## 权重形状与可微求值 {#weights}

调用形状为 `(...,P,C)`，最后两轴显式给出路径与独立通道。映射为

$$
 w_{t,qc}=\sum_pA_{qp}w_{s,pc}.
$$

A 在构造时由分离的基系数求得，运行时按权重 dtype/device 转换并执行 einsum。前导样本、元素或特征组轴保留，参数梯度经该真实矩阵的转置回传。

```python
import torch
from equitorch.convert.modules.contraction import CouplingBasisTransform
from equitorch.convert.base.verification import compare_tensor

basis = torch.zeros(2,2,1,3,dtype=torch.float64)
basis[0,0,0,0] = 1
basis[1,1,0,1] = 1
basis[0,1,0,2] = basis[1,0,0,2] = .5
mix = torch.tensor([[1.,.4,.2],[.3,1.2,.1],[.2,.5,1.]],dtype=torch.float64)
source_basis = torch.einsum("...p,pq->...q", basis, mix)
plan = CouplingBasisTransform(source_basis, basis, degree=2)
weights = torch.randn(3,2,dtype=torch.float64,requires_grad=True)
x = torch.randn(4,2,2,dtype=torch.float64)
source = torch.einsum("ijmp,pc,nic,njc->nmc", source_basis, weights, x, x)
target = torch.einsum("ijmp,pc,nic,njc->nmc", basis, plan(weights), x, x)
metric = compare_tensor(source, target, representation_axes=(-2,), atol=1e-12, rtol=1e-12)
```

若第三列与第一列相同，基的多项式秩为二，完整参数映射仍保持三维。

```python
redundant = basis.clone()
redundant[...,2] = redundant[...,0]
source_redundant = torch.einsum("...p,pq->...q", redundant, mix)
redundant_plan = CouplingBasisTransform(source_redundant, redundant, degree=2)
assert redundant_plan.rank == 2
assert torch.linalg.matrix_rank(redundant_plan.matrix) == 3
```

## MACE 的实际 U 系数与输入顺序 {#mace}

MaceContractionConversionPlan 按目标 ContractionSegment 的次数读取来源 U_tensors。来源输入坐标从 coupling_irreps 的原始块序展开为 `(l,p,copy,m)`，目标从 plan.basis_inputs 生成同样坐标标签，再对每个输入系数轴做排列。

来源标量输出补一个分量轴，高阶输出从前置 m 轴移到路径轴之前。由此得到的来源基与目标 normalized=True 的实际段基交给 CouplingBasisTransform。来源 U 为 FP64 时采用 atol=1e-11、rtol=1e-10，其余精度采用 1e-6、1e-5。

该计划处理一个次数/输出副本段，元素权重及前导轴在调用时保留。整个 MACE 转换器负责把该段映射连接到实际参数名、元素表和头部路径。模型连接见[MACE](../networks/mace.md)。

## cuEq 联合基的逐段映射 {#joint}

JointContractionConversionPlan 读取来源单元素 SymmetricContraction 的 etp.polynomial 和 weight。来源 projection=None，目标 basis_mode=joint 并持有内部活跃权重。

来源输入/输出采用 ir_mul，每个原始 term 的实际 multiplicity 为 C，重复 term 可对应多个基础副本。各操作的权重、重复输入和输出角色须为 `(0,1,...,1,2)`，通道模式为 u、每段大小为 `(C,)`，C=1 时也接受全部单位通道已消去的空模式。

实际描述符按次数、输出标签和输出副本聚合系数列。每段重排输入坐标后求稠密基变换，所有来源参数列恰好分配一次。来源 `(1,P,C)` 权重在调用时按段 gather、变换并展平，写入目标 contraction.weights 的活跃坐标。

## 带固定投影的原始参数 {#projected}

ProjectedContractionConversionPlan 处理单元素、固定实数 projection 的来源，目标采用外部权重的 recursive 参数化。设来源原始权重有 P 行，投影矩阵为 `(P,Q)`，实际联合基有 Q 列。来源每个原始参数对应的系数由联合基和投影共同确定

$$
 B^{raw}_{s,p}=\sum_qB^{joint}_{s,q}\,\Pi_{pq}.
$$

每个非零投影行归属于一个次数/输出分组，零投影行补入同组剩余的参数零空间坐标。逐段求可逆映射后，所有 P 行构成一一对应。一般线性相关的来源系数同样经 CouplingBasisTransform 的零空间项处理。

构造时保存投影的 FP64 快照。apply(weights,projection) 核对投影形状、requires_grad=False 及当前值与该快照相同，再映射权重。投影数值变化对应新的数学基，需要重新构造计划。

目标 SymmetricPolynomial 的外层 weights 按原始耦合基是否非零分配活跃递归坐标。原始耦合基为零的非活跃逻辑段由权重提供过程补结构性零；同输入对称化产生的参数零空间继续保留。参数状态、共享和冻结角色在会话中按实际来源核对。次数及宇称域随目标计划声明，详见[对称缩并](../primitives/irreps_product.md)。

## 注册到统一状态会话 {#session}

map_symmetric_polynomial 读取来源包装的 sym_contraction。joint 分支将 source.sym_contraction.weight 映射到 target.contraction.weights，投影分支将来源 weight 与 projection 一起作为 map 的显式输入，生成 target.weights。

convert_symmetric_polynomial 组织 ConversionSession、规划、固定状态分类和最终提交，返回覆盖可训练与冻结参数的报告。来源固定投影和实际描述符定义参与同一参数映射，数值验证按[来源参数坐标](verification.md#parameter-derivatives)检查梯度、混合与 HVP。

下面用单元素 cuEq 原语检验两种匹配参数化。外层 nn.Module 提供注册根，来源数值由实际 sym_contraction 求值。

```python
import torch
from torch import nn
import cuequivariance as cue
import cuequivariance_torch as cuet
from equitorch import ChanneledIrreps, Irreps
from equitorch.nn import SymmetricPolynomial
from equitorch.convert.modules.contraction import convert_symmetric_polynomial
from equitorch.convert.base.verification import verify_module_conversion

spec = cue.Irreps("O3", "2x0e+2x1o")
x = torch.randn(3,8,dtype=torch.float64)*.2
indices = torch.zeros(3,dtype=torch.long)
for projected, mode in ((False,"joint"),(True,"recursive")):
    source = nn.Module()
    source.sym_contraction = cuet.SymmetricContraction(
        spec, spec, 2, 1, layout=cue.ir_mul, dtype=torch.float64,
        math_dtype=torch.float64, original_mace=projected, method="naive",
    )
    target = SymmetricPolynomial(
        ChanneledIrreps(Irreps("1x0e+1x1o"),2), degree=2,
        basis_mode=mode, storage="flat",
    ).double()
    conversion = convert_symmetric_polynomial(source, target)
    verified = verify_module_conversion(
        source, target, x, conversion=conversion,
        reference_forward=lambda module,value: {
            "features": module.sym_contraction(value,indices).unflatten(-1,(4,2))
        },
        target_forward=lambda module,value: {"features": module(value).unflatten(-1,(4,2))},
        outputs={"features": (-2,)}, loss_key="features", energy_is_scalar=False,
        parameter_hvp_projections=3,
    )
    assert conversion.complete and verified.fully_verified
```

## API {#api}

::: equitorch.convert.modules.contraction.CouplingBasisTransform
::: equitorch.convert.modules.contraction.MaceContractionConversionPlan
::: equitorch.convert.modules.contraction.JointContractionConversionPlan
::: equitorch.convert.modules.contraction.ProjectedContractionConversionPlan
::: equitorch.convert.modules.contraction.map_symmetric_polynomial
::: equitorch.convert.modules.contraction.convert_symmetric_polynomial
