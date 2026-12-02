# 转换与校验

<details open markdown="1">
<summary>页内索引</summary>

[TOC]

</details>

转换对象的数学关系与可执行契约见[转换与验证](../conversion/index.md)。本页列出参数、基底、固定状态和数值核对的定义。

## ContracterConversionPlan

`equitorch/convert/strided.py`

$$
w^\prime_{pc}=s_p w_{\pi(p),c}
$$

该式将 Allegro 来源路径的权重列重排并缩放到目标坐标。$p$ 为目标路径，$c$ 为独立通道，$\pi(p)$ 为对应来源列，$s_p$ 吸收该路径的归一化比例。通道共享时省略 $c$ 轴。

[ContracterConversionPlan API](../conversion/local_potentials.md#equitorch.convert.modules.strided.ContracterConversionPlan)

## CouplingBasisTransform

`equitorch/convert/contraction.py`

$$
B_{\rm target}M=B_{\rm source},\quad\theta_{\rm target}=M\theta_{\rm source},\quad\det M\ne0
$$

$B$ 的每列是一条权重路径的对称多项式系数，$M$ 把来源路径坐标 $\theta$ 映到目标坐标，同时使所表示的多项式不变。$\det M\ne0$ 要求完整参数坐标可逆。即使多项式存在不可观测零空间，也须保留这些参数方向。

[CouplingBasisTransform API](../conversion/contractions.md#equitorch.convert.modules.contraction.CouplingBasisTransform)

## MaceContractionConversionPlan

`equitorch/convert/contraction.py`

$$
B_{\rm eqt}M=B_{\rm MACE},\qquad w_{\rm eqt}=Mw_{\rm MACE}
$$

该式为一个次数及输出副本段匹配 MACE 实际 $U$ 系数与 equitorch 耦合基。$B$ 的列和 $w$ 的路径轴一一对应。$M$ 在输入分量顺序对齐后作用于路径轴，元素表和独立通道轴保持各自含义。

[MaceContractionConversionPlan API](../conversion/contractions.md#equitorch.convert.modules.contraction.MaceContractionConversionPlan)

## JointContractionConversionPlan

`equitorch/convert/contraction.py`

$$
B_{\rm eqt}M=B_{\rm joint},\qquad w_{\rm eqt}=Mw_{\rm joint}
$$

该式把 cuEq 联合多项式的一段路径权重转到 equitorch 的 joint 基，$B_{\rm joint}$ 与 $B_{\rm eqt}$ 分别是同一输入坐标下的系数列。$M$ 只变换该段路径坐标，各段随后按目标顺序拼接，独立通道不参与基混合。

[JointContractionConversionPlan API](../conversion/contractions.md#equitorch.convert.modules.contraction.JointContractionConversionPlan)

## ProjectedContractionConversionPlan

`equitorch/convert/contraction.py`

$$
B_{\rm eqt}M=B_{\rm source},\qquad M=M_{\rm observable}+M_{\rm null},\quad\det M\ne0
$$

$B_{\rm source}$ 已包含来源固定投影对原始权重行的作用，$M_{\rm observable}$ 匹配可观测多项式，$M_{\rm null}$ 把来源参数零空间连接到目标零空间。两项共同保持完整参数坐标的可逆性，不能仅用伪逆丢弃冗余权重方向。

[ProjectedContractionConversionPlan API](../conversion/contractions.md#equitorch.convert.modules.contraction.ProjectedContractionConversionPlan)

## QHNetTPConversionPlan

`equitorch/convert/qhnet.py`

$$
w^\prime_{pc}=\frac{1}{s^{\rm eqt}_p}s^{\rm ref}_{\pi(p)}w_{\pi(p),c}
$$

$p$ 为目标张量积路径，$c$ 为该路径的独立通道，$\pi$ 选择来源对应的路径列。来源实际路径系数与目标 CG 归一化尺度之比乘入权重，使重排后的张量积保持同一输出坐标。

[QHNetTPConversionPlan API](../conversion/orbital_models.md#equitorch.convert.models.qhnet.QHNetTPConversionPlan)

## OrbitalExpansionConversionPlan

`equitorch/convert/qhnet.py`

$$
W^{\prime,L}_{\alpha c}=s_{L\alpha c}W^L_{cuv},\qquad\alpha\leftrightarrow(u,v,L)
$$

$L$ 是两个轨道角动量耦合后的输出阶，$u,v$ 标记左右轨道壳层副本，$\alpha$ 枚举具有该 $L$ 的轨道对耦合副本。该式把来源按输入通道 $c$ 与壳层对存储的权重重排为目标逐阶矩阵，$s$ 吸收两端展开归一化的差异。

[OrbitalExpansionConversionPlan API](../conversion/orbital_models.md#equitorch.convert.models.qhnet.OrbitalExpansionConversionPlan)

## StateEntry

`equitorch/convert/report.py`

$$
x\in\mathbb R^{d_1\times\cdots\times d_k},\qquad x_a\equiv x_b\ \text{(共享别名)}
$$

$d_1,\ldots,d_k$ 为状态张量 $x$ 的形状，$a,b$ 指向同一参数对象的不同注册路径，$\equiv$ 表示对象共享。实数域写法是实值状态的示意。实际元数据还记录整数、布尔或复数 dtype。

[StateEntry API](../conversion/index.md#equitorch.convert.base.report.StateEntry)

## StateTransform

`equitorch/convert/report.py`

$$
\theta^{\rm target}_{J}=T(\theta^{\rm source}_{I})
$$

I 是按调用顺序列出的全部来源状态键，J 是一个完整目标状态键，T 为可执行的张量映射。该映射可合并多个来源张量，参数导数通过 T 的真实自动微分路径回拉。

[StateTransform API](../conversion/index.md#equitorch.convert.base.report.StateTransform)

## ConstantTransform

`equitorch/convert/report.py`

$$
C^{\rm target}_{J}=T(C^{\rm source}_{I})
$$

C 表示固定缓冲区而非可训练参数，I、J 分别标记来源与目标状态键。T 可包含重排、缩放或基变换。涉及非持久缓冲区时，来源数值按规划时保存的独立快照迁移。

[ConstantTransform API](../conversion/index.md#equitorch.convert.base.report.ConstantTransform)

## CacheStateTransform

`equitorch/convert/report.py`

$$
\operatorname{ready}_{\rm target}=\mathbf1_{\text{声明的来源缓存存在}}
$$

指示函数把「规划时来源可选缓冲区的值非 `None`」转换为目标的布尔标志 $\operatorname{ready}_{\rm target}$。若还需迁移缓存值，应另行登记 [ConstantTransform](#constanttransform) 或常规状态映射。

[CacheStateTransform API](../conversion/index.md#equitorch.convert.base.report.CacheStateTransform)

## ConversionReport

`equitorch/convert/report.py`

$$
\mathcal S=\mathcal S_{\rm converted}\cup\mathcal S_{\rm ignored},\qquad\mathcal S_{\rm missing}=\mathcal S_{\rm unsupported}=\varnothing
$$

S 表示需要核对的来源状态集合，converted 与 ignored 分别表示已由映射消费和已按固定状态角色分类的部分。目标还需完整填充或明确生成，并检查训练角色、共享、参数维数及失败项。状态覆盖本身不证明网络数值等价。

[ConversionReport API](../conversion/index.md#equitorch.convert.base.report.ConversionReport)

## ConversionSession

`equitorch/convert/session.py`

这里的校验指完整覆盖、全部映射求值及数值检查，发生于目标首次拷贝前。校验通过后按[标准提交](../conversion/index.md#planning)执行strict加载及缓存状态提交，加载与钩子的边界由该步骤定义。

$$
\theta_{\rm target}^{\rm new}=\begin{cases}T(\theta_{\rm source}),&\text{事务校验通过},\\\theta_{\rm target}^{\rm old},&\text{校验失败}.\end{cases}
$$

$\theta_{\rm target}^{\rm old}$ 与 $\theta_{\rm target}^{\rm new}$ 分别表示提交前后目标参数，T 为会话登记的完整状态映射。分段条件描述首次目标拷贝前的覆盖、映射求值及数值校验边界，不提供目标 load_state_dict 钩子任意失败后的回滚保证。

[ConversionSession API](../conversion/index.md#equitorch.convert.base.session.ConversionSession)

## ChannelwiseTPConversionPlan

`equitorch/convert/tensor_product.py`

$$
w^\prime_p=s_pw_{\pi(p)},\qquad z^{\rm eqt}_{K(p)}=s^{\rm out}_p z^{\rm ref}_{\pi_{\rm out}(p)}
$$

第一式按 π 重排并以 s 缩放路径权重。第二式连接来源与目标输出副本，K 和 π_out 指定各自的输出位置，s_out 为相应输出坐标尺度。生产权重的径向末层和消费输出的后继线性须沿同一副本映射连接。

[ChannelwiseTPConversionPlan API](../conversion/tensor_maps.md#equitorch.convert.modules.tensor_product.ChannelwiseTPConversionPlan)

## PolynomialTPConversionPlan

`equitorch/convert/tensor_product.py`

$$
\sum_p w_p C_p^{\rm source}=\sum_q w_q^\prime C_q^{\rm target},\qquad w^\prime=Mw
$$

C_p 是某个来源权重列乘入的固定双线性耦合系数张量，q 枚举目标对应的系数列。M 作用于权重列轴，使两端加权系数和相同。这是参数坐标映射，不是在样本或表示分量轴上混合输入。

[PolynomialTPConversionPlan API](../conversion/tensor_maps.md#equitorch.convert.modules.tensor_product.PolynomialTPConversionPlan)

## TensorComparison

`equitorch/convert/verification.py`

$$
\delta_{\max}=\max_{n,c}\|x_{n,:,c}-y_{n,:,c}\|_2,\qquad\delta_{\rm mean}=\|\operatorname{mean}_{n,c}(x-y)\|_2
$$

n、c 概括样本及独立通道轴，冒号覆盖一次群作用的全部表示分量。$\delta_{\max}$ 记录最坏表示向量的 L2 误差，$\delta_{\rm mean}$ 先在非表示轴平均差向量再求 L2，二者用于检查局部大误差和平均偏差。

[TensorComparison API](../conversion/verification.md#equitorch.convert.base.verification.TensorComparison)

## VerificationReport

`equitorch/convert/verification.py`

$$
\operatorname{passed}=\bigwedge_{k\in\mathcal K_{\rm checked}}\operatorname{check}_k,\qquad\mathcal K_{\rm checked}\ne\varnothing
$$

$\mathcal K_{\rm checked}$ 是实际完成的检查集合，$\operatorname{check}_k$ 表示其中一项数值比较已满足预算，集合非空才可报告 passed。该标志只描述已执行观测。fully_verified 还按输入、参数及混合导数 scope 和未检查原因判定，并不意味着完整 Jacobian/Hessian 已逐坐标验证。

[VerificationReport API](../conversion/verification.md#equitorch.convert.base.verification.VerificationReport)

## FixedBasisRotation

`equitorch/convert/layout.py`

$$
y^{(l)}_{amc}=\sum_nD^l_{mn}(R_{\rm basis})x^{(l)}_{anc}
$$

$R_{\rm basis}$ 是两套坐标基之间声明的固定正旋转，$D^l$ 是该旋转在实 l 阶表示上的矩阵。m、n 是目标和来源表示分量，a 为基础副本、c 为独立通道。同一矩阵只作用于分量轴。

[FixedBasisRotation API](../conversion/tensor_maps.md#equitorch.convert.base.layout.FixedBasisRotation)

## LinearPath

`equitorch/convert/linear.py`

$$
W^{\rm target}_{J}=sW^{\rm source}_{I}
$$

I 指向来源一条矩阵路径的扁平权重切片，J 指向目标对应的副本行列区间，s 为路径归一化比例。该式概括单条路径的数值对应，来源矩阵的输入/输出轴转置与副本区间嵌入由路径元数据确定。

[LinearPath API](../conversion/tensor_maps.md#equitorch.convert.modules.linear.LinearPath)

## LinearConversionPlan

`equitorch/convert/linear.py`

$$
W^{\rm target}_{lp}=\sum_{q\in\mathcal P_{lp}}s_qP_{q,\rm out}W_q^{\rm source}P_{q,\rm in}^{\mathsf T}
$$

l、p 标记角动量和宇称，q 枚举该表示标签的来源矩阵路径。$P_{q,\rm out}$ 与 $P_{q,\rm in}$ 把各路径的副本行列嵌入目标完整矩阵，$s_q$ 吸收归一化比例。各来源矩阵在统一的输出/输入轴约定下参与求和，原始相反存储顺序需先转置。

[LinearConversionPlan API](../conversion/tensor_maps.md#equitorch.convert.modules.linear.LinearConversionPlan)

## ScalarBilinearConversionPlan

`equitorch/convert/linear.py`

$$
W^{\rm target}_{oij}=s_{oij}W^{\rm source}_{\pi(o,i,j)},\qquad y_{mo}=\sum_{ij}W^{\rm target}_{oij}x_{mi}a_j
$$

m 是等变表示分量，i、o 是输入与输出的实际副本/通道坐标，j 枚举不变标量属性 a。π 与 s 将来源三轴路径参数重排并缩放到目标权重，随后只收缩副本和属性轴，全部 m 分量共享同一映射。

[ScalarBilinearConversionPlan API](../conversion/tensor_maps.md#equitorch.convert.modules.linear.ScalarBilinearConversionPlan)

## QHFlow2

矩阵条件使用实际来源 CG 常量与规范标量投影之间的坐标矩阵 A。

$$
W_{\rm eqt}=\frac{1}{14}W_{\rm ref}A,\qquad
b^l_{\rm eqt}=\frac{b^l_{\rm ref}}{14},\qquad
w^\alpha_{\rm eqt}=\frac{1}{s^\alpha_{\rm eqt}}s^\alpha_{\rm ref}w^{\pi(\alpha)}_{\rm ref}.
$$

最后一式用于 QHNet 带权 TP 的路径置换与实际归一化。
固定 CG 同时按实际状态迁移，满足 $CG_{\rm eqt}=\operatorname{cast}(CG_{\rm ref,stored})$。
该状态参与原生网络严格保存和重载。轨道展开使用外部逐表示 Linear
与固定 Factorize 的现有转换计划。所有学习和冻结参数均保留来源坐标，梯度由映射 Jacobian 回拉。

$W$ 是矩阵条件的线性权重，$b^l$ 是按角阶 $l$ 保存的偏置，$A$ 连接来源的 CG 标量投影与规范矩阵条件坐标。$14$ 是该轨道模板实际使用的路径归一化因子。$\alpha$ 是 TP 路径，$\pi(\alpha)$ 选择与它匹配的坐标，$s_{\rm ref},s_{\rm eqt}$ 为两端的路径尺度。

[QHFlow2 转换 API](../conversion/orbital_models.md#equitorch.convert.models.qhflow2.from_reference)
