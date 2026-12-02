# eSEN 的局部卷积、谱域/网格非线性与物理读出

eSEN 在全局球面系数中保存节点状态，在消息边坐标中执行 SO(2) 卷积，再用节点归约与前馈残差更新。独立读出消费同一次主干结果，形成能量、直接力、能量导数、去噪向量及张量输出。

来源为固定提交中的 [FAIR-Chem eSEN 源码](https://github.com/FAIR-Chem/fairchem/tree/977a80328f2be44649b414a9907a1d6ef2f81e95/src/fairchem/core/models/esen)。ESENBackbone 对应 eSEN_Backbone，DeNS 主干对应 eSEN_DeNS_Backbone，各物理及 rank-2 头按该提交的实际数值定义组合。

## 显式图与节点表示 {#inputs}

| 输入字段 | 形状与消费 |
|---|---|
| pos、atomic_numbers | `(N,3)`、`(N,)`，原子序数直接查嵌入表 |
| edge_index | `(2,E)`，第零行为 source、第一行为 target |
| batch、natoms | `(N,)`、`(B,)`，节点归属及显式图数 |
| cell、unit_shifts | 有晶胞时为 `(B,3,3)`、`(E,3)`，晶格平移按第二端点定义 |

节点特征为 `(N,(L+1)^2,C)`，每阶 0..L 一个基础副本，C=sphere_channels。消息边在本模型中使用规范位移的负方向

$$
 v_e=r_{source(e)}-r_{target(e)}-s_eA_{batch(source(e))}.
$$

edge_distance 为 `(E,)`，edge_distance_vec 为上述 `(E,3)` 向量，消息归约到 target。拓扑在前向前显式准备，边长需非零，元素编号及表上界由输入准备与实际嵌入表匹配。框架输入入口见[图与来源字段](../conversion/input_fields.md)。

主干先浅复制输入字典，在工作字典中写当前几何、node_embedding、displacement、orig_cell、edge_distance 和 edge_distance_vec。梯度模式对原位置张量启用 requires_grad，其状态沿输入引用生效。

## 边坐标与导数策略 {#frames}

EdgeFrame 对全部 L 生成正/逆表示矩阵，局部保留范围由后续 M 投影确定。global_basis=canonical 将来源坐标基合入几何架，节点系数采用本包规范实基。

主干使用 sampled_cartesian 基础架。direct_forces=True 时设 gradient_mode=detached，False 时设 gradient_mode=masked。后者保留来源的旋转导数及近极点掩码行为。ESENModel 的 gradient 构造同步设置 masked，普通与 DeNS 模型使用同一构造路径。

随机横向架每次求值产生，完整局部操作的规范变换、M 截断及近极点规则按共享几何页解释。位移、表示矩阵及其数值精度见[边坐标架](../nn/edge_frames.md)。

## 距离、类型和轴对称初始化 {#embedding}

类型嵌入只初始化 l=0。边标量拼接距离基和两端类型嵌入，宽度为 num_distance_basis+2*edge_channels。sphere_channels、edge_channels 和 hidden_channels 分别控制节点、边标量及非线性隐藏宽度。

GaussianSmearing 持久保存来源中心和指数系数。EnvelopedBesselBasis 采用无量纲可训练频率及 p=5 包络，正距离公式为

$$
 R_n(r)=c(r)\sqrt{2/r_c^3}\,\frac{\sin(\omega_n r/r_c)}{r/r_c}.
$$

该包装的零距离商采用来源未定义分支。use_envelope 还控制轴对称初始化及消息输出上的包络乘法，径向基自带包络按其自身定义计算。

EdgeDegreeEmbedding 用径向网络生成每阶 m=0 系数，逆旋转为全局增量，除以固定 rescale_factor=5 后按 target 求和并加到初始节点。旋转和轴对称提升复用共享原语。

## 双 SO(2) 消息与节点前馈 {#blocks}

每层的两个预归一化残差为

$$
 u=x+\operatorname{Edgewise}(\operatorname{Norm}_1(x)),\qquad
 y=u+\operatorname{Atomwise}(\operatorname{Norm}_2(u)).
$$

Edgewise 拼接两端节点，旋转并限制到 m_block 局部系数。频率 m 的副本数为 L-m+1，独立输入通道为 2*C。ESENSO2Convolution 的第一层用径向标量调制输入，再执行共享复线性，第二层将隐藏通道映射回 C，逆旋转后归约。

act_type=gate 使用 SphericalGate，额外零频输出为各高阶生成门，标量另做激活。act_type=s2 通过 SphericalGridActivation 在局部网格求值，并以独立标量分支替换 l=0。

mlp_type=spectral 使用两层逐阶线性和全局标量生成的门。mlp_type=grid 使用三层无偏置通道 MLP 及两次 SiLU，经全局球面投影和回投影计算。GridOperation 将实际 m_block/l_major 次序及来源固定系数基吸收进声明的路由和矩阵。

normalization 的 layer_norm、layer_norm_sh、rms_norm_sh 分别选择共享 SphericalNorm 的 degree、higher、all 统计。网格非线性的有限采样误差与谱域运算分别按各自对称性契约解释，见[网格](../primitives/grid.md#quadrature)及[归一化](../primitives/normalization.md)。

无消息边时主干跳过残差块，初始嵌入经最终归一化返回。activation_checkpointing=True 对块使用非重入重计算。

## 能量、直接力和几何导数 {#readout}

ESENReadout 持有独立能量/力头，消费已计算的主干字典。ESENModel 注册 backbone 并连接同一读出。

| mode | 返回物理量 |
|---|---|
| energy | 节点标量 MLP 按图归约的 total_energy |
| direct | total_energy 与 l=1 线性恢复的物理 forces |
| force | l=1 直接 forces |
| gradient | total_energy，以及按 regress_forces/regress_stress 配置的几何导数 |

所有模式返回 node_embedding。total_energy 为 `(B,)`，forces 为 `(N,3)`，stress 为行优先 `(B,9)`。reduce=sum 或 mean 对应图求和或除以 natoms，gradient 模式要求 sum。

导数力及应力定义为

$$
 F=-\partial E/\partial r,\qquad
 \sigma_b=|\det A_b|^{-1}\partial E/\partial\epsilon_b.
$$

应变以对称 displacement 作用于位置和晶胞，体积保留实际晶胞的 AD 路径。应力分支需要有效 cell 和应变计算图，并同时返回其位置导数力。主干及读出在 regress_forces 启用的 gradient 路径内打开梯度环境。

create_graph 由读出头的 training 状态决定，普通求值的 autograd.grad 会消费相应计算图。共享主干的后续导数目标及多个导数头按这一图寿命组织。

```python
import torch
from equitorch.processing import ase_neighborlist
from equitorch.convert.base.graphs import atomic_geometries
from equitorch.nn.models.esen import ESENBackbone, ESENModel

data = atomic_geometries({
    "pos": torch.tensor([[.1,.2,.3],[.9,-.1,.4],[-.3,.8,-.2]]),
    "atomic_numbers": torch.tensor([1,6,8]),
},r_max=3.,neighborlist=ase_neighborlist)
backbone = ESENBackbone(
    max_num_elements=10,sphere_channels=2,hidden_channels=3,
    lmax=1,mmax=1,edge_channels=3,num_distance_basis=4,num_layers=1,
    act_type="gate",mlp_type="spectral",regress_stress=True,
)
model = ESENModel(backbone,mode="gradient")
result = model(data)
assert result["total_energy"].shape == (1,)
assert result["forces"].shape == (3,3)
assert result["stress"].shape == (1,9)
```

## DeNS 的输入条件与输出选择 {#denoising}

ESENDeNSBackbone 在 denoising_pos_forward=True 时读取物理 forces `(N,3)`，对单位力方向求 component 球谐，乘力模长/sqrt(3)，可选 noise_mask 在逐阶线性之前作用。初始节点增量为

$$
 \Delta x_i=\operatorname{SO3Linear}\!\left[M_i\frac{\|f_i\|}{\sqrt3}Y(\widehat f_i)\right].
$$

普通模式向该线性输入零，l=0 偏置按实际层定义存在。noise_mask 使用 `(N,)` 布尔张量，以便输出选择与其按位补集一致。

ESENDeNSReadout/Model 增加独立 l=1 去噪头。去噪位置模式有 mask 时返回 M*f_denoise+(1-M)*f_physical，无 mask 时返回全去噪向量；普通模式使用物理分支。gradient 去噪位置模式的 energy 在求导前乘零，返回的能量及相应物理导数按该图计算。denoising_pos=False 对应按来源配置关闭该独立头。

## 可选 rank-2 数值定义 {#rank2}

ESENRank2Head 将分离的边球谐先经 sphharm_norm，再与目标节点或两端节点拼接特征收缩，标量 LayerNorm 后形成边标量通道。分解模式将该通道分别送入标量 MLP 与按五个四极矩分量处理的 MLP，经节点均值及图归约生成 `(B,1)` 和 `(B,5)`，再由 SymmetricTensorReadout(execution=factorized,coefficient_basis=cyclic) 重建 `(B,9)`。

非分解模式以边位移外积的九个分量与标量通道相乘，再执行来源分量 MLP 及归约，返回 `(3*B,3)`。edge_level_mlp 决定 MLP 在节点聚合之前或之后，extensive 选择图 sum/mean，分解且 extensive 时还除以 avg_num_nodes。

旋转会混合四极矩的五个 m 分量，而逐分量通道 MLP 的作用一般满足 $g(D^2(R)q)\ne D^2(R)g(q)$。因此该非线性的输出通常失去原四极矩作用律，九个笛卡尔分量分支也受同一交换关系约束。线性 Factorize 重建的等变性以其输入系数遵循对应表示律为前提。

球谐求值后的 detach 将该角向值作为后续 AD 常量，分离这一处的几何导数连接。它属于导数图定义，逐分量非线性则解释上述前向旋转缺陷。

返回键为 output_name，分解时另返回 output_name+'_isotropic' 和 output_name+'_anisotropic'。

## 共享主干的具名多头 {#hydra}

ESENHydraModel 只计算一次主干。ESENReadout 类头读取工作字典，其他张量头通过 `(prepared,prepared)` 消费数据与嵌入。读出结果中的 total_energy 在 Hydra 中改名为 energy，节点隐藏字段在该物理头结果中移除。

pass_through=False 返回 `{head_name: output_dict}`，True 按头注册顺序展开输出，后执行头覆盖同名字段。各头持有独立参数，主干字段及导数图按共享读出顺序复用。

## 来源状态与验证范围 {#conversion}

equitorch.convert.models.esen 的 from_reference 根据实际来源配置创建主干、物理头、DeNS 或 Hydra 组合，并迁移训练/冻结状态。标量网络、SO(2) 卷积、网格固定矩阵、归一化与 rank-2 参数通过通用会话计划连接。输入/输出准备保留当前几何及物理 XYZ 字段，规范节点系数与来源基的换算按头类型声明。

独立径向/局部块、完整模型工厂、具名多头的正常调用及来源输出准备见[径向卷积与多头模型转换](../conversion/esen_models.md)。

谱域结构、有限网格近似及来源分量非线性分别核对数值与对称性，输入/参数导数范围通过 VerificationReport 声明。来源有限球面网格、rank-2 和高阶 AD 的实际边界随所验证配置记录，方法见[数值验证](../conversion/verification.md)。

## API {#api}

::: equitorch.nn.models.esen.ESENBackbone
::: equitorch.nn.models.esen.backbone.EdgeDegreeEmbedding
::: equitorch.nn.models.esen.blocks.normalization
::: equitorch.nn.models.esen.ESENBlock
::: equitorch.nn.models.esen.blocks.Edgewise
::: equitorch.nn.models.esen.blocks.GridOperation
::: equitorch.nn.models.esen.ESENSO2Convolution
::: equitorch.nn.models.esen.radial.GaussianSmearing
::: equitorch.nn.models.esen.EnvelopedBesselBasis
::: equitorch.nn.models.esen.ESENReadout
::: equitorch.nn.models.esen.ESENModel
::: equitorch.nn.models.esen.ESENHydraModel
::: equitorch.nn.models.esen.ESENDeNSBackbone
::: equitorch.nn.models.esen.ESENDeNSReadout
::: equitorch.nn.models.esen.ESENDeNSModel
::: equitorch.nn.models.esen.ESENRank2Head
