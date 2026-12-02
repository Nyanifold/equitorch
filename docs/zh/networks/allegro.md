# Allegro 的边张量轨迹、中心环境与标量读出

Allegro 为每条有向中心–邻居边维护等变张量和不变标量状态。以同一中心为条件聚合的环境与该边张量反复耦合，每层产生的偶标量共同进入边能量读出。消息的中心归约、张量积和标量网络分别复用共享聚合、TensorProduct 与标量 MLP。

来源为 [Allegro 模型工厂](https://github.com/mir-group/allegro/blob/8bd074c87645b3f0c3c0cd45c73db3fea4eb270f/allegro/model/allegro_models.py) 和 [Allegro 网络组件](https://github.com/mir-group/allegro/tree/8bd074c87645b3f0c3c0cd45c73db3fea4eb270f/allegro/nn)，图几何、归一化、模型工作字典和物理导数组合使用共享 NequIP 设施。AllegroModel 声明自然宇称球谐及隐藏表示集合，FullAllegroModel 连接实际各阶段，返回 GraphModel。

## 图方向、物种与多条特征链 {#inputs}

| 输入或中间字段 | 形状与作用 |
|---|---|
| pos、atom_types | `(N,3)`、`(N,)`，位置与模型全局物种编号 |
| edge_index | `(2,E)`，第零行为接收中心，第一行为发送邻居 |
| cell、unit_shifts | 共享或逐图晶胞及 `(E,3)` 晶格平移 |
| batch、ptr | `(N,)`、`(B+1,)`，批次归属及显式图边界 |
| edge_vectors、edge_lengths | `(E,3)`、`(E,1)`，由当前几何或所选入口的缓存得到 |
| norm_length | `(E,1)`，按全局或边类型截断归一化的距离 |
| edge_embedding | `(E,S_in)`，两体不变量 |
| edge_attrs | `(E,D_sh)`，每个球谐块一基础副本 |
| edge_features | 初始/层内为 `(E,D_k,C)`，最终为 `(E,S*(K+1))` |

K=num_layers，C=num_tensor_features，S=num_scalar_features，D_k 是该层实际保留基础表示的维数。球谐与张量共享表示维度，标量宽度独立。每阶/宇称的基础副本与独立 C 在构造期声明，标量输入使用扁平偶标量或 SO(3) 标量表示及 C=1。

位移为 r_neighbor-r_center 加晶格平移，环境和原子边能量都归约到 edge_index[0]。物种表、图方向和周期字段由[输入准备](../conversion/input_fields.md)确定，明确的来源方向见[边约定](../nn/edge_frames.md)。

## 两体径向与化学标量 {#scalar-embedding}

TwoBodyBesselScalarEmbed 将 norm_length=x 送入 sinc 径向编码和多项式包络，再由 ProductTypeEmbedding 连接中心/邻居的类型表

$$
 R_n(x)=b_n\frac{\sin(\pi b_nx)}{\pi b_nx}c(x),\qquad
 s_e=[E_c(Z_c)\oplus E_n(Z_n)]\odot WR(x).
$$

b_n 初值为 1..num_bessels，可为参数或固定缓冲区。模块 r_max 与物理截断一致，包络按 cutoff(x*r_max) 求值。ProductTypeEmbedding 的两端嵌入各占输出一半，因此 initial_embedding_dim 为偶数，整网默认 Bessel 化学嵌入的输出宽度也受此约束。

ProductTypeEmbedding 优先消费已给 edge_type `(2,E)`，缺少时从 atom_types/edge_index 提取，写入所声明标量字段并按需补 edge_type。irreps_in 在构造时提供不变径向输入宽度。

TwoBodySplineScalarEmbed 使用有向类型类号 c=type_center*T+type_neighbor，调用 PerClassSpline。各类持有 `(C_out,num_splines)` 权重，有限支撑余弦窗按声明的 lower/upper/frequency 求值

$$
 y_{ec}=\sum_s W_{class(e),c,s}\psi_s(x_e).
$$

独立 PerClassSpline 消费 `(E,1)` 距离和 `(E,)` 类号，返回 `(E,C_out)`。来源窗口定义和固定数值状态见[径向函数](../primitives/radials.md)。

## 球谐基与初始张量 {#tensor-embedding}

TwoBodySphericalHarmonicTensorEmbed 以 component 归一化的单位方向球谐形成 tensor_basis，通过无激活标量投影生成 MakeWeightedChannels 的权重

$$
 X_{edc}=Y_d(\widehat v_e)w_{e,copy(d),c}.
$$

模块使用 cartesian_order=(2,0,1) 与所声明输入宇称。张量基为 `(E,D_sh)`，输出张量为 `(E,D_sh,C)`，几何和标量两条输入链在同一边行上匹配。weight_individual_irreps=True 时，权重按 `(channel,canonical_copy)` 展平为 `(E,C*num_copies)`；False 时为 `(E,C)`，各基础副本共享通道权重。

MakeWeightedChannels 通过展开视图与纯 Gate 缩放系数。独立副本分支使用构造时张量精度的 alpha，共享分支按 Python alpha 作用于基值。

TwoBodySphericalHarmonicTensorEmbed 与 TwoBodySplineScalarEmbed 的输出 dtype 策略在构造时读取默认精度，参数 .to(...) 后该声明仍按其自身策略生效。按目标输出精度构造模块，并为比较明确来源布局。

## 中心环境与逐通道张量积 {#tensor-track}

Allegro_Module 首先将两体标量投影为初始 S 个标量及环境权重。每层用当前权重调制固定张量基，按中心聚合并乘固定平均邻居数的逆平方根

$$
 A_{idc}^{(k)}=\bar N_i^{-1/2}\sum_{e:center(e)=i}
       Y_d(\widehat v_e)w_{e,copy(d),c}^{(k)},\qquad
 X_e^{(k+1)}=\operatorname{Contracter}(X_e^{(k)},A_{center(e)}^{(k)}).
$$

环境为 `(N,D_sh,C)`，临时展平写 node_features_allegro_env `(N,D_sh*C)`，邻居归一化再按原轴恢复。归一化读取或生成 feature_norm_factor `(N,1)`，调用方提供缓存时其值、精度及设备须对应当前图和统计。avg_num_neighbors 是必需的正统计量，可为全局标量或与 type_names 对齐的完整逐类型字典。

Contracter 的两个基础输入可以有不同 irreps，但独立通道 C 完全对齐，使用带显式 copy_paths 的加权 uuu TensorProduct。第二输入按 idxs 从节点读取，输出为 `(E,D_out,C)`。instructions 指定来源基础块三元组，每个构造块的 multiplicity 为 1，重复标签经 IrrepsOrderPlan 变成独立规范副本。

path_channel_coupling=True 为每个通道/路径保存 `(C,P)` 参数，False 保存 `(P,)` 并共享至所有通道。重复指令保留独立参数，执行时汇入同一数学路径。component 归一化采用共享 CG，None 再按输出维数缩放为单位 Wigner-3j。原始块序、规范副本与参数顺序由同一计划连接。

## 标量累积与实际表示路径 {#latent}

各层只从张量输出的首个 0e 块提取 C 个不变量，与所有既有标量拼接，再经该层 latent MLP 产生 S 个新标量及所需下一层环境权重

$$
 (s^{(k+1)},w^{(k+1)})=
 \operatorname{Latent}_k([s^{(0)},\ldots,s^{(k)},X^{(k+1)}_{0e}]).
$$

第 k 层 latent 的输入宽度为 S*(k+1)+C，末层只输出 S。返回的标量链拼接为 `(E,S*(K+1))`，写 scalar_out_field，整网默认该字段为 edge_features。

非末层允许的 tensor_track_allowed_irreps 先按正向可达性筛选，再按末层偶标量的依赖反向裁剪。tps 中的实际表示给出逐层 D_k，末层仅为 0e。首层环境投影使用传入 latent 工厂的默认构造，各迭代 latent 使用 latent_kwargs。

AllegroModel(parity=True) 允许最高阶以内的两种宇称中间块，False 将中间表示限制为自然球谐宇称。两个选项均以 O(3) 的自然宇称球谐输入。中间张量可包含奇标量路径，标量 latent 消费的量为 0e。

## 边能量、原子仿射与几何导数 {#readout}

无偏置标量读出将累积特征映射为 edge_energy `(E,1)`。EdgewiseReduce 按中心求和，再用同一平均邻居统计缩放并除以 sqrt(2)

$$
 e_i=\frac{1}{\sqrt{2\bar N_i}}\sum_{e:center(e)=i}e_e,\qquad
 E_b=\sum_{i\in b}[a_{Z_i}e_i+b_{Z_i}+e_i^{pair}].
$$

AtomwiseAffine 逐类型乘 scale 后加 shift，二者分别注册其可训练性。可选已构造 pair_potential 在类型仿射之后添加原子贡献，最终按图求和。EdgewiseReduce 也可单独选择 mean，或对明确不变标量使用 min/max；空覆盖的 min/max 返回相应正/负无穷。

FullAllegroModel 返回 GraphModel(ForceStressOutput(energy_model))，能量网络注册路径为 model.func。GraphModel 按白名单构造工作字典，子模块在工作字典原位写字段。输出包含 atomic_energy `(N,1)`、total_energy `(B,1)` 及所选择的物理导数。

位置力分支按 pos 计算 forces `(N,3)`，应变分支返回 virial `(B,3,3)`，有 cell 时 stress 为 `(B,3,3)`，无 cell 时为空张量。原始位置须启用梯度，带 batch 的应变路线提供 ptr。预计算 edge_vectors 选择边导数入口，能量或位置力调用通过 model_input 清理几何缓存，使当前位置参与求值。具体图寿命、字段恢复和应力定义见[物理读出](../nn/physical_readout.md#strain)。

```python
import torch
from equitorch.data import SpeciesTable
from equitorch.convert.models.allegro import convert_atomic_data,model_input
from equitorch.nn.models.allegro import AllegroModel

data = convert_atomic_data({
    "pos":torch.tensor([[.1,.2,.3],[.9,-.1,.4],[-.3,.8,-.2]]),
    "atomic_numbers":torch.tensor([1,6,1]),
},r_max=3.,species=SpeciesTable((1,6)))
model = AllegroModel(
    l_max=1,r_max=3.,type_names=["H","C"],num_layers=2,
    num_scalar_features=4,num_tensor_features=2,avg_num_neighbors=2.,
    scalar_embed_mlp_hidden_layers_width=4,allegro_mlp_hidden_layers_width=4,
    readout_mlp_hidden_layers_width=4,
)
graph = model_input(data)
graph["pos"].requires_grad_(True)
result = model(graph)
assert result["total_energy"].shape == (1,1)
assert result["forces"].shape == (3,3)
```

## 来源参数与输入/输出连接 {#conversion}

equitorch.convert.models.allegro 提供 convert_atomic_data、model_input、reference_input、convert_weights、convert_output 及 verify_conversion。完整转换对标量网络、类型仿射、球谐、环境权重和 Contracter 路径逐项登记，ContracterConversionPlan 连接来源块序、规范副本及参数列。

来源 strided 张量为 `(E,C,D)`，本机张量为 `(E,D,C)`，输入/输出存储通过明确布局变换比较。来源 edge_cell_shift 是晶格坐标，本机同名规范字段是笛卡尔偏移，相应输入适配保留实际几何。范围和来源坐标参数高阶比较见[转换验证](../conversion/verification.md)。

## API {#api}

::: equitorch.nn.models.allegro.AllegroModel
::: equitorch.nn.models.allegro.FullAllegroModel
::: equitorch.nn.models.allegro.TwoBodyBesselScalarEmbed
::: equitorch.nn.models.allegro.TwoBodySplineScalarEmbed
::: equitorch.nn.models.allegro.ProductTypeEmbedding
::: equitorch.nn.models.allegro.PerClassSpline
::: equitorch.nn.models.allegro.TwoBodySphericalHarmonicTensorEmbed
::: equitorch.nn.models.allegro.MakeWeightedChannels
::: equitorch.nn.models.allegro.Contracter
::: equitorch.nn.models.allegro.Allegro_Module
::: equitorch.nn.models.allegro.EdgewiseReduce
