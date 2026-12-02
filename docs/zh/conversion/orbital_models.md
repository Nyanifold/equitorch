# 轨道矩阵、张量积权重头与连续条件的转换

轨道模型的转换同时连接隐藏表示、轨道双轴和外部权重生产者。消息张量积的参数列需要与径向末层一致，轨道展开的矩阵坐标需要与壳层副本一致，矩阵条件则按同一轨道表示产生不变标量。完整网络转换在一个会话内组织这些边界，输入及输出准备再连接来源图与矩阵字段。

来源分别为 [QHNet 原始实现](https://github.com/divelab/AIRS/blob/594e8bad8cd0b24a207c818e09b39ccc0aebcd4d/OpenDFT/QHNet/models/QHNet.py)、[QHFlow2 原始实现](https://github.com/seongsukim-ml/QHFlow2/blob/67af4bfe499459039cd2a9b4b3cd7ff3dbc04bd5/src/models/QHFlow2_equivariant.py) 和 [DeePTB 官方仓库](https://github.com/deepmodeling/DeePTB)（commit `597a0361d1111f4a6dce66996b366fd43442816c`）。前两者入口为 `QHNet`、`QHFlow2_order_fixed` 及 `QHFlow2_O3`，DeePTB-E3 入口为 `NNENV`（`embedding.method in {"slem", "lem"}`、`prediction.method == "e3tb"`、`overlap=False`）。本文从项目根目录运行示例，原生表示、轨道及 pair 定义分别见 [QHNet](../networks/qhnet.md)、[QHFlow2](../networks/qhflow2.md) 和 [DeePTB-E3](../networks/deeptb_e3.md)。

## 从双轨道表示确定输出坐标 {#orbitals}

固定轨道模板为 `3x0+2x1+1x2`，总维数14。对共同旋转，轨道矩阵按

$$
 H_{ij}\longmapsto D_i(R)H_{ij}D_j(R)^{\mathsf T}
$$

变换。原子类型选择有效轨道槽，块存储保留14×14模板，完整矩阵按各分子的实际轨道索引组装。消息边、完整有向pair和矩阵行列域分别由数据准备计划确定。

| 数据或结果 | 形状与匹配 |
|---|---|
| pos、atoms或atomic_numbers | `(N,3)`与每节点原子序数，来源atoms通常为 `(N,1)` |
| batch、ptr | `(N,)`与 `(B+1,)`，按分子连续的节点段 |
| 对角Hamiltonian块 | `(N,14,14)`，节点行序 |
| 非对角Hamiltonian块 | `(P,14,14)`，完整有向pair行序 |
| QHNet完整矩阵 | `(B,O,O)`，O为各分子实际轨道数 |
| QHFlow2当前H与启用H_init/S | 各为 `(N,14,14)`，与节点同序 |
| QHFlow2时间t | 按节点 `(N,)` 或按图 `(B,)` 声明 |

批内轨道数不同的QHNet分子使用块输出。全局SO(3)特征的degree、基础副本和独立通道由网络构造声明，来源原始块序通过布局计划连接。轨道因子的固定分解和重建见[轨道读出](../nn/tensor_readout.md#orbitals)。

## 将张量积路径接入权重生产者 {#tp-weights}

`QHNetTPConversionPlan` 读取来源实际e3nn指令。原生u1u对应来源uvu，uuu对应来源uuu。此入口中每条来源指令包含一个基础副本路径及C个独立通道参数，角阶三元组唯一，路径权重有限且非零。

令pi表示源到目标的路径/通道列选择，s为来源path_weight与目标wigner3j_scale之比，则

$$
 w^{\rm native}_{c,\alpha}=s_{\alpha,c}\,
          w^{\rm source}_{\pi(\alpha,c)}.
$$

`flat(value,scale=True)` 以最后一轴 `P*C` 表达路径优先坐标，直接调用计划将其拆为P/C再转为 `(...,C,P)`。完整网络把这一映射吸收入相应权重头末层。两个标量分支相乘时，一支使用完整尺度，另一支使用scale=False的同一列排列，使每条路径的CG尺度吸收一次。

QHNet按SO(3)角阶连接原生隐藏表示，并核对来源每阶唯一的宇称标签和实际允许指令。基础副本路径、通道模式及归一化的定义见[张量积](../primitives/tensor_product.md)。

## 轨道展开与矩阵条件的实际参数 {#matrix-weights}

Expansion的来源wuv坐标按输入通道、左壳层副本、右壳层副本排列。`OrbitalExpansionConversionPlan` 将其连接到输出通道为1的逐角阶矩阵，参数尺度为

$$
 W^{\rm native}_{L}=\operatorname{reorder}(w^{\rm source}_{L})
       /\!\left(C_{\rm in}\sqrt{2L+1}\right),\qquad
 b^{\rm native}_{0}=\operatorname{reorder}(b^{\rm source}_{0})/C_{\rm in}.
$$

weight和bias方法处理各自的最后一轴，直接调用计划处理一维内部组合参数。外部权重头及偏置头的生产者行和展开消费者使用同一计划。标准nn.Linear末层的参数为 `(O,I)`，其输出列映射作用于转置后矩阵，再恢复原矩阵轴。

### 连续矩阵条件

QHFlow2的MatrixCondition把两个轨道轴耦合为14条零阶坐标q(H)，原生实际参数定义为

$$
 z_c(H)=\sum_{a=1}^{14}W_{ca}q_a(H)+\sum_{\ell=0}^{2}b_{c\ell}.
$$

转换读取来源实际CG投影，在196个矩阵坐标上建立与规范标量子空间的关系。设该关系为A，来源实际正有限归一化为n_path，则

$$
 W_{\rm native}=W_{\rm source,concat}A/n_{\rm path},\qquad
 b_{\rm native}=\operatorname{reshape}(b_{\rm source})^{\mathsf T}/n_{\rm path}.
$$

path_counts由来源实际状态读取，本模板为14。原生W和b已经包含该尺度，前向直接计算上述z。启用的H_init和S各有独立参数。QHFlow2还迁移实际来源TP与轨道重建CG数值，来源Gaussian、Bernstein和各参数dtype按实际状态分别处理。

## QHNet完整来源与位置观测 {#qhnet}

`from_reference` 按来源隐藏/瓶颈宽度、层数、球谐上界、半径和径向宽度构造目标，并继承训练及冻结角色。已有匹配目标使用 `convert_weights` 提交状态。

`convert_atomic_data` 对来源 edge_index 翻转两端行，full_edge_index 翻转后写规范 pair_index，再通过 `prepare_edge_domain` 与 `pair_matrix_indices` 准备反向及矩阵组装索引，连续 pos 保持其输入连接。

以下从原始来源类构造网络，显式为参数观测声明块目标。构造和求值位于匹配的默认FP64上下文，来源set("cpu")设置其执行设备。

```python
from types import SimpleNamespace
import torch
from references.QHNet.upstream.models.QHNet import QHNet as SourceQHNet
from equitorch.convert.models.qhnet import from_reference,convert_atomic_data,verify_conversion
from equitorch.convert.base.verification import parameter_gradient_check,required_output_objective

previous_dtype = torch.get_default_dtype()
try:
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(172)
    source = SourceQHNet(
        hidden_size=2,bottle_hidden_size=2,num_gnn_layers=4,radius_embed_dim=3,
    )
    source.set("cpu")
    target,conversion = from_reference(source)
    raw = dict(
        pos=torch.tensor([[0.,.1,0.],[.7,-.2,.3],[.2,.8,-.3]]),
        atoms=torch.tensor([[1],[8],[1]]),
        batch=torch.zeros(3,dtype=torch.long),ptr=torch.tensor([0,3]),
    )
    prepared = convert_atomic_data(raw,cutoff=target.max_radius)

    def block_objective(module,positions,native):
        inputs = dict(prepared,pos=positions) if native else SimpleNamespace(**dict(raw,pos=positions))
        result = module(inputs,keep_blocks=True)
        blocks = torch.cat((
            result["hamiltonian_diagonal_blocks"],
            result["hamiltonian_non_diagonal_blocks"],
        ),dim=0)
        return required_output_objective({"blocks":blocks},{"blocks":(-2,-1)})

    parameter_check = parameter_gradient_check(
        conversion,source,target,variable=raw["pos"],parameter_hvp_projections=1,
        reference_objective=lambda model,p: block_objective(model,p,False),
        target_objective=lambda model,p: block_objective(model,p,True),
    )
    verification = verify_conversion(
        source,target,raw,keep_blocks=True,parameter_check=parameter_check,
    )
    assert conversion.complete and verification.fully_verified
finally:
    torch.set_default_dtype(previous_dtype)
```

QHNet的verify_conversion重新按位置及原子序数准备来源和原生图，传入的显式索引由独立输入准备入口处理。keep_blocks=True比较两类块及其拼接，输入导数目标为拼接块的固定协向量。False比较完整Hamiltonian。参数观测通过parameter_check接入，具体方向与目标由该回调声明。

### 独立检查参数计划

下面沿用前例的source、target与导入，直接查看同一消息张量积及轨道展开的参数坐标。plan.flat可接入外部权重生产者，组合参数调用用于内部一维状态。

```python
from equitorch.convert.models.qhnet import QHNetTPConversionPlan,OrbitalExpansionConversionPlan

source_tp = source.e3_gnn_layer[0].conv.tp_node
native_tp = target.e3_gnn_layer[0].messages.tensor_product
tp_plan = QHNetTPConversionPlan(source_tp,native_tp)
source_weights = torch.ones(source_tp.weight_numel,dtype=torch.float64)
native_weights = tp_plan(source_weights)
assert native_weights.shape == (native_tp.C,len(native_tp.plan.copy_paths))

source_expansion = source.expand_ii["hamiltonian"]
native_expansion = target.readout.onsite
expansion_plan = OrbitalExpansionConversionPlan(source_expansion,native_expansion)
mapped_parameters = expansion_plan(source_expansion.weights)
assert torch.equal(mapped_parameters,native_expansion.weights)
```

QHNet的convert_output返回原结果对象，物理字段已经使用对应名称。对于不同大小的分子批次，块输出与完整矩阵组装按前述轨道域选择。

## QHFlow2的显式pair与联合连续端点 {#qhflow2}

QHFlow2原生目标从实际来源配置构造，支持L=M=4、def2-svp、显式图、spectral前馈与gate主干。O(3)配置另外核对ao_parity。来源运行依赖fairchem-core 2.6，可在独立目录准备该来源依赖，并通过EQT_QHFLOW2_FAIRCHEM_PATH提供目录。

```bash
uv pip install --target /tmp/eqt-qhflow2-deps --no-deps fairchem-core==2.6.0
EQT_QHFLOW2_FAIRCHEM_PATH=/tmp/eqt-qhflow2-deps uv run python your_conversion.py
```

原生网络使用当前equitorch运行时。示例中的源码搜索路径只为独立来源进程组织其实际依赖。

`convert_atomic_data` 保留来源消息edge_index，将full_edge_index翻转写为规范pair_index，再由target.prepare生成反向与pair_message_index。规范pair的消息读出关联到相应反向消息边，以连接同一几何位移。

`convert_output` 返回新字典，把pair_index.flip(0)写为full_edge_index，把pair_vectors写为full_edge_distance_vec。SO(3)分支中的node_attr、fii和fij恢复来源mul_ir，node_attr_init沿原值返回。矩阵和几何的计算图按这些操作保留。

```python
from pathlib import Path
import os
import sys
import torch
from torch_geometric.data import Data
sys.path.insert(0,str(Path("references/QHFlow2/QHFlow2/src").resolve()))
sys.path.insert(0,str(Path(os.environ["EQT_QHFLOW2_FAIRCHEM_PATH"]).resolve()))
from models.QHFlow2_equivariant import QHFlow2_order_fixed
from equitorch.convert.models.qhflow2 import (
    from_reference,convert_atomic_data,convert_output,verify_conversion,
)

previous_dtype = torch.get_default_dtype()
try:
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(42)
    source = QHFlow2_order_fixed(
        hidden_size=4,bottle_hidden_size=2,num_gnn_layers=2,
        num_ham_gnn_layers=2,radius_embed_dim=6,
        use_block_H=True,use_block_S=True,
    ).double().eval()
    target,conversion = from_reference(source)
    count = 3
    matrix = torch.randn(count,14,14)*.2
    hamiltonian = (matrix+matrix.mT)/2
    raw = Data(
        pos=torch.tensor([[.1,.2,.3],[1.,.3,.5],[.3,1.2,-.2]]),
        atoms=torch.tensor([[6],[1],[8]]),
        batch=torch.zeros(count,dtype=torch.long),ptr=torch.tensor([0,count]),
        natoms=torch.tensor([count]),cell=torch.zeros(1,3,3),t=torch.tensor([.13]),
        diagonal_init_ham=hamiltonian.clone(),diagonal_overlap=torch.eye(14).repeat(count,1,1),
    )
    prepared = convert_atomic_data(raw,target=target)
    output = convert_output(target(prepared,hamiltonian),target)
    assert output["hamiltonian_diagonal_blocks"].shape==(count,14,14)
    verification = verify_conversion(
        source,target,raw,hamiltonian,conversion=conversion,
        seed=711,parameter_hvp_projections=1,
    )
    assert conversion.complete and verification.fully_verified
finally:
    torch.set_default_dtype(previous_dtype)
```

将来源类选择为QHFlow2_O3时，目标工厂据此构造相应反演投影及轨道宇称，矩阵输出和输入准备沿同一接口。SO(3)来源还返回公开中间特征，O(3)模型的观测按其实际公开字段声明。

## DeePTB-E3（SLEM / LEM）局部 $SO(2)$ 与上三角轨道对转换 {#deeptb-e3}

`equitorch.convert.models.deeptb_e3` 覆盖原版 `NNENV`（SLEM / LEM 主干 + `e3tb` 读出，`overlap=False`，`s/p/d/f/g` 轨道至 $L_{\max}=8$）的全部参数与输入图映射：

1. **边局部 `SO2_Linear` 映射（`DeePTBSO2LinearConversionPlan`）**：
   - 原版 `SO2_Linear` 的正频分量按 `(-m, +m)`（`sin/cos`）排序，而 `equitorch` 的 `SO2Linear(mixing="complex")` 固定采用 `(+m, -m)`（`cos/sin`）排序。转换时保持实部块 $W_u^{(m)} = W_r^{(m)}$、并将虚部块取反 $W_v^{(m)} = -W_i^{(m)}$。
   - 原版 `e3nn.o3.Irreps` 同阶排序为 `o < e`（或保持用户输入乱序），而 `equitorch.Irreps` 强制规范序 `e < o`。转换计划显式重排所有频率通道以及 `DeePTBGate` 尾部的 `0e` 门控副本（同时重排 `fc_m0` 与 `front=False` 的径向输出通道）。
2. **上三角耦合 RME 与缩放平移映射（`DeePTBOrbitalRMEPlan`）**：
   - 将原版 `mul_ir` 上三角 `orbpair_irreps` 耦合系数与 `equitorch` 规范 `ir_mul` 布局互相无损置换，并同步映射 `E3PerSpeciesScaleShift` / `E3PerEdgeSpeciesScaleShift` 的逐副本缩放与平移表。
   - `factorize=True` 时，两端的上三角展开轨道块坐标完全对齐，无需额外后处理。
3. **边方向与周期位移对齐（`convert_deeptb_e3_inputs`）**：
   - 原版边索引为 `[center, neighbor]`、位移为 $\mathbf{r}_{\mathrm{neighbor}} - \mathbf{r}_{\mathrm{center}} + \mathbf{s}^{\mathrm{ref}}_e\mathbf{C}$；`convert_deeptb_e3_inputs` 将其映射为 `edge_index = src_edge_index.flip(0)`（`[src=neighbor, dst=center]`）与 `unit_shifts = -edge_cell_shift`，保证中心到邻居的几何位移及对 `pos` / `cell` 的各阶导数逐项一致。
4. **数值与高阶导对拍（`verify_deeptb_e3_equivalence`）**：
   - 检验 `node_features` / `edge_features` 前向等价、多方向坐标一阶方向导与二阶 HVP、以及经 `ConversionSession` 可微坐标映射的全参数解析梯度、多方向解析权重 HVP 与交叉二阶导 $\partial_\theta(\nabla_{\mathbf{r}} L \cdot \mathbf{v})$。
   - 由于原版 `references/DeePTB/dptb/nn/tensor_product.py` 中 `SO2_Linear.forward` 末段存在原地切片写入，导致原版在 `pos.requires_grad=True` 时抛出 autograd 版本冲突，`verify_deeptb_e3_equivalence` 全程不对原版打补丁，对原版坐标方向导与交叉二阶导采用收敛六阶中心差分进行核对；而 `equitorch` 的 `DeePTBE3` 全链路无原地写入，解析支持任意阶坐标与参数自动微分。

```python
from equitorch.convert.models.deeptb_e3 import (
    convert_deeptb_e3_inputs,
    convert_deeptb_e3_model,
    verify_deeptb_e3_equivalence,
)

# ref 为原版 dptb.nn.deeptb.NNENV 实例，src_data 为原版 DeePTB 输入字典
target, report = convert_deeptb_e3_model(ref)
assert report.complete
native_inputs = convert_deeptb_e3_inputs(src_data, orbital_spec=target.orbital_spec)
native_out = target(native_inputs)

verification = verify_deeptb_e3_equivalence(
    ref,
    target,
    src_data,
    check_parameters=True,
    input_hvp_projections=3,
    parameter_hvp_projections=3,
)
assert verification.fully_verified
```

## 报告中的输入与参数目标 {#verification}

QHNet现成验证入口以位置为独立变量，输入HVP检查一条方向。QHFlow2入口则把pos、t、启用H_init/S及H按原形状拼接为同一连续变量。原生回调复用已prepare的图，来源前向仍按其实际几何例程重新构图。每次AD沿当次选定的拓扑处理连续量，对照时实际邻接及行序须匹配。前者的参数回调显式传入，后者根据必需conversion自动建立来源参数检查。

QHFlow2比较两类Hamiltonian块和full_edge_distance_vec，SO(3)分支还检查node_attr、node_attr_init、fii及fij。联合输入的标量目标为对角块全部元素之和，参数目标则以固定协向量投影全部声明浮点输出。参数HVP方向数缺省为3，例子显式选择1。离散full_edge_index的语义由输入/输出准备定义。

这些观测按双轨道矩阵轴、向量轴及声明的系数轴比较，保存最大样本/通道表示L2。方向观测和完整Jacobian/Hessian的关系由检查配置说明，细节见[数值验证](verification.md)。时间和矩阵条件编码、原生物理表示及群作用由相应[QHFlow2网络](../networks/qhflow2.md)定义。

## API {#api}

::: equitorch.convert.models.qhnet.QHNetTPConversionPlan
::: equitorch.convert.models.qhnet.OrbitalExpansionConversionPlan
::: equitorch.convert.models.qhnet.convert_weights
::: equitorch.convert.models.qhnet.from_reference
::: equitorch.convert.models.qhnet.convert_atomic_data
::: equitorch.convert.models.qhnet.convert_output
::: equitorch.convert.models.qhnet.verify_conversion
::: equitorch.convert.models.qhflow2.convert_weights
::: equitorch.convert.models.qhflow2.from_reference
::: equitorch.convert.models.qhflow2.convert_atomic_data
::: equitorch.convert.models.qhflow2.convert_output
::: equitorch.convert.models.qhflow2.verify_conversion
::: equitorch.convert.models.deeptb_e3.DeePTBSO2LinearConversionPlan
::: equitorch.convert.models.deeptb_e3.DeePTBOrbitalRMEPlan
::: equitorch.convert.models.deeptb_e3.build_deeptb_e3_from_source
::: equitorch.convert.models.deeptb_e3.convert_deeptb_e3_model
::: equitorch.convert.models.deeptb_e3.convert_deeptb_e3_inputs
::: equitorch.convert.models.deeptb_e3.verify_deeptb_e3_equivalence
