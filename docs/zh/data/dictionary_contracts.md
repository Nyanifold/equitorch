# 字典消费与写入契约

本页按当前实现逐项列出运行时数据字典、嵌入字典与条件字典的读取和写入规则（API docstring 同步提供同一契约）。

## 返回与张量共享策略

| 返回模式 | 行为说明 |
|---|---|
| **原位更新（In-place）** | 直接在传入字典上写入输出键并返回该字典，保留所有原有字段。 |
| **浅副本（Shallow Copy）** | 复制键到张量的引用映射后再写入输出键；未修改的输入张量与计算图保持共享，`requires_grad_` 等张量操作按具体实现生效。 |
| **新建字典（New Dict）** | 仅包含模块声明的输出键，不携带输入中的无关字段。 |

> 命名提示：GGNN 等接口的参数名 `batch` 表示**输入数据字典**，其内部 `batch["batch"]` 才是节点到图的索引张量；多参数头的 `data` 与 `emb`/`embedding` 字典在各节中分别列出。

## `key_mapping` 与动态字段

`key_mapping` 将**默认实际键名**映射为**调用方自定义键名**：构造时由 `_resolve_keys` 解析（支持字面键名与正则规则）。例如：

```python
key_mapping = {"edge_lengths": "r", "norm_length": "u"}
```

表示模块从 `r` 读取边长、向 `u` 写入归一化长度（注意逻辑槽名 `edge_length` 的默认实际键为 `edge_lengths`，配置时须写实际字段字符串）。

- **可映射键 vs 固定内部键**：构造表示字典 `irreps_in` 按对应字段参数（或类 `Args` 声明）索引；固定写死在实现中的内部键会在各表“字段命名”一行显式注明。
- **条件键**：条件名称由 `ConditionSpec.name` 枚举，数据准备阶段可通过 `source_key` 指定来源键；由前后缀、head 注册名、`dataset_names` 或 `output_domains` 派生的键名均在对应模块表中列出。

## equitorch.data.conditions

### prepare_conditions

| 项目 | 契约 |
|---|---|
| 必需读取 | `values[spec.source_key or spec.name]`，由 specs 枚举全部来源字段。 |
| 条件读取 | 各条件依 scope 使用 num_nodes 或 num_graphs 行。 |
| 写入与输出 | 新条件字典的键为每个 `spec.name`。 |
| 返回与副作用 | 返回新的规范条件字典。 |
| 字段命名 | 此函数负责来源键到模型条件名的转换，模型前向消费规范条件名。 |

## equitorch.nn.models.allegro._allegro

### Allegro_Module

| 项目 | 契约 |
|---|---|
| 必需读取 | `tensor_basis_in_field` 默认 `edge_attrs`、`tensor_features_in_field` 默认 `edge_features`、`scalar_in_field` 默认 `edge_embedding`、`edge_index`。 |
| 条件读取 | 须提供 `pos` 或 `atom_types` 声明节点数。逐类型邻居归一化读取 `atom_types`，也可消费适用的 `feature_norm_factor` 缓存。 |
| 写入与输出 | `scalar_out_field` 默认 `edge_features`，中间键 `node_features_allegro_env`，内层归一化的 `feature_norm_factor`。 |
| 返回与副作用 | 更新并返回传入字典。 |
| 字段命名 | 字段参数和临时默认名经 `key_mapping` 解析。`irreps_in` 必须声明三种特征输入字段。 |

## equitorch.nn.models.allegro.edgeembed

### ProductTypeEmbedding

| 项目 | 契约 |
|---|---|
| 必需读取 | `radial_features_in_field`，默认 `edge_embedding`。 |
| 条件读取 | 优先读取 `edge_type_field`，否则读取 `atom_types`、`edge_index` 生成两端类型。 |
| 写入与输出 | `edge_embed_out_field`，默认 `edge_embedding`。缺少时通过 setdefault 写 `edge_type_field`，默认 `edge_type`。 |
| 返回与副作用 | 更新并返回传入字典。 |
| 字段命名 | 先使用字段参数，再经 `key_mapping` 解析。构造 `irreps_in` 以 `radial_features_in_field` 为键声明输入表示。 |

## equitorch.nn.models.allegro.edgewise

### EdgewiseReduce

| 项目 | 契约 |
|---|---|
| 必需读取 | `field` 指定的逐边字段、`edge_index`。须有 `pos` 或 `atom_types` 声明节点数。 |
| 条件读取 | 逐类型归一化读取 `atom_types`，已有适用的 `feature_norm_factor` 按内层策略消费。 |
| 写入与输出 | `out_field`，缺省为 `f"{reduce}_{field}"`，中间键 `node_features_allegro_edgewise`，内层归一化可能写 `feature_norm_factor`。 |
| 返回与副作用 | 更新并返回传入字典。 |
| 字段命名 | 字段参数、临时默认名及归一化字段经实际映射使用。 |

## equitorch.nn.models.allegro.scalarembed

### TwoBodySplineScalarEmbed

| 项目 | 契约 |
|---|---|
| 必需读取 | `norm_length_field`，默认 `norm_length`。 |
| 条件读取 | 优先读取 `edge_type_field`，否则消费 `atom_types`、`edge_index`。 |
| 写入与输出 | `scalar_embed_field`，默认 `edge_embedding`，并在缺少时写 `edge_type_field`，默认 `edge_type`。 |
| 返回与副作用 | 更新并返回传入字典。 |
| 字段命名 | 先使用字段参数，再经 `key_mapping` 解析。 |

## equitorch.nn.models.allegro.tensorembed

### TwoBodySphericalHarmonicTensorEmbed

| 项目 | 契约 |
|---|---|
| 必需读取 | `scalar_embedding_in_field`，默认 `edge_embedding`，以及 `edge_vectors`。 |
| 条件读取 | 优先消费 `edge_vectors` 缓存。缺少向量时读取 `pos`、`edge_index`，提供 `cell` 时还读取 `unit_shifts` 和可选 `batch`。本模块关闭几何长度求值。 |
| 写入与输出 | `tensor_basis_out_field`，默认 `edge_attrs`，以及 `tensor_embedding_out_field`，默认 `edge_features`。需要几何准备时补写 `edge_vectors`。 |
| 返回与副作用 | 更新并返回传入字典。 |
| 字段命名 | 字段参数和几何默认名经 `key_mapping` 解析，构造 `irreps_in` 以标量输入字段名声明表示。 |

## equitorch.nn.conditioning

### ScalarConditionEmbedding

| 项目 | 契约 |
|---|---|
| 必需读取 | `features[spec.name]`，每个键由构造时的 `specs` 明确列出。 |
| 条件读取 | 图条件通过张量参数 `batch` 广播，图行数由 `num_graphs` 指定。 |
| 写入与输出 | 返回张量 `(N,out_dim)`。 |
| 返回与副作用 | 读取条件字典，输出为张量。 |
| 字段命名 | 条件名称是固定的 `ConditionSpec.name`，原始来源键在 `prepare_conditions` 中处理。 |

## equitorch.nn.models.deeph2.model

### DeepH2

| 项目 | 契约 |
|---|---|
| 必需读取 | 已准备输入消费 `pos`、`atomic_numbers`、`edge_index`、`pair_index`、`pair_reverse`、`pair_shifts`。提供 `cell` 时还读取 `unit_shifts`、`batch`。 |
| 条件读取 | 缺少 `pair_reverse` 时 prepare，原始输入为 `pos`、`atomic_numbers`，可选 `batch`、`cell`、`pbc`、`edge_index`、`unit_shifts`。pair 域须与消息边及平移一致。自旋配置改变块形状和复数类型。 |
| 写入与输出 | `onsite_blocks`、`offsite_blocks`、`orbital_mask`、`pair_index`、`pair_shifts`。 |
| 返回与副作用 | 返回仅含所列输出的新字典。 |
| 字段命名 | 固定键名。 |

## equitorch.nn.readouts.denoising

### DenoisingFitting

| 项目 | 契约 |
|---|---|
| 必需读取 | 输入通过 `descriptor`、`latent`、`types`、`batch` 等张量参数传入。 |
| 条件读取 | `mask` 控制 `dforce` 在干净力与去噪向量之间选择。`frame`、`atomic` 依拟合配置消费。 |
| 写入与输出 | `energy`、`dforce`、`clean_dforce`、`denoising_dforce`。 |
| 返回与副作用 | 返回仅含所列输出的新字典。 |
| 字段命名 | 固定键名。 |

## equitorch.nn.models.dpa4

### SeZMDescriptor

| 项目 | 契约 |
|---|---|
| 必需读取 | `pos`、`atom_types`、`edge_index`、`edge_vectors`、`edge_mask`、`batch`、`ptr`。 |
| 条件读取 | 电荷/自旋编码启用时消费 `conditions["charge"]`、`conditions["spin"]`，若缺省且配置 default_condition_indices 则用内部默认值。可选 `node_seed_features` 加入完整初始隐表示。 |
| 写入与输出 | `descriptor`、`node_features`。 |
| 返回与副作用 | 返回输入浅副本，写入最终描述符与节点表示。 |
| 字段命名 | 固定键名。 |

### SeZMModel

| 项目 | 契约 |
|---|---|
| 必需读取 | `pos`、`atom_types`、`edge_index`、`edge_vectors`、`edge_mask`、`batch`、`ptr`。 |
| 条件读取 | 沿用 SeZMDescriptor 的 `conditions`。拟合配置按需消费 `frame_parameters`、`atomic_parameters`。保守导数可读取 `edge_scatter_index`、`scatter_batch`、`coordinate_correction`，缺省前两者取 `edge_index`、`batch`。dens 可读取 `force_input`、`noise_mask`，缺省使用零力与全 False 掩码。`edge_cell_shift` 存在时在 dens 工作图中分离几何。 |
| 写入与输出 | ener/energy() 写 `descriptor`、`node_features`、`atomic_energy`、`total_energy`、`atom_mask`、`atomic_features`、`structural_features`。ener 且 derivatives=True 时还写 `forces`、`atomic_virial`、`virial`。dens 写 `descriptor`、`node_features`、`node_seed_features`、`atomic_energy`、`total_energy`、`forces`、`atom_mask`、`normalized_atomic_energy`、`normalized_total_energy`、`normalized_forces`、`normalized_clean_forces`、`normalized_denoising_forces`。 工作图覆盖 `edge_vectors` 并按需要转换 `frame_parameters`、`atomic_parameters`，dens 工作图还覆盖 `pos` 及存在的 `edge_cell_shift`。 |
| 返回与副作用 | 在工作浅副本及描述符结果中写入。energy() 返回可微能量图，dens 分支在工作图写 node_seed_features。 |
| 字段命名 | 固定键名。 |

内部 descriptor 结果须含 `descriptor`、`node_features`，去噪拟合结果须含 `energy`、`clean_dforce`、`denoising_dforce`。derivatives=True 的保守分支将 edge_vectors 准备为独立可微叶张量。

## equitorch.nn.models.equiformer_v2.model

### EquiformerV2EnergyModel

| 项目 | 契约 |
|---|---|
| 必需读取 | `pos`、`atomic_numbers`、`edge_index`、`edge_vectors`、`edge_lengths`、`batch`、`ptr`。 |
| 写入与输出 | `total_energy`、`forces`。 |
| 返回与副作用 | 更新并返回传入字典。 |
| 字段命名 | 所列为默认实际键名，经过本模块 `key_mapping` 解析后使用。 |

## equitorch.nn.models.equiformer_v3.model

### EquiformerV3EnergyModel

| 项目 | 契约 |
|---|---|
| 必需读取 | `pos`、`atomic_numbers`、`batch`、`ptr`。预计算图模式还读取 `edge_index`。 |
| 条件读取 | 预计算图优先读取配对缓存 `edge_vectors`、`edge_lengths`，否则用 `unit_shifts` 与 `cell` 重算，或消费 `edge_cell_shift`（缺省为零）。现算图读取可选 `cell`、`pbc`。固定键 `_displacement` 用于已有笛卡尔偏移的应变修正。 |
| 写入与输出 | `total_energy`，配置力/应力头时写 `forces`、`stress`。`otf_graph=True` 时还写 `edge_index`、`edge_vectors`、`edge_lengths`、`unit_shifts`、`edge_cell_shift`。 |
| 返回与副作用 | 更新并返回传入字典。 |
| 字段命名 | 所列为默认实际键名，经过本模块 `key_mapping` 解析后使用。 `_displacement` 为固定内部键。 |

### EquiformerV3GradientModel

| 项目 | 契约 |
|---|---|
| 必需读取 | EquiformerV3EnergyModel 的几何、元素和图域输入，位置导数消费 `pos`。 |
| 条件读取 | `regress_stress=True` 时进入位置与应变分支，使用图域 `batch`、`ptr` 及可选 `cell`。入口移除已有 `edge_vectors`，子模块重建当前几何。应变分支的内部 `_displacement` 在返回前移除。 |
| 写入与输出 | 能量子模块结果及 `forces`。`regress_stress=True` 时还写 `virial`、`stress`，无 `cell` 时 `stress` 为空张量。 |
| 返回与副作用 | 入口浅复制，再由 ForceStressOutput 返回含能量和导数的图字典。 |
| 字段命名 | 所列为默认实际键名，经过本模块 `key_mapping` 解析后使用。 |

## equitorch.nn.models.esen.backbone

### ESENBackbone

| 项目 | 契约 |
|---|---|
| 必需读取 | `pos`、`atomic_numbers`、`edge_index`、`batch`、`natoms`。 |
| 条件读取 | 提供 `cell` 时必须提供 `unit_shifts`。梯度应力配置须提供有效 `cell`，`displacement` 为可微应变张量，否则可为 None。 |
| 写入与输出 | `node_embedding`、`displacement`、`orig_cell`、`edge_distance`、`edge_distance_vec`，并写入当前求值几何 `pos`，有晶胞时更新 `cell`。 |
| 返回与副作用 | 先浅复制输入，再返回包含原图字段和主干结果的字典。 |
| 字段命名 | 固定键名。 |

## equitorch.nn.models.esen.denoising

### ESENDeNSBackbone

| 项目 | 契约 |
|---|---|
| 必需读取 | `pos`、`atomic_numbers`、`edge_index`、`batch`、`natoms`。 |
| 条件读取 | 提供 `cell` 时必须提供 `unit_shifts`。梯度应力配置须提供有效 `cell`，`displacement` 为可微应变张量，否则可为 None。 固定键 `denoising_pos_forward=True` 时消费 `forces`，存在 `noise_mask` 时对力条件逐原子掩码。 |
| 写入与输出 | `node_embedding`、`displacement`、`orig_cell`、`edge_distance`、`edge_distance_vec`，并写入当前求值几何 `pos`，有晶胞时更新 `cell`。 |
| 返回与副作用 | 采用 ESENBackbone 的浅复制和主干输出策略。 |
| 字段命名 | 固定键名。 |

### ESENDeNSModel

| 项目 | 契约 |
|---|---|
| 必需读取 | `pos`、`atomic_numbers`、`edge_index`、`batch`、`natoms`。 |
| 条件读取 | 提供 `cell` 时必须提供 `unit_shifts`。梯度应力配置须提供有效 `cell`，`displacement` 为可微应变张量，否则可为 None。 `denoising_pos_forward=True` 时输入还需 `forces`，可选 `noise_mask`，读出据此替换公开 `forces`。 |
| 写入与输出 | 始终返回 `node_embedding`，energy/direct/gradient 模式写 `total_energy`，force 模式仅保留力读出。按模式和回归开关返回 `forces`、`stress`。 |
| 返回与副作用 | 先执行去噪主干，再返回独立物理读出字典。 |
| 字段命名 | 固定键名。 |

### ESENDeNSReadout

| 项目 | 契约 |
|---|---|
| 必需读取 | `node_embedding`。能量归约读取 `batch`、`natoms`，梯度力读取 `pos`，梯度应力还读取 `displacement`、`cell`。 |
| 条件读取 | 固定键 `denoising_pos_forward`、可选 `noise_mask` 控制 `forces` 的干净/去噪选择。梯度去噪位置模式将能量置零。 |
| 写入与输出 | 始终返回 `node_embedding`，energy/direct/gradient 模式写 `total_energy`，force 模式仅保留力读出。按模式和回归开关返回 `forces`、`stress`。 |
| 返回与副作用 | 返回仅含所列输出的新字典。 |
| 字段命名 | 固定键名。 |

## equitorch.nn.models.esen.model

### ESENHydraModel

| 项目 | 契约 |
|---|---|
| 必需读取 | 主干消费 ESENBackbone/ESENDeNSBackbone 的全部字段，各读出头消费准备后的 `data` 与 `embedding`。 |
| 条件读取 | ESENReadout 的 `total_energy` 在 Hydra 内改名为 `energy`，`node_embedding` 从该头结果移除。rank2 的动态输出名称按头配置使用。 |
| 写入与输出 | `pass_through=False` 时外层键为 `output_heads` 的注册名，值为各头输出字典。True 时直接展开各头的 `energy`、`forces`、`stress` 等输出键。 |
| 返回与副作用 | 返回新字典，展开模式的同名键由后执行的头覆盖。 |
| 字段命名 | 读出头注册名及各头自身字段约定共同决定输出。 |

### ESENModel

| 项目 | 契约 |
|---|---|
| 必需读取 | `pos`、`atomic_numbers`、`edge_index`、`batch`、`natoms`。 |
| 条件读取 | 提供 `cell` 时必须提供 `unit_shifts`。梯度应力配置须提供有效 `cell`，`displacement` 为可微应变张量，否则可为 None。 |
| 写入与输出 | 始终返回 `node_embedding`，energy/direct/gradient 模式写 `total_energy`，force 模式仅保留力读出。按模式和回归开关返回 `forces`、`stress`。 |
| 返回与副作用 | 主干在浅副本上生成几何和特征，读出返回新的物理输出字典。 |
| 字段命名 | 固定键名。 |

### ESENReadout

| 项目 | 契约 |
|---|---|
| 必需读取 | `node_embedding`。能量归约读取 `batch`、`natoms`，梯度力读取 `pos`，梯度应力还读取 `displacement`、`cell`。 |
| 条件读取 | 必须传入已求值的主干字典。几何端点须连接到能量图。 |
| 写入与输出 | 始终返回 `node_embedding`，energy/direct/gradient 模式写 `total_energy`，force 模式仅保留力读出。按模式和回归开关返回 `forces`、`stress`。 |
| 返回与副作用 | 返回仅含所列输出的新字典。 |
| 字段命名 | 固定键名。 |

## equitorch.nn.models.esen.rank2

### ESENRank2Head

| 项目 | 契约 |
|---|---|
| 必需读取 | `data["batch"]`、`data["natoms"]`，以及 `embedding["node_embedding"]`、`embedding["edge_index"]`、`embedding["edge_distance_vec"]`。 |
| 写入与输出 | `output_name`，默认 `stress`。`decompose=True` 时另写 `output_name + "_isotropic"`、`output_name + "_anisotropic"`，默认 `stress_isotropic`、`stress_anisotropic`。 |
| 返回与副作用 | 返回仅含所列输出的新字典。 |
| 字段命名 | 字段键固定，输出键前缀由 `output_name` 指定。 |

## equitorch.nn.models.fairchem.dataset_head

### DatasetExpertHead

| 项目 | 契约 |
|---|---|
| 必需读取 | `data["dataset"]`、`data["natoms"]`，以及内部物理头声明的必需字段。 |
| 条件读取 | output_domains 含 node 时必须提供 `data["batch"]`，可选 `batch_full` 指定输出节点归属。图级输出按内部头声明读取 batch。`wrap_property=True` 时外层值为 `{property_name: selected_tensor}`。 未合并实例的专家系数准备消费 `data["graph_partition"]`、`emb["batch"]`、`emb["node_embedding"]`，按系数分支读取 `data["pos"]` 作为设备/精度锚点。 已 merge_dataset 的实例仍生成全部数据集命名键，未选定数据集填 NaN。 |
| 写入与输出 | 逐数据集和输出属性写 `dataset_name + "_" + property_name`，如 `dataset1_energy`。实际属性集合严格等于 `output_domains` 的键。 |
| 返回与副作用 | 返回仅含所列输出的新字典。 |
| 字段命名 | 数据集名经 dataset_mapping 选择专家列，外围输出键沿用 DatasetSharedHead 规则。 |

内部 head 须返回平坦的属性到张量映射，实际属性键集合与 `output_domains` 一致。

### DatasetSharedHead

| 项目 | 契约 |
|---|---|
| 必需读取 | `data["dataset"]`、`data["natoms"]`，以及内部物理头声明的必需字段。 |
| 条件读取 | output_domains 含 node 时必须提供 `data["batch"]`，可选 `batch_full` 指定输出节点归属。图级输出按内部头声明读取 batch。`wrap_property=True` 时外层值为 `{property_name: selected_tensor}`。 已 merge_dataset 的实例仍生成全部数据集命名键，未选定数据集填 NaN。 |
| 写入与输出 | 逐数据集和输出属性写 `dataset_name + "_" + property_name`，如 `dataset1_energy`。实际属性集合严格等于 `output_domains` 的键。 |
| 返回与副作用 | 返回仅含所列输出的新字典。 |
| 字段命名 | 数据集标签和各输出属性使用固定名，输出名由 dataset_names/output_domains 生成。 |

内部 head 须返回平坦的属性到张量映射，实际属性键集合与 `output_domains` 一致。

### _DatasetReadout

| 项目 | 契约 |
|---|---|
| 必需读取 | `data["dataset"]`、`data["natoms"]`，以及内部物理头声明的必需字段。 |
| 条件读取 | output_domains 含 node 时必须提供 `data["batch"]`，可选 `batch_full` 指定输出节点归属。图级输出按内部头声明读取 batch。`wrap_property=True` 时外层值为 `{property_name: selected_tensor}`。 已 merge_dataset 的实例仍生成全部数据集命名键，未选定数据集填 NaN。 |
| 写入与输出 | 逐数据集和输出属性写 `dataset_name + "_" + property_name`，如 `dataset1_energy`。实际属性集合严格等于 `output_domains` 的键。 |
| 返回与副作用 | 返回仅含所列输出的新字典。 |
| 字段命名 | 数据集标签和各输出属性使用固定名，输出名由 dataset_names/output_domains 生成。 |

内部 head 须返回平坦的属性到张量映射，实际属性键集合与 `output_domains` 一致。

## equitorch.nn.models.fairchem.dataset_model

### DatasetExpertModel

| 项目 | 契约 |
|---|---|
| 必需读取 | backbone 和 dataset head 的输入并集，包括 `pos`、`batch`、`natoms`、`dataset`，其余按主干及回归配置读取。 |
| 条件读取 | `otf_graph=False` 还需 `edge_index`、`unit_shifts`、`cell`，True 时消费可选 `cell`、`pbc`。类别编码时须有固定键 `conditions`，内部包含准备后的 `charge`、`spin`，物理 `charge`、`spin` 仍用于通道平衡。数据集嵌入启用时须有 `dataset_embedding_route`。 可选 `batch_full` 须与 batch 一致，工作图写入该键。专家头还需自己的准备分区。 |
| 写入与输出 | 直接返回 head 的数据集命名输出，如 `dataset1_energy`、`dataset1_forces`、`dataset1_stress`，实际集合由 output_domains 声明。 |
| 返回与副作用 | 物理助手建立工作图浅副本，最终返回读出结果新字典。 |
| 字段命名 | 主干映射与读出固定键分别遵循各自契约。 |

## equitorch.nn.models.fairchem.escn_md

### eSCNMDBackbone

| 项目 | 契约 |
|---|---|
| 必需读取 | `pos`、`atomic_numbers`、`batch`、`natoms`、`charge`、`spin`。 |
| 条件读取 | `otf_graph=False` 还需 `edge_index`、`unit_shifts`、`cell`，True 时消费可选 `cell`、`pbc`。类别编码时须有固定键 `conditions`，内部包含准备后的 `charge`、`spin`，物理 `charge`、`spin` 仍用于通道平衡。数据集嵌入启用时须有 `dataset_embedding_route`。预计算图的专家路由分支还消费固定键 `graph_partition`，现算图分支在内部准备分区。 |
| 写入与输出 | 固定键 `node_embedding`、`batch`。 |
| 返回与副作用 | 更新并返回传入字典。 |
| 字段命名 | 所列为默认实际键名，经过本模块 `key_mapping` 解析后使用。 `conditions`、`dataset_embedding_route`、`graph_partition` 与写入的 `node_embedding`、`batch` 使用固定名。现算的局部几何保留在内部图对象。 |

## equitorch.nn.models.fairchem.escn_moe

### eSCNMDMoeBackbone

| 项目 | 契约 |
|---|---|
| 必需读取 | `pos`、`atomic_numbers`、`batch`、`natoms`、`charge`、`spin`。 |
| 条件读取 | `otf_graph=False` 还需 `edge_index`、`unit_shifts`、`cell`，True 时消费可选 `cell`、`pbc`。类别编码时须有固定键 `conditions`，内部包含准备后的 `charge`、`spin`，物理 `charge`、`spin` 仍用于通道平衡。数据集嵌入启用时须有 `dataset_embedding_route`。专家路由按分支读取 `graph_partition`，已合并模型还由 ExpertMergeGuard 读取冻结条件对应字段。 |
| 写入与输出 | 固定键 `node_embedding`、`batch`。 |
| 返回与副作用 | 更新并返回传入字典。 |
| 字段命名 | 继承 eSCNMDBackbone 的映射及固定键规则。 |

## equitorch.nn.models.fairchem.expert_merge

### ExpertMergeGuard

| 项目 | 契约 |
|---|---|
| 必需读取 | `charge`、`spin`。按冻结条件配置读取 `conditions[name]`、`dataset`、`atomic_numbers`、`batch`。 |
| 写入与输出 | 字典写入为 ∅，检查成功返回 None。 |
| 返回与副作用 | 只执行冻结路由适用域校验。 |
| 字段命名 | 物理字段名沿用构造时 backbone._keys，`conditions` 为固定外层键，内部键由 category_names 决定。 |

## equitorch.nn.models.fairchem.heads

### Linear_Energy_Head

| 项目 | 契约 |
|---|---|
| 必需读取 | `data["batch"]`、`data["natoms"]`、`emb["node_embedding"]`。 |
| 写入与输出 | `energy`。 |
| 返回与副作用 | 返回仅含所列输出的新字典。 |
| 字段命名 | 固定键名。 |

### Linear_Force_Head

| 项目 | 契约 |
|---|---|
| 必需读取 | `emb["node_embedding"]`。 |
| 写入与输出 | `forces`。 |
| 返回与副作用 | 返回仅含所列输出的新字典。 |
| 字段命名 | 固定键名。 |

`data` 为统一头接口参数，本头的前向直接使用嵌入字典。

### MLP_EFS_Head

| 项目 | 契约 |
|---|---|
| 必需读取 | `data["batch"]`、`data["natoms"]`、`emb["node_embedding"]`。 |
| 条件读取 | 梯度力或 Hessian 读取 `data["pos"]`，梯度应力还读取 `data["cell"]`。Hessian 仅接受单个图。 |
| 写入与输出 | 始终输出 `energy`、`embeddings`，导数配置按分支输出 `forces`、`stress`、`hessian`。设置 `prefix` 时 energy/forces/stress/hessian 的外层键为 `prefix + "_" + name`，`embeddings` 保持固定名。 `embeddings` 是 node_embedding 的分离梯度视图。 |
| 返回与副作用 | 返回仅含所列输出的新字典。 |
| 字段命名 | `wrap_property=True` 时每个外层值为 `{name: tensor}`，内层 name 是未加 prefix 的属性名。False 时直接存张量。 |

## equitorch.nn.models.fairchem.model

### FairchemEnergyModel

| 项目 | 契约 |
|---|---|
| 必需读取 | 所传 backbone 的图字段，随后读取其 `node_embedding`、`batch`、`natoms`。 |
| 条件读取 | `pos`、`atomic_numbers`、`batch`、`natoms`、`charge`、`spin`。 `otf_graph=False` 还需 `edge_index`、`unit_shifts`、`cell`，True 时消费可选 `cell`、`pbc`。类别编码时须有固定键 `conditions`，内部包含准备后的 `charge`、`spin`，物理 `charge`、`spin` 仍用于通道平衡。数据集嵌入启用时须有 `dataset_embedding_route`。 |
| 写入与输出 | `total_energy`，`direct_forces=True` 时写 `forces`，同时返回主干留下的图和特征字段。 |
| 返回与副作用 | 更新主干返回的字典并作为结果返回。 |
| 字段命名 | 所列为默认实际键名，经过本模块 `key_mapping` 解析后使用。 底层主干自己的映射须按其契约配置。 |

### FairchemGradientModel

| 项目 | 契约 |
|---|---|
| 必需读取 | 所传 backbone 的输入字段以及 `pos`、`cell`、`batch`、`natoms`。 |
| 条件读取 | `otf_graph=False` 还需 `edge_index`、`unit_shifts`、`cell`，True 时消费可选 `cell`、`pbc`。类别编码时须有固定键 `conditions`，内部包含准备后的 `charge`、`spin`，物理 `charge`、`spin` 仍用于通道平衡。数据集嵌入启用时须有 `dataset_embedding_route`。 可选 `batch_full` 须与 `batch` 声明同一节点域，物理执行助手在工作图内写入 `batch_full`。 |
| 写入与输出 | 头返回的 `energy` 转写为 `total_energy`。其他声明属性按实际返回写 `embeddings`、`forces`、`stress`、`hessian`，默认 EFS 头始终有 energy 和 embeddings，同时返回原输入字段。 |
| 返回与副作用 | 浅复制输入建立工作图，再将物理头输出合入另一份输入浅副本。 |
| 字段命名 | 所列为默认实际键名，经过本模块 `key_mapping` 解析后使用。 物理助手使用规范 `pos`、`cell`、`batch`、`natoms`，包装先准备这些键。 |

## equitorch.nn.models.fairchem.physical_model

### run_physical_model

| 项目 | 契约 |
|---|---|
| 必需读取 | backbone 和 head 的输入字段，明确读取 `batch`，导数分支读取 `pos`，应力导数读取 `cell`。 |
| 条件读取 | 输入已有 `batch_full` 时校验其形状和值与 `batch` 一致。 |
| 写入与输出 | 工作字典写 `batch_full`、按需要启用 `pos`/`cell` 梯度，最终返回 head 的 `energy`、`forces`、`stress`、`hessian`、`embeddings` 等声明输出。 |
| 返回与副作用 | 建立输入浅副本，再返回物理头结果。 |
| 字段命名 | 固定键名。 |

## equitorch.nn.models.fairchem.stress_head

### MLP_Stress_Head

| 项目 | 契约 |
|---|---|
| 必需读取 | `data_dict["batch"]`、`data_dict["natoms"]`、`emb["node_embedding"]`。 |
| 写入与输出 | `stress`。 |
| 返回与副作用 | 返回仅含所列输出的新字典。 |
| 字段命名 | 固定键名。 |

## equitorch.nn.models.ggnn._base

### EdgeEnergyModel

| 项目 | 契约 |
|---|---|
| 必需读取 | `atom_types`、`edge_vec`、`edge_index`。请求力或应力时还需 `batch`、`cell`、`natoms`。 |
| 条件读取 | 纯能量分支的 `batch`、`natoms` 按 AtomicReduce 的单图/批图规则消费。 |
| 写入与输出 | 返回 `energy`、`atomic_energy`，按 `regress_forces`、`regress_stress` 条件返回 `forces`、`stress`。内部能量流水线写 `x`、`edge_length`、`edge_embedding`、`edge_attr`、`atomic_energy`、`total_energy`。 |
| 返回与副作用 | 返回新的物理输出字典，内部 `forward_energy` 更新传入字典中的特征和能量字段，请求导数时启用 `edge_vec` 的梯度。 |
| 字段命名 | 固定键名。 |

## equitorch.nn.models.ggnn.atomic_reduce

### AtomicReduce

| 项目 | 契约 |
|---|---|
| 必需读取 | `x`、`atom_types`。 |
| 条件读取 | 提供 `batch` 时按图归约，存在 `natoms` 时用其图数，否则由非空 batch 推导图数。无 batch 时作单图求和。 |
| 写入与输出 | `atomic_energy`、`total_energy`。 |
| 返回与副作用 | 更新并返回传入字典。 |
| 字段命名 | 所列为默认实际键名，经过本模块 `key_mapping` 解析后使用。 |

## equitorch.nn.models.ggnn.edge_embedding

### EdgeEmbedding

| 项目 | 契约 |
|---|---|
| 必需读取 | `edge_vec`。 |
| 写入与输出 | `edge_length`、`edge_embedding`、`edge_attr`。 |
| 返回与副作用 | 更新并返回传入字典。 |
| 字段命名 | 所列为默认实际键名，经过本模块 `key_mapping` 解析后使用。 |

## equitorch.nn.models.ggnn.force_output

### ForceStressOutputFromEdge

| 项目 | 契约 |
|---|---|
| 必需读取 | `total_energy`、`edge_vec`、`edge_index`、`batch`、`cell`、`natoms`。 |
| 条件读取 | `edge_vec` 须在能量前向之前连接自动微分。`per_graph` 控制应力归约，`symmetrize` 控制对称化。 |
| 写入与输出 | 字典写入为 ∅，返回 `(forces, stress)` 张量元组。 |
| 返回与副作用 | 消费字典并返回张量元组。 |
| 字段命名 | 固定键名。 |

## equitorch.nn.models.ggnn.interaction_blocks

### InteractionBlock

| 项目 | 契约 |
|---|---|
| 必需读取 | `x`、`edge_index`、`edge_embedding`、`edge_attr`。 |
| 条件读取 | 读取可选的固定键 `lmp_data` 并交给卷积。 |
| 写入与输出 | `x`。 |
| 返回与副作用 | 更新并返回传入字典。 |
| 字段命名 | 所列为默认实际键名，经过本模块 `key_mapping` 解析后使用。 |

## equitorch.nn.models.ggnn.model

### EquFlash

| 项目 | 契约 |
|---|---|
| 必需读取 | `atom_types`、`edge_vec`、`edge_index`。请求力或应力时还需 `batch`、`cell`、`natoms`。 |
| 条件读取 | 纯能量分支的 `batch`、`natoms` 按 AtomicReduce 的单图/批图规则消费。 |
| 写入与输出 | 返回 `energy`、`atomic_energy`，按 `regress_forces`、`regress_stress` 条件返回 `forces`、`stress`。内部能量流水线写 `x`、`edge_length`、`edge_embedding`、`edge_attr`、`atomic_energy`、`total_energy`。 |
| 返回与副作用 | 返回新的物理输出字典，内部 `forward_energy` 更新传入字典中的特征和能量字段，请求导数时启用 `edge_vec` 的梯度。 |
| 字段命名 | 固定键名。 |

构造配置字典必需键 `type_map`、`cutoff_function`、`radial_basis`、`act_scalar`、`act_gate`。其余消费的配置键为 `act_radial`、`channel`、`contraction_channels`、`conv_denominator`、`conv_kwargs`、`convolution_channels`、`cutoff`、`feed_forward`、`irreps_manual`、`is_parity`、`lmax`、`normalize_sph`、`num_convolution_layer`、`regress_forces`、`regress_stress`、`scale`、`self_connection`、`shift`、`symmetric_contraction`、`train_denominator`、`use_bias_in_linear`、`weight_nn_hidden_neurons`，缺省行为按源码 get 的默认值执行。嵌套卷积和前馈 kwargs 交给相应子模块构造器。

## equitorch.nn.models.ggnn.model_v2

### EquFlashV2

| 项目 | 契约 |
|---|---|
| 必需读取 | `atom_types`、`edge_vec`、`edge_index`。请求力或应力时还需 `batch`、`cell`、`natoms`。 |
| 条件读取 | 纯能量分支的 `batch`、`natoms` 按 AtomicReduce 的单图/批图规则消费。 |
| 写入与输出 | 返回 `energy`、`atomic_energy`，按 `regress_forces`、`regress_stress` 条件返回 `forces`、`stress`。内部能量流水线写 `x`、`edge_length`、`edge_embedding`、`edge_attr`、`atomic_energy`、`total_energy`。 |
| 返回与副作用 | 返回新的物理输出字典，内部 `forward_energy` 更新传入字典中的特征和能量字段，请求导数时启用 `edge_vec` 的梯度。 |
| 字段命名 | 固定键名。 |

构造配置字典必需键 `type_map`、`cutoff_function`、`radial_basis`。其余消费的配置键为 `channel`、`conv_kwargs`、`cutoff`、`feedforward_kwargs`、`feedforward_type`、`interaction_kwargs`、`interaction_type`、`irreps_manual`、`is_parity`、`lmax`、`normalize_sph`、`num_convolution_layer`、`regress_forces`、`regress_stress`、`scale`、`shift`，缺省行为按源码 get 的默认值执行。嵌套卷积和前馈 kwargs 交给相应子模块构造器。

## equitorch.nn.models.ggnn.node_embedding

### OneHotNodeEmbedding

| 项目 | 契约 |
|---|---|
| 必需读取 | `atom_types`。 |
| 写入与输出 | `x`。 |
| 返回与副作用 | 更新并返回传入字典。 |
| 字段命名 | 所列为默认实际键名，经过本模块 `key_mapping` 解析后使用。 |

## equitorch.nn.models.ggnn.v2

### FeedForwardBlockV2

| 项目 | 契约 |
|---|---|
| 必需读取 | `x`。 |
| 写入与输出 | `x`。 |
| 返回与副作用 | 更新并返回传入字典。 |
| 字段命名 | 固定键名。 |

### InteractionBlockV2

| 项目 | 契约 |
|---|---|
| 必需读取 | `x`、`edge_index`、`edge_embedding`、`edge_attr`。 |
| 写入与输出 | `x`。 |
| 返回与副作用 | 更新并返回传入字典。 |
| 字段命名 | 固定键名。 |

## equitorch.nn.readouts.gradient

### ForceStressOutput

| 项目 | 契约 |
|---|---|
| 必需读取 | 能量子模块消费的全部输入。位置分支读取 `pos`，边分支读取 `edge_vectors`。子模块结果须含 `total_energy`。 |
| 条件读取 | 实际进入位置与应变分支时消费可选 `cell`，此分支存在 `batch` 时必须提供 `ptr`。没有晶胞时 `stress` 为已声明的空张量。仅位置力及预计算边梯度分支沿各自输入域执行。 |
| 写入与输出 | 位置分支写 `forces`。应力分支还写 `virial`、`stress`，临时写 `_displacement` 并在返回前移除，返回中恢复原 `pos`、`cell`。边分支写 `edge_forces`。 |
| 返回与副作用 | 导数路径在输入浅副本上调用子模块，返回其结果字典。`do_derivatives=False` 直接返回子模块输出。 |
| 字段命名 | 所列为默认实际键名，经过本模块 `key_mapping` 解析后使用。 `_displacement` 是固定内部键。 |

### GradientOutput

| 项目 | 契约 |
|---|---|
| 必需读取 | `scalar_key` 指定的标量字段，默认 `total_energy`，以及 `keys` 中实际存在的求导字段。 |
| 条件读取 | `keys` 中缺失的输入跳过。若没有实际求导字段，不读取 `scalar_key`。 `keys` 缺省为空列表。 |
| 写入与输出 | `prefix + k + suffix`，仅为存在且梯度非 None 的输入 k 写入，默认形如 `grad_pos`。 |
| 返回与副作用 | 返回输入的浅副本，按指定字段启用梯度。 |
| 字段命名 | 字段由 `scalar_key`、`keys`、`prefix`、`suffix` 直接声明。 |

## equitorch.nn.readouts.operator_readout

### OperatorBlockReadout

| 项目 | 契约 |
|---|---|
| 必需读取 | `data["pair_index"]`；多元素字典 `orbitals` 模式另读取 `data["atomic_numbers"]`；`symmetrize != None` 时读取 `data["pair_reverse"]`；`data["pair_shifts"]` 为可选透传字段；节点和 pair 特征另由张量参数传入。 |
| 写入与输出 | `onsite_key`（默认 `onsite_blocks`）、`offsite_key`（默认 `offsite_blocks`）、`pair_index`；多元素字典模式输出 `mask_key`（默认 `orbital_mask`）；输入含 `pair_shifts` 时透传 `pair_shifts`。 |
| 返回与副作用 | 返回仅含所列输出的新字典，pair 元数据与输入共享张量。 |
| 字段命名 | 物理块与掩码写入键名由 `onsite_key`、`offsite_key`、`mask_key` 声明，其余为固定键名。 |

## equitorch.nn.initial_embedding

### ChargeSpinCondition

| 项目 | 契约 |
|---|---|
| 必需读取 | `conditions["charge"]`、`conditions["spin"]`。 |
| 写入与输出 | 返回 `(B,C)` 条件张量。 |
| 返回与副作用 | 消费条件字典，输出为张量。 |
| 字段命名 | 固定键名。 |

## equitorch.nn.models.mace.interaction

### RealAgnosticResidualInteractionBlock

| 项目 | 契约 |
|---|---|
| 必需读取 | `node_attrs`、`node_features`、`edge_attrs`、`edge_embedding`、`edge_index`。 |
| 条件读取 | 可选读取 `edge_cutoff`。 |
| 写入与输出 | `node_features`、固定键 `node_features_sc`。 |
| 返回与副作用 | 更新并返回传入字典。 |
| 字段命名 | 所列为默认实际键名，经过本模块 `key_mapping` 解析后使用。 `node_features_sc` 由外层 product block 消费。 |

## equitorch.nn.models.mace.model

### MACE

| 项目 | 契约 |
|---|---|
| 必需读取 | `pos`、`node_attrs`、`edge_index`、`batch`、`ptr`、`cell`、`unit_shifts`。 |
| 条件读取 | 可选固定键 `head` 指定逐图输出头。配置 joint_embedding 时必需固定键 `conditions`，内部键为 `condition_specs[*].name`。 入口移除已有 `edge_vectors` 缓存，内部按当前位置重建。 |
| 写入与输出 | `node_features`、`edge_vectors`、`edge_lengths`、`edge_attrs`、`edge_embedding`、`total_energy`，固定键 `atomic_energy`、`contributions`、`node_feats`。独立 cutoff 分支写 `edge_cutoff`。交互产生的 `node_features_sc` 在能量流水线内消费后移除。 外层写 `forces`、`virial`、`stress`，应力计算的 `_displacement` 在返回前移除。 |
| 返回与副作用 | 入口建立浅副本，返回包含中间图字段和物理输出的结果。 |
| 字段命名 | 所列为默认实际键名，经过本模块 `key_mapping` 解析后使用。 能量流水线中的固定键沿用 _EnergyModel 的约定。 |

### ScaleShiftMACE

| 项目 | 契约 |
|---|---|
| 必需读取 | `pos`、`node_attrs`、`edge_index`、`batch`、`ptr`、`cell`、`unit_shifts`。 |
| 条件读取 | 可选固定键 `head` 指定逐图输出头。配置 joint_embedding 时必需固定键 `conditions`，内部键为 `condition_specs[*].name`。 |
| 写入与输出 | `node_features`、`edge_vectors`、`edge_lengths`、`edge_attrs`、`edge_embedding`、`total_energy`，固定键 `atomic_energy`、`contributions`、`node_feats`。独立 cutoff 分支写 `edge_cutoff`。交互产生的 `node_features_sc` 在能量流水线内消费后移除。 另写固定键 `interaction_energy`，外层写 `forces`、`virial`、`stress`。 |
| 返回与副作用 | 入口及导数封装使用浅副本，返回完整中间字段和物理输出。 |
| 字段命名 | 所列为默认实际键名，经过本模块 `key_mapping` 解析后使用。 缩放后的 `interaction_energy` 等能量明细为固定键。 |

### _EnergyModel

| 项目 | 契约 |
|---|---|
| 必需读取 | `pos`、`node_attrs`、`edge_index`、`batch`、`ptr`、`cell`、`unit_shifts`。 |
| 条件读取 | 可选固定键 `head` 指定逐图输出头。配置 joint_embedding 时必需固定键 `conditions`，内部键为 `condition_specs[*].name`。 |
| 写入与输出 | `node_features`、`edge_vectors`、`edge_lengths`、`edge_attrs`、`edge_embedding`、`total_energy`，固定键 `atomic_energy`、`contributions`、`node_feats`。独立 cutoff 分支写 `edge_cutoff`。交互产生的 `node_features_sc` 在能量流水线内消费后移除。 配置 scale_shift 时另写固定键 `interaction_energy`。 |
| 返回与副作用 | 更新并返回传入字典。 |
| 字段命名 | 所列为默认实际键名，经过本模块 `key_mapping` 解析后使用。 `atomic_energy`、`contributions`、`node_feats`、`head`、`conditions`、`node_features_sc` 是固定键。 |

## equitorch.nn.models.nequip.atomwise

### AtomwiseReduce

| 项目 | 契约 |
|---|---|
| 必需读取 | `field` 指定的节点字段。 |
| 条件读取 | 有批次时同时读取 `batch`、`ptr`，无 `batch` 时将输入作为单图归约。 |
| 写入与输出 | `out_field`，缺省名为 `f"{reduce}_{field}"`。normalized_sum 在构造时转为 sum，故其默认输出名为 `f"sum_{field}"`。 |
| 返回与副作用 | 更新并返回传入字典。 |
| 字段命名 | 构造字段名再经 `key_mapping` 解析。 |

### ScalarMLP

| 项目 | 契约 |
|---|---|
| 必需读取 | `field` 指定的字段，默认 `node_features`。 |
| 写入与输出 | `out_field`，缺省时覆盖输入 `field`。 |
| 返回与副作用 | 更新并返回传入字典。 |
| 字段命名 | 构造字段名再经 `key_mapping` 解析。 |

## equitorch.nn.models.nequip.convnetlayer

### ConvNetLayer

| 项目 | 契约 |
|---|---|
| 必需读取 | `node_features` 及所传卷积子模块消费的字段。 |
| 条件读取 | 标准 InteractionBlock 消费 `edge_index`、`edge_attrs`、`edge_embedding`，按开关消费 `node_attrs`、`atom_types`、`feature_norm_factor`。 |
| 写入与输出 | `node_features` 及卷积子模块写入的缓存。 |
| 返回与副作用 | 更新并返回传入字典。 |
| 字段命名 | 所列为默认实际键名，经过本模块 `key_mapping` 解析后使用。 |

## equitorch.nn.models.nequip.embedding

### ApplyFactor

| 项目 | 契约 |
|---|---|
| 必需读取 | `in_field` 指定的字段。 |
| 写入与输出 | `out_field` 指定的字段，缺省时覆盖 `in_field`。 |
| 返回与副作用 | 更新并返回传入字典。 |
| 字段命名 | 先采用 `in_field`、`out_field` 设定，再按 `key_mapping` 解析实际键名。 |

### BesselEdgeLengthEncoding

| 项目 | 契约 |
|---|---|
| 必需读取 | `norm_length`。 |
| 写入与输出 | `edge_embedding`、`edge_cutoff`。 |
| 返回与副作用 | 更新并返回传入字典。 |
| 字段命名 | 所列为默认实际键名，经过本模块 `key_mapping` 解析后使用。 |

### EdgeLengthNormalizer

| 项目 | 契约 |
|---|---|
| 必需读取 | `edge_lengths`，可由几何辅助过程准备。 |
| 条件读取 | 优先消费 `edge_vectors` 缓存。缺少向量时读取 `pos`、`edge_index`，提供 `cell` 时还读取 `unit_shifts` 和可选 `batch`。长度分支消费或补算 `edge_lengths`。 逐边类型分支使用现成 `edge_type`，或从 `atom_types` 和 `edge_index` 收集两端类型。 |
| 写入与输出 | `norm_length`。需要几何准备时写 `edge_vectors`、`edge_lengths`。逐边类型分支通过 setdefault 写 `edge_type`。 |
| 返回与副作用 | 更新并返回传入字典。 |
| 字段命名 | 所列为默认实际键名，经过本模块 `key_mapping` 解析后使用。 |

### NodeTypeEmbed

| 项目 | 契约 |
|---|---|
| 必需读取 | `atom_types`。 |
| 条件读取 | 启用类别图条件时读取固定外层键 `conditions`，内部键为 `condition_specs` 中的 `name`，通常来自 `categorical_graph_field_embed[*]["field"]`。提供 `batch` 时按其广播图条件。 |
| 写入与输出 | `node_attrs`。`set_features=True` 时还写 `node_features`。 |
| 返回与副作用 | 更新并返回传入字典。 |
| 字段命名 | 所列为默认实际键名，经过本模块 `key_mapping` 解析后使用。 外层 `conditions` 及其内层条件名按准备后的名称直接读取。 |

### SphericalHarmonicEdgeAttrs

| 项目 | 契约 |
|---|---|
| 必需读取 | `edge_vectors`，可由几何辅助过程准备。 |
| 条件读取 | 优先消费 `edge_vectors` 缓存。缺少向量时读取 `pos`、`edge_index`，提供 `cell` 时还读取 `unit_shifts` 和可选 `batch`。本模块的辅助调用关闭长度求值。 |
| 写入与输出 | `edge_attrs`。缺少几何缓存时补写 `edge_vectors`。 |
| 返回与副作用 | 更新并返回传入字典。 |
| 字段命名 | 所列为默认实际键名，经过本模块 `key_mapping` 解析后使用。 |

### with_edge_vectors_

| 项目 | 契约 |
|---|---|
| 必需读取 | 优先读取 `keys["edge_vectors"]` 指定字段。缺省时读 `keys["pos"]`、`keys["edge_index"]`，存在晶胞时还读 `keys["cell"]`、`keys["unit_shifts"]` 和可选 `keys["batch"]`。 |
| 条件读取 | 默认键对应 `edge_vectors`、`pos`、`edge_index`、`cell`、`unit_shifts`、`batch`、`edge_lengths`。 |
| 写入与输出 | 缺少向量时写 `keys["edge_vectors"]`。with_lengths=True 时若重算向量或缺少长度，则写 `keys["edge_length"]`。 |
| 返回与副作用 | 更新并返回传入字典。 |
| 字段命名 | `keys` 是已经解析好的逻辑名到实际字段名映射，本助手直接使用其值。 |

## equitorch.nn.graph_model

NequIP 和 Allegro 使用这两个共享图容器。

### GraphModel

| 项目 | 契约 |
|---|---|
| 必需读取 | `model_input_fields` 指定且在输入中存在的键。 |
| 条件读取 | 字段列表缺省时取 `model.irreps_in` 的键，若为空则使用默认输入集合 `conditions`、`pos`、`atom_types`、`edge_index`、`cell`、`pbc`、`batch`、`ptr`、`edge_vectors`、`unit_shifts`、`edge_lengths`、`edge_attrs`、`edge_embedding`、`node_attrs`、`node_features`、`norm_length`。 |
| 写入与输出 | 输出完全采用 `model` 的结果字段，默认能量/导数流水线输出 `total_energy`、`forces`、`stress`、`virial` 等。 |
| 返回与副作用 | 先新建过滤后的输入字典，再返回内部模型结果。 |
| 字段命名 | 字段过滤使用实际字符串名，子模块映射单独配置。 |

### SequentialGraphNetwork

| 项目 | 契约 |
|---|---|
| 必需读取 | 按 `modules` 的顺序消费各子模块声明的输入字段，前一层输出作为后一层输入。 |
| 条件读取 | 构造字典 `modules` 的键是模块注册名，默认 NequIP 流水线依次写入 `node_attrs`、`node_features`、`norm_length`、`edge_embedding`、`edge_attrs`、`atomic_energy`、`total_energy` 等字段。 |
| 写入与输出 | 执行中产生各子模块声明的字段，最终输出键采用最后一个子模块实际返回的字典。 |
| 返回与副作用 | 返回最后一个子模块的结果字典。具体对象是否原位返回由子模块决定。 |
| 字段命名 | 映射分别由子模块声明。 |

## equitorch.nn.models.nequip.interaction_block

### InteractionBlock

| 项目 | 契约 |
|---|---|
| 必需读取 | `node_features`、`edge_attrs`、`edge_embedding`、`edge_index`。 |
| 条件读取 | `use_sc=True` 时读取 `node_attrs`。逐类型归一化分支读取 `atom_types`，已有 `feature_norm_factor` 缓存按内层契约处理。 |
| 写入与输出 | `node_features`，内层邻居归一化可能写 `feature_norm_factor`。 |
| 返回与副作用 | 更新并返回传入字典。 |
| 字段命名 | 所列为默认实际键名，经过本模块 `key_mapping` 解析后使用。 构造时 `irreps_in` 字典声明 `node_features`、`node_attrs`、`edge_attrs`、`edge_embedding` 等对应表示。 |

## equitorch.nn.models.nequip.norm

### AvgNumNeighborsNorm

| 项目 | 契约 |
|---|---|
| 必需读取 | `node_features`。 |
| 条件读取 | 若 `feature_norm_factor` 的节点行数适用则直接消费缓存。逐类型查表且没有适用缓存时还读取 `atom_types`。 |
| 写入与输出 | `node_features`，需要重建归一化因子时还写 `feature_norm_factor`。 |
| 返回与副作用 | 更新并返回传入字典。 |
| 字段命名 | 所列为默认实际键名，经过本模块 `key_mapping` 解析后使用。 |

## equitorch.nn.models.nequip.pair_potential

### AddRadialCutoffToData

| 项目 | 契约 |
|---|---|
| 必需读取 | 缺少 `edge_cutoff` 时读取 `norm_length`。 |
| 条件读取 | 已有 `edge_cutoff` 时直接返回。 |
| 写入与输出 | 缺少时写 `edge_cutoff`。 |
| 返回与副作用 | 更新并返回传入字典。 |
| 字段命名 | 固定键名。 |

### ZBL

| 项目 | 契约 |
|---|---|
| 必需读取 | `atom_types`、`edge_index`、`norm_length`、`edge_lengths`。 |
| 条件读取 | 优先消费 `edge_vectors` 缓存。缺少向量时读取 `pos`、`edge_index`，提供 `cell` 时还读取 `unit_shifts` 和可选 `batch`。长度分支消费或补算 `edge_lengths`。 可选消费先前的 `atomic_energy`。 |
| 写入与输出 | `per_atom_energy_field`，默认 `atomic_energy`，已有原子能时累加。几何准备可能写 `edge_vectors`、`edge_lengths`。 |
| 返回与副作用 | 更新并返回传入字典。 |
| 字段命名 | 所列为默认实际键名，经过本模块 `key_mapping` 解析后使用。 `per_atom_energy_field` 按显式参数原样使用。 |

## equitorch.nn.normalization

### IrrepsScaleShift

| 项目 | 契约 |
|---|---|
| 必需读取 | `shift_irreps` 与 `scale_irreps` 的键并集对应的输入字段。 |
| 条件读取 | `per_type=True` 时还必须读取 `type_key`，默认 `atom_types`。 |
| 写入与输出 | 缩放字段写 `scale_prefix + key + scale_suffix`。仅平移字段写 `shift_prefix + key + shift_suffix`。同时平移与缩放的字段使用缩放输出名。 |
| 返回与副作用 | 更新并返回传入字典。 |
| 字段命名 | 直接采用表示字典的字段名及 `type_key`，输出名由前后缀构造。 |

构造字典 `shift_irreps`、`scale_irreps`、`shifts`、`scales` 均按对应输入字段名索引。

## equitorch.nn.readouts.physical_readout

### DenoisingReadout

| 项目 | 契约 |
|---|---|
| 必需读取 | 输入为能量、干净力、去噪力、类型、图索引与掩码等显式张量参数。 |
| 写入与输出 | `atomic_energy`、`total_energy`、`forces`、`normalized_atomic_energy`、`normalized_total_energy`、`normalized_forces`、`normalized_clean_forces`、`normalized_denoising_forces`、`atom_mask`。 |
| 返回与副作用 | 返回仅含所列输出的新字典。 |
| 字段命名 | 固定键名。 |

## equitorch.nn.models.qhnet.model

### QHNet

| 项目 | 契约 |
|---|---|
| 必需读取 | 已准备输入消费 `pos`、`atomic_numbers`、`edge_index`、`pair_index`、`pair_reverse`。 |
| 条件读取 | 缺少图域时调用 `prepare_edge_domain`，原始输入须有 `pos` 和 `atomic_numbers` 或 `atoms`，可选 `batch`、`ptr`。完整矩阵模式读取 `matrix_index`、`matrix_shape`，缺少时由 `pair_matrix_indices` 生成。 |
| 写入与输出 | `keep_blocks=True` 返回 `hamiltonian_diagonal_blocks`、`hamiltonian_non_diagonal_blocks`，否则返回 `hamiltonian`。 |
| 返回与副作用 | 返回仅含所列输出的新字典。 |
| 字段命名 | 固定键名。 |

## equitorch.nn.models.qhnet_v2.model

### QHNetV2

| 项目 | 契约 |
|---|---|
| 必需读取 | 已准备输入消费 `pos`、`atomic_numbers`、`edge_index`、`pair_index`、`pair_reverse`、`pair_shifts`。提供 `cell` 时还读取 `unit_shifts`、`batch`。 |
| 条件读取 | 缺少 `pair_reverse` 时调用 prepare，原始输入需 `pos`、`atomic_numbers`，可选 `batch`、`cell`、`pbc`、消息/pair 索引及平移，准备完整分子 pair 域。 |
| 写入与输出 | `onsite_blocks`、`offsite_blocks`、`orbital_mask`、`pair_index`、`pair_shifts`。 |
| 返回与副作用 | 返回仅含所列输出的新字典。 |
| 字段命名 | 固定键名。 |

## equitorch.processing.graph

### radius_graph

| 项目 | 契约 |
|---|---|
| 必需读取 | 通过 `pos`、`batch`、`num_graphs`、`cutoff` 张量/标量参数传入几何与图归属。 |
| 条件读取 | 可选 `cell`、`pbc` 控制周期搜索。 |
| 写入与输出 | `edge_index`、`unit_shifts`、`nedges`、`cell`、`pbc`。 |
| 返回与副作用 | 返回仅含所列输出的新字典。 |
| 字段命名 | 固定键名。 |

### prepare_edge_domain

| 项目 | 契约 |
|---|---|
| 必需读取 | `pos`、`atomic_numbers`（可选兼容 `atoms`）。 |
| 条件读取 | 可消费 `batch`、`ptr`、`cell`、`pbc`，以及由 `edge_index_key`、`shifts_key` 指定的已有边字段。 |
| 写入与输出 | 标准化 `atomic_numbers`、`batch`（`contiguous=True` 时含 `ptr`）、`edge_index_key`、可选 `shifts_key`、`reverse_key` 与 `nedges_key`。 |
| 返回与副作用 | 返回输入浅副本，统一完成周期/非周期边域准备与校验。 |
| 字段命名 | `edge_index_key`、`shifts_key`、`reverse_key`、`nedges_key` 由调用方显式指定。 |

## equitorch.nn.models.qhflow2.model

### QHFlowBackbone

| 项目 | 契约 |
|---|---|
| 必需读取 | `pos`、`atomic_numbers`、`t`、`edge_index`、`pair_index`、`pair_reverse`、`pair_message_index`，以及独立参数 `conditions`。 |
| 条件读取 | 可选 `batch`、`ptr` 等图域字段；几何与时刻输入在完整网络中由 `QHFlow2` 统一准备。 |
| 写入与输出 | 返回节点与边特征二元组 `(node_features, edge_features)`。 |
| 返回与副作用 | 只读输入字典，不修改原字典。 |
| 字段命名 | 固定键名，完整图域约定见[QHFlow2 网络页面](../networks/qhflow2.md#inputs)。 |

### QHFlow2

| 项目 | 契约 |
|---|---|
| 必需读取 | 已准备输入消费 `pos`、`atomic_numbers`、`t`、`edge_index`、`pair_index`、`pair_reverse`、`pair_message_index`，以及张量参数 `H`（`(N,14,14)`）。 |
| 条件读取 | 缺少 `pair_message_index` 时调用 `prepare`（基于 `prepare_edge_domain` 返回浅副本并保留连续输入梯度）；启用初始/重叠矩阵条件时读取 `diagonal_init_ham`、`diagonal_overlap`。 |
| 写入与输出 | `hamiltonian_diagonal_blocks`、`hamiltonian_non_diagonal_blocks`、`pair_index`、`pair_vectors`；`o3=False`（SO(3) 配置）时还返回 `node_attr`、`node_attr_init`、`fii`、`fij`。 |
| 返回与副作用 | `forward` 返回仅含所列输出的新字典；`prepare` 与 `convert_atomic_data` 返回浅副本。 |
| 字段命名 | 固定键名。 |
