# Dictionary Consumption and Write Contracts

This page lists the read and write rules for runtime data dictionaries, embedding dictionaries, and condition dictionaries item by item according to the current implementation (API docstrings provide the same contracts in sync).

## Return and Tensor-Sharing Policies

| Return Mode | Behavior |
|---|---|
| **In-place** | Writes output keys directly onto the passed dictionary and returns that dictionary, preserving all existing fields. |
| **Shallow Copy** | Copies the key-to-tensor reference mapping before writing output keys; unmodified input tensors and the computation graph remain shared, and tensor operations such as `requires_grad_` take effect per implementation. |
| **New Dict** | Contains only the output keys declared by the module and does not carry over unrelated fields from the input. |

> Naming note: In interfaces such as GGNN, the parameter name `batch` denotes the **input data dictionary**, while `batch["batch"]` inside it is the node-to-graph index tensor; `data` and `emb`/`embedding` dictionaries for multi-argument signatures are listed separately in their respective sections.

## `key_mapping` and Dynamic Fields

`key_mapping` maps **default concrete key names** to **caller-customized key names**: it is resolved at construction time by `_resolve_keys` (supporting literal key names and regex rules). For example:

```python
key_mapping = {"edge_lengths": "r", "norm_length": "u"}
```

means the module reads edge lengths from `r` and writes normalized lengths to `u` (note that the default concrete key for the logical slot `edge_length` is `edge_lengths`, so the concrete field string must be used when configuring).

- **Mappable Keys vs. Fixed Internal Keys**: Construction representation dictionaries `irreps_in` are indexed by their corresponding field parameters (or class `Args` declarations); internal keys hardcoded in the implementation are explicitly noted in the "Field Naming" row of each table.
- **Condition Keys**: Condition names are enumerated by `ConditionSpec.name`, and `source_key` can be specified to designate the source key during data preparation; key names derived from prefixes/suffixes, head registration names, `dataset_names`, or `output_domains` are listed in the corresponding module tables.

## equitorch.data.conditions

### prepare_conditions

| Item | Contract |
|---|---|
| Required Reads | `values[spec.source_key or spec.name]`, with all source fields enumerated by `specs`. |
| Conditional Reads | Each condition uses `num_nodes` or `num_graphs` rows depending on scope. |
| Writes & Outputs | Keys of the new condition dictionary are each `spec.name`. |
| Return & Side Effects | Returns a new canonical condition dictionary. |
| Field Naming | This function handles conversion from source keys to model condition names; model forward consumes canonical condition names. |

## equitorch.nn.models.allegro._allegro

### Allegro_Module

| Item | Contract |
|---|---|
| Required Reads | `tensor_basis_in_field` (default `edge_attrs`), `tensor_features_in_field` (default `edge_features`), `scalar_in_field` (default `edge_embedding`), and `edge_index`. |
| Conditional Reads | Must provide `pos` or `atom_types` to declare the number of nodes. Per-type neighbor normalization reads `atom_types`, and an applicable `feature_norm_factor` cache may also be consumed. |
| Writes & Outputs | `scalar_out_field` (default `edge_features`), intermediate key `node_features_allegro_env`, and `feature_norm_factor` from inner normalization. |
| Return & Side Effects | Updates and returns the input dictionary in place. |
| Field Naming | Field parameters and temporary default names are resolved via `key_mapping`. `irreps_in` must declare the three feature input fields. |

## equitorch.nn.models.allegro.edgeembed

### ProductTypeEmbedding

| Item | Contract |
|---|---|
| Required Reads | `radial_features_in_field`, default `edge_embedding`. |
| Conditional Reads | Reads `edge_type_field` first if present; otherwise reads `atom_types` and `edge_index` to generate endpoint types. |
| Writes & Outputs | `edge_embed_out_field`, default `edge_embedding`. When missing, writes `edge_type_field` (default `edge_type`) via setdefault. |
| Return & Side Effects | Updates and returns the input dictionary in place. |
| Field Naming | Uses field parameters first, then resolves via `key_mapping`. Construction `irreps_in` declares input irreps keyed by `radial_features_in_field`. |

## equitorch.nn.models.allegro.edgewise

### EdgewiseReduce

| Item | Contract |
|---|---|
| Required Reads | Per-edge field specified by `field`, and `edge_index`. Must have `pos` or `atom_types` to declare the number of nodes. |
| Conditional Reads | Per-type normalization reads `atom_types`; an existing applicable `feature_norm_factor` is consumed according to the inner policy. |
| Writes & Outputs | `out_field` (defaults to `f"{reduce}_{field}"`), intermediate key `node_features_allegro_edgewise`, and inner normalization may write `feature_norm_factor`. |
| Return & Side Effects | Updates and returns the input dictionary in place. |
| Field Naming | Field parameters, temporary default names, and normalization fields are used via resolved mapping. |

## equitorch.nn.models.allegro.scalarembed

### TwoBodySplineScalarEmbed

| Item | Contract |
|---|---|
| Required Reads | `norm_length_field`, default `norm_length`. |
| Conditional Reads | Reads `edge_type_field` first if present; otherwise consumes `atom_types` and `edge_index`. |
| Writes & Outputs | `scalar_embed_field` (default `edge_embedding`), and writes `edge_type_field` (default `edge_type`) when missing. |
| Return & Side Effects | Updates and returns the input dictionary in place. |
| Field Naming | Uses field parameters first, then resolves via `key_mapping`. |

## equitorch.nn.models.allegro.tensorembed

### TwoBodySphericalHarmonicTensorEmbed

| Item | Contract |
|---|---|
| Required Reads | `scalar_embedding_in_field` (default `edge_embedding`) and `edge_vectors`. |
| Conditional Reads | Consumes cached `edge_vectors` first. When vectors are missing, reads `pos` and `edge_index`, and also reads `unit_shifts` and optional `batch` when `cell` is provided. Geometric length evaluation is disabled in this module. |
| Writes & Outputs | `tensor_basis_out_field` (default `edge_attrs`) and `tensor_embedding_out_field` (default `edge_features`). Backfills `edge_vectors` when geometry preparation is needed. |
| Return & Side Effects | Updates and returns the input dictionary in place. |
| Field Naming | Field parameters and geometric default names are resolved via `key_mapping`; construction `irreps_in` declares irreps under the scalar input field name. |

## equitorch.nn.conditioning

### ScalarConditionEmbedding

| Item | Contract |
|---|---|
| Required Reads | `features[spec.name]`, with each key explicitly listed by `specs` at construction time. |
| Conditional Reads | Graph conditions are broadcast via the tensor argument `batch`, with the number of graph rows specified by `num_graphs`. |
| Writes & Outputs | Returns tensor `(N,out_dim)`. |
| Return & Side Effects | Reads the condition dictionary and outputs a tensor. |
| Field Naming | Condition names are fixed to `ConditionSpec.name`; raw source keys are handled in `prepare_conditions`. |

## equitorch.nn.models.deeph2.model

### DeepH2

| Item | Contract |
|---|---|
| Required Reads | Prepared inputs consume `pos`, `atomic_numbers`, `edge_index`, `pair_index`, `pair_reverse`, and `pair_shifts`. When `cell` is provided, also reads `unit_shifts` and `batch`. |
| Conditional Reads | Runs prepare when `pair_reverse` is missing; raw inputs are `pos` and `atomic_numbers`, with optional `batch`, `cell`, `pbc`, `edge_index`, and `unit_shifts`. The pair domain must be consistent with message edges and periodic lattice shifts. Spin configuration changes block shapes and complex dtypes. |
| Writes & Outputs | `onsite_blocks`, `offsite_blocks`, `orbital_mask`, `pair_index`, and `pair_shifts`. |
| Return & Side Effects | Returns a new dictionary containing only the listed outputs. |
| Field Naming | Fixed key names. |

## equitorch.nn.readouts.denoising

### DenoisingFitting

| Item | Contract |
|---|---|
| Required Reads | Inputs are passed via tensor arguments such as `descriptor`, `latent`, `types`, and `batch`. |
| Conditional Reads | `mask` controls selection of `dforce` between clean forces and denoising vectors. `frame` and `atomic` are consumed according to the fitting configuration. |
| Writes & Outputs | `energy`, `dforce`, `clean_dforce`, and `denoising_dforce`. |
| Return & Side Effects | Returns a new dictionary containing only the listed outputs. |
| Field Naming | Fixed key names. |

## equitorch.nn.models.dpa4

### SeZMDescriptor

| Item | Contract |
|---|---|
| Required Reads | `pos`, `atom_types`, `edge_index`, `edge_vectors`, `edge_mask`, `batch`, and `ptr`. |
| Conditional Reads | When charge/spin encoding is enabled, consumes `conditions["charge"]` and `conditions["spin"]`; if omitted and default_condition_indices is configured, uses internal defaults. Optional `node_seed_features` is added to the full initial latent representation. |
| Writes & Outputs | `descriptor` and `node_features`. |
| Return & Side Effects | Returns a shallow copy of the input with final descriptors and node representations written. |
| Field Naming | Fixed key names. |

### SeZMModel

| Item | Contract |
|---|---|
| Required Reads | `pos`, `atom_types`, `edge_index`, `edge_vectors`, `edge_mask`, `batch`, and `ptr`. |
| Conditional Reads | Follows SeZMDescriptor for `conditions`. Fitting configuration consumes `frame_parameters` and `atomic_parameters` as needed. Conservative derivatives may read `edge_scatter_index`, `scatter_batch`, and `coordinate_correction`, with the first two defaulting to `edge_index` and `batch`. `dens` may read `force_input` and `noise_mask`, defaulting to zero forces and an all-False mask. When `edge_cell_shift` exists, geometry is detached in the `dens` working graph. |
| Writes & Outputs | `ener`/`energy()` writes `descriptor`, `node_features`, `atomic_energy`, `total_energy`, `atom_mask`, `atomic_features`, and `structural_features`. When `ener` has `derivatives=True`, also writes `forces`, `atomic_virial`, and `virial`. `dens` writes `descriptor`, `node_features`, `node_seed_features`, `atomic_energy`, `total_energy`, `forces`, `atom_mask`, `normalized_atomic_energy`, `normalized_total_energy`, `normalized_forces`, `normalized_clean_forces`, and `normalized_denoising_forces`. The working dictionary overwrites `edge_vectors` and converts `frame_parameters` and `atomic_parameters` as needed; the `dens` working dictionary also overwrites `pos` and `edge_cell_shift` when present. |
| Return & Side Effects | Writes into the working shallow copy and descriptor results. `energy()` returns a differentiable energy dictionary; the `dens` branch writes `node_seed_features` in the working dictionary. |
| Field Naming | Fixed key names. |

Internal descriptor results must contain `descriptor` and `node_features`; denoising fitting results must contain `energy`, `clean_dforce`, and `denoising_dforce`. The conservative branch with `derivatives=True` prepares `edge_vectors` as an independent differentiable leaf tensor.

## equitorch.nn.models.equiformer_v2.model

### EquiformerV2EnergyModel

| Item | Contract |
|---|---|
| Required Reads | `pos`, `atomic_numbers`, `edge_index`, `edge_vectors`, `edge_lengths`, `batch`, and `ptr`. |
| Writes & Outputs | `total_energy` and `forces`. |
| Return & Side Effects | Updates and returns the input dictionary in place. |
| Field Naming | Listed keys are the default concrete key names, resolved through this module's `key_mapping`. |

## equitorch.nn.models.equiformer_v3.model

### EquiformerV3EnergyModel

| Item | Contract |
|---|---|
| Required Reads | `pos`, `atomic_numbers`, `batch`, and `ptr`. Precomputed-graph mode also reads `edge_index`. |
| Conditional Reads | Precomputed-graph mode reads cached pairs `edge_vectors` and `edge_lengths` first; otherwise recomputes using `unit_shifts` and `cell`, or consumes `edge_cell_shift` (defaulting to zero). On-the-fly graph mode reads optional `cell` and `pbc`. The fixed key `_displacement` is used for strain correction on existing Cartesian shifts. |
| Writes & Outputs | `total_energy`, and writes `forces` and `stress` when force/stress heads are configured. When `otf_graph=True`, also writes `edge_index`, `edge_vectors`, `edge_lengths`, `unit_shifts`, and `edge_cell_shift`. |
| Return & Side Effects | Updates and returns the input dictionary in place. |
| Field Naming | Listed keys are the default concrete key names, resolved through this module's `key_mapping`. `_displacement` is a fixed internal key. |

### EquiformerV3GradientModel

| Item | Contract |
|---|---|
| Required Reads | Geometry, element, and graph-domain inputs of EquiformerV3EnergyModel; position derivatives consume `pos`. |
| Conditional Reads | When `regress_stress=True`, enters the position-and-strain branch using graph-domain `batch`, `ptr`, and optional `cell`. Existing `edge_vectors` are removed at entry so submodules rebuild current geometry. The internal `_displacement` in the strain branch is removed before returning. |
| Writes & Outputs | Energy submodule results and `forces`. When `regress_stress=True`, also writes `virial` and `stress`; without `cell`, `stress` is an empty tensor. |
| Return & Side Effects | Shallow-copies at entry, then ForceStressOutput returns the graph dictionary containing energy and derivatives. |
| Field Naming | Listed keys are the default concrete key names, resolved through this module's `key_mapping`. |

## equitorch.nn.models.esen.backbone

### ESENBackbone

| Item | Contract |
|---|---|
| Required Reads | `pos`, `atomic_numbers`, `edge_index`, `batch`, and `natoms`. |
| Conditional Reads | `unit_shifts` must be provided when `cell` is provided. Gradient stress configuration requires a valid `cell`; `displacement` is a differentiable strain tensor, or `None` otherwise. |
| Writes & Outputs | `node_embedding`, `displacement`, `orig_cell`, `edge_distance`, `edge_distance_vec`, and writes the current evaluation geometry `pos`, updating `cell` when a unit cell is present. |
| Return & Side Effects | Shallow-copies the input first, then returns a dictionary containing original graph fields and backbone outputs. |
| Field Naming | Fixed key names. |

## equitorch.nn.models.esen.denoising

### ESENDeNSBackbone

| Item | Contract |
|---|---|
| Required Reads | `pos`, `atomic_numbers`, `edge_index`, `batch`, and `natoms`. |
| Conditional Reads | `unit_shifts` must be provided when `cell` is provided. Gradient stress configuration requires a valid `cell`; `displacement` is a differentiable strain tensor, or `None` otherwise. When fixed key `denoising_pos_forward=True`, consumes `forces`; when `noise_mask` exists, applies per-atom masking to force conditioning. |
| Writes & Outputs | `node_embedding`, `displacement`, `orig_cell`, `edge_distance`, `edge_distance_vec`, and writes the current evaluation geometry `pos`, updating `cell` when a unit cell is present. |
| Return & Side Effects | Uses ESENBackbone's shallow-copy and backbone output policy. |
| Field Naming | Fixed key names. |

### ESENDeNSModel

| Item | Contract |
|---|---|
| Required Reads | `pos`, `atomic_numbers`, `edge_index`, `batch`, and `natoms`. |
| Conditional Reads | `unit_shifts` must be provided when `cell` is provided. Gradient stress configuration requires a valid `cell`; `displacement` is a differentiable strain tensor, or `None` otherwise. When `denoising_pos_forward=True`, inputs also require `forces` and optional `noise_mask`, which the readout uses to replace exposed `forces`. |
| Writes & Outputs | Always returns `node_embedding`; energy/direct/gradient modes write `total_energy`, while force mode keeps only force readout. Returns `forces` and `stress` according to mode and regression switches. |
| Return & Side Effects | Runs the denoising backbone first, then returns a separate physical readout dictionary. |
| Field Naming | Fixed key names. |

### ESENDeNSReadout

| Item | Contract |
|---|---|
| Required Reads | `node_embedding`. Energy reduction reads `batch` and `natoms`, gradient forces read `pos`, and gradient stress also reads `displacement` and `cell`. |
| Conditional Reads | Fixed key `denoising_pos_forward` and optional `noise_mask` control clean/denoising selection for `forces`. Gradient denoising position mode sets energy to zero. |
| Writes & Outputs | Always returns `node_embedding`; energy/direct/gradient modes write `total_energy`, while force mode keeps only force readout. Returns `forces` and `stress` according to mode and regression switches. |
| Return & Side Effects | Returns a new dictionary containing only the listed outputs. |
| Field Naming | Fixed key names. |

## equitorch.nn.models.esen.model

### ESENHydraModel

| Item | Contract |
|---|---|
| Required Reads | Backbone consumes all fields of ESENBackbone/ESENDeNSBackbone; each readout head consumes prepared `data` and `embedding`. |
| Conditional Reads | ESENReadout's `total_energy` is renamed to `energy` inside Hydra, and `node_embedding` is removed from that head's result. Dynamic output names for rank2 are used per head configuration. |
| Writes & Outputs | When `pass_through=False`, outer keys are the registered names of `output_heads` and values are each head's output dictionary. When True, directly unpacks each head's output keys such as `energy`, `forces`, `stress`, etc. |
| Return & Side Effects | Returns a new dictionary; in unpacked mode, duplicate keys are overwritten by later-executed heads. |
| Field Naming | Determined jointly by readout head registration names and each head's own field conventions. |

### ESENModel

| Item | Contract |
|---|---|
| Required Reads | `pos`, `atomic_numbers`, `edge_index`, `batch`, and `natoms`. |
| Conditional Reads | `unit_shifts` must be provided when `cell` is provided. Gradient stress configuration requires a valid `cell`; `displacement` is a differentiable strain tensor, or `None` otherwise. |
| Writes & Outputs | Always returns `node_embedding`; energy/direct/gradient modes write `total_energy`, while force mode keeps only force readout. Returns `forces` and `stress` according to mode and regression switches. |
| Return & Side Effects | Backbone generates geometry and features on a shallow copy; readout returns a new physical output dictionary. |
| Field Naming | Fixed key names. |

### ESENReadout

| Item | Contract |
|---|---|
| Required Reads | `node_embedding`. Energy reduction reads `batch` and `natoms`, gradient forces read `pos`, and gradient stress also reads `displacement` and `cell`. |
| Conditional Reads | An evaluated backbone dictionary must be passed in. Geometric endpoints must be connected to the energy graph. |
| Writes & Outputs | Always returns `node_embedding`; energy/direct/gradient modes write `total_energy`, while force mode keeps only force readout. Returns `forces` and `stress` according to mode and regression switches. |
| Return & Side Effects | Returns a new dictionary containing only the listed outputs. |
| Field Naming | Fixed key names. |

## equitorch.nn.models.esen.rank2

### ESENRank2Head

| Item | Contract |
|---|---|
| Required Reads | `data["batch"]`, `data["natoms"]`, plus `embedding["node_embedding"]`, `embedding["edge_index"]`, and `embedding["edge_distance_vec"]`. |
| Writes & Outputs | `output_name`, default `stress`. When `decompose=True`, also writes `output_name + "_isotropic"` and `output_name + "_anisotropic"` (default `stress_isotropic`, `stress_anisotropic`). |
| Return & Side Effects | Returns a new dictionary containing only the listed outputs. |
| Field Naming | Field keys are fixed; output key prefix is specified by `output_name`. |

## equitorch.nn.models.fairchem.dataset_head

### DatasetExpertHead

| Item | Contract |
|---|---|
| Required Reads | `data["dataset"]`, `data["natoms"]`, and required fields declared by the inner physical head. |
| Conditional Reads | When `output_domains` contains `node`, `data["batch"]` must be provided, with optional `batch_full` specifying output node ownership. Graph-level outputs read `batch` as declared by the inner head. When `wrap_property=True`, outer values are `{property_name: selected_tensor}`. Expert coefficient preparation for unmerged instances consumes `data["graph_partition"]`, `emb["batch"]`, and `emb["node_embedding"]`, and reads `data["pos"]` as a device/dtype anchor depending on the coefficient branch. Instances after `merge_dataset` still generate all dataset-named keys, filling unselected datasets with NaN. |
| Writes & Outputs | Writes `dataset_name + "_" + property_name` (e.g. `dataset1_energy`) per dataset and output property. The actual set of properties strictly equals the keys of `output_domains`. |
| Return & Side Effects | Returns a new dictionary containing only the listed outputs. |
| Field Naming | Dataset names select expert columns via `dataset_mapping`; outer output keys follow DatasetSharedHead rules. |

The inner head must return a flat property-to-tensor mapping whose actual property key set matches `output_domains`.

### DatasetSharedHead

| Item | Contract |
|---|---|
| Required Reads | `data["dataset"]`, `data["natoms"]`, and required fields declared by the inner physical head. |
| Conditional Reads | When `output_domains` contains `node`, `data["batch"]` must be provided, with optional `batch_full` specifying output node ownership. Graph-level outputs read `batch` as declared by the inner head. When `wrap_property=True`, outer values are `{property_name: selected_tensor}`. Instances after `merge_dataset` still generate all dataset-named keys, filling unselected datasets with NaN. |
| Writes & Outputs | Writes `dataset_name + "_" + property_name` (e.g. `dataset1_energy`) per dataset and output property. The actual set of properties strictly equals the keys of `output_domains`. |
| Return & Side Effects | Returns a new dictionary containing only the listed outputs. |
| Field Naming | Dataset labels and output properties use fixed names; output names are generated from `dataset_names`/`output_domains`. |

The inner head must return a flat property-to-tensor mapping whose actual property key set matches `output_domains`.

### _DatasetReadout

| Item | Contract |
|---|---|
| Required Reads | `data["dataset"]`, `data["natoms"]`, and required fields declared by the inner physical head. |
| Conditional Reads | When `output_domains` contains `node`, `data["batch"]` must be provided, with optional `batch_full` specifying output node ownership. Graph-level outputs read `batch` as declared by the inner head. When `wrap_property=True`, outer values are `{property_name: selected_tensor}`. Instances after `merge_dataset` still generate all dataset-named keys, filling unselected datasets with NaN. |
| Writes & Outputs | Writes `dataset_name + "_" + property_name` (e.g. `dataset1_energy`) per dataset and output property. The actual set of properties strictly equals the keys of `output_domains`. |
| Return & Side Effects | Returns a new dictionary containing only the listed outputs. |
| Field Naming | Dataset labels and output properties use fixed names; output names are generated from `dataset_names`/`output_domains`. |

The inner head must return a flat property-to-tensor mapping whose actual property key set matches `output_domains`.

## equitorch.nn.models.fairchem.dataset_model

### DatasetExpertModel

| Item | Contract |
|---|---|
| Required Reads | Union of backbone and dataset head inputs, including `pos`, `batch`, `natoms`, and `dataset`, with remaining fields read per backbone and regression configuration. |
| Conditional Reads | `otf_graph=False` also requires `edge_index`, `unit_shifts`, and `cell`; when True, consumes optional `cell` and `pbc`. When category encoding is enabled, fixed key `conditions` must exist containing prepared `charge` and `spin`, while physical `charge` and `spin` are still used for channel balancing. When dataset embedding is enabled, `dataset_embedding_route` must exist. Optional `batch_full` must be consistent with `batch`, and the working graph writes this key. The expert head also requires its own prepared partitions. |
| Writes & Outputs | Directly returns dataset-named outputs from the head, such as `dataset1_energy`, `dataset1_forces`, and `dataset1_stress`, with the actual set declared by `output_domains`. |
| Return & Side Effects | The physical helper creates a shallow copy for the working graph and ultimately returns a new dictionary of readout results. |
| Field Naming | Backbone mappings and fixed readout keys follow their respective contracts. |

## equitorch.nn.models.fairchem.escn_md

### eSCNMDBackbone

| Item | Contract |
|---|---|
| Required Reads | `pos`, `atomic_numbers`, `batch`, `natoms`, `charge`, and `spin`. |
| Conditional Reads | `otf_graph=False` also requires `edge_index`, `unit_shifts`, and `cell`; when True, consumes optional `cell` and `pbc`. When category encoding is enabled, fixed key `conditions` must exist containing prepared `charge` and `spin`, while physical `charge` and `spin` are still used for channel balancing. When dataset embedding is enabled, `dataset_embedding_route` must exist. The expert-routing branch on precomputed graphs also consumes fixed key `graph_partition`, while the on-the-fly graph branch prepares partitions internally. |
| Writes & Outputs | Fixed keys `node_embedding` and `batch`. |
| Return & Side Effects | Updates and returns the input dictionary in place. |
| Field Naming | Listed keys are the default concrete key names, resolved through this module's `key_mapping`. `conditions`, `dataset_embedding_route`, `graph_partition`, and written `node_embedding` and `batch` use fixed names. On-the-fly local geometry stays in the internal graph object. |

## equitorch.nn.models.fairchem.escn_moe

### eSCNMDMoeBackbone

| Item | Contract |
|---|---|
| Required Reads | `pos`, `atomic_numbers`, `batch`, `natoms`, `charge`, and `spin`. |
| Conditional Reads | `otf_graph=False` also requires `edge_index`, `unit_shifts`, and `cell`; when True, consumes optional `cell` and `pbc`. When category encoding is enabled, fixed key `conditions` must exist containing prepared `charge` and `spin`, while physical `charge` and `spin` are still used for channel balancing. When dataset embedding is enabled, `dataset_embedding_route` must exist. Expert routing reads `graph_partition` per branch; merged models also have `ExpertMergeGuard` read fields corresponding to frozen conditions. |
| Writes & Outputs | Fixed keys `node_embedding` and `batch`. |
| Return & Side Effects | Updates and returns the input dictionary in place. |
| Field Naming | Inherits the mapping and fixed-key rules of eSCNMDBackbone. |

## equitorch.nn.models.fairchem.expert_merge

### ExpertMergeGuard

| Item | Contract |
|---|---|
| Required Reads | `charge` and `spin`. Reads `conditions[name]`, `dataset`, `atomic_numbers`, and `batch` according to the frozen-condition configuration. |
| Writes & Outputs | Dictionary writes are ∅; returns None on check success. |
| Return & Side Effects | Performs only applicability domain validation for frozen routing. |
| Field Naming | Physical field names follow `backbone._keys` at construction time; `conditions` is a fixed outer key, and inner keys are determined by `category_names`. |

## equitorch.nn.models.fairchem.heads

### Linear_Energy_Head

| Item | Contract |
|---|---|
| Required Reads | `data["batch"]`, `data["natoms"]`, and `emb["node_embedding"]`. |
| Writes & Outputs | `energy`. |
| Return & Side Effects | Returns a new dictionary containing only the listed outputs. |
| Field Naming | Fixed key names. |

### Linear_Force_Head

| Item | Contract |
|---|---|
| Required Reads | `emb["node_embedding"]`. |
| Writes & Outputs | `forces`. |
| Return & Side Effects | Returns a new dictionary containing only the listed outputs. |
| Field Naming | Fixed key names. |

`data` is a unified head-interface parameter; this head's forward directly uses the embedding dictionary.

### MLP_EFS_Head

| Item | Contract |
|---|---|
| Required Reads | `data["batch"]`, `data["natoms"]`, and `emb["node_embedding"]`. |
| Conditional Reads | Gradient forces or Hessian read `data["pos"]`; gradient stress also reads `data["cell"]`. Hessian accepts only a single graph. |
| Writes & Outputs | Always outputs `energy` and `embeddings`; derivative configurations output `forces`, `stress`, and `hessian` per branch. When `prefix` is set, outer keys for energy/forces/stress/hessian are `prefix + "_" + name`, while `embeddings` keeps its fixed name. `embeddings` is a detached-gradient view of `node_embedding`. |
| Return & Side Effects | Returns a new dictionary containing only the listed outputs. |
| Field Naming | When `wrap_property=True`, each outer value is `{name: tensor}`, where inner `name` is the property name without `prefix`. When False, stores the tensor directly. |

## equitorch.nn.models.fairchem.model

### FairchemEnergyModel

| Item | Contract |
|---|---|
| Required Reads | Graph fields of the passed backbone, followed by its `node_embedding`, `batch`, and `natoms`. |
| Conditional Reads | `pos`, `atomic_numbers`, `batch`, `natoms`, `charge`, and `spin`. `otf_graph=False` also requires `edge_index`, `unit_shifts`, and `cell`; when True, consumes optional `cell` and `pbc`. When category encoding is enabled, fixed key `conditions` must exist containing prepared `charge` and `spin`, while physical `charge` and `spin` are still used for channel balancing. When dataset embedding is enabled, `dataset_embedding_route` must exist. |
| Writes & Outputs | `total_energy`, writes `forces` when `direct_forces=True`, and also returns graph and feature fields left by the backbone. |
| Return & Side Effects | Updates the dictionary returned by the backbone and returns it as the result. |
| Field Naming | Listed keys are the default concrete key names, resolved through this module's `key_mapping`. The underlying backbone's own mapping must be configured according to its contract. |

### FairchemGradientModel

| Item | Contract |
|---|---|
| Required Reads | Input fields of the passed backbone plus `pos`, `cell`, `batch`, and `natoms`. |
| Conditional Reads | `otf_graph=False` also requires `edge_index`, `unit_shifts`, and `cell`; when True, consumes optional `cell` and `pbc`. When category encoding is enabled, fixed key `conditions` must exist containing prepared `charge` and `spin`, while physical `charge` and `spin` are still used for channel balancing. When dataset embedding is enabled, `dataset_embedding_route` must exist. Optional `batch_full` must declare the same node domain as `batch`; the physical execution helper writes `batch_full` inside the working graph. |
| Writes & Outputs | `energy` returned by the head is transcribed to `total_energy`. Other declared properties write `embeddings`, `forces`, `stress`, and `hessian` as actually returned; the default EFS head always has `energy` and `embeddings`, and original input fields are also returned. |
| Return & Side Effects | Shallow-copies the input to build a working graph, then merges physical head outputs into another shallow copy of the input. |
| Field Naming | Listed keys are the default concrete key names, resolved through this module's `key_mapping`. The physical helper uses canonical `pos`, `cell`, `batch`, and `natoms`, which the wrapper prepares first. |

## equitorch.nn.models.fairchem.physical_model

### run_physical_model

| Item | Contract |
|---|---|
| Required Reads | Input fields of backbone and head; explicitly reads `batch`, derivative branches read `pos`, and stress derivatives read `cell`. |
| Conditional Reads | When `batch_full` already exists in the input, validates that its shape and values match `batch`. |
| Writes & Outputs | Writes `batch_full` into the working dictionary, enables gradients on `pos`/`cell` as needed, and finally returns declared head outputs such as `energy`, `forces`, `stress`, `hessian`, and `embeddings`. |
| Return & Side Effects | Creates a shallow copy of the input, then returns physical head results. |
| Field Naming | Fixed key names. |

## equitorch.nn.models.fairchem.stress_head

### MLP_Stress_Head

| Item | Contract |
|---|---|
| Required Reads | `data_dict["batch"]`, `data_dict["natoms"]`, and `emb["node_embedding"]`. |
| Writes & Outputs | `stress`. |
| Return & Side Effects | Returns a new dictionary containing only the listed outputs. |
| Field Naming | Fixed key names. |

## equitorch.nn.models.ggnn._base

### EdgeEnergyModel

| Item | Contract |
|---|---|
| Required Reads | `atom_types`, `edge_vec`, and `edge_index`. When forces or stress are requested, `batch`, `cell`, and `natoms` are also required. |
| Conditional Reads | In the energy-only branch, `batch` and `natoms` are consumed per AtomicReduce's single-graph/batched-graph rules. |
| Writes & Outputs | Returns `energy` and `atomic_energy`, and conditionally returns `forces` and `stress` per `regress_forces` and `regress_stress`. The internal energy pipeline writes `x`, `edge_length`, `edge_embedding`, `edge_attr`, `atomic_energy`, and `total_energy`. |
| Return & Side Effects | Returns a new physical output dictionary; internal `forward_energy` updates feature and energy fields in the passed dictionary, and enables gradients on `edge_vec` when derivatives are requested. |
| Field Naming | Fixed key names. |

## equitorch.nn.models.ggnn.atomic_reduce

### AtomicReduce

| Item | Contract |
|---|---|
| Required Reads | `x` and `atom_types`. |
| Conditional Reads | Aggregates per graph when `batch` is provided; uses the graph count from `natoms` when present, otherwise infers the number of graphs from a non-empty `batch`. Performs single-graph summation when `batch` is absent. |
| Writes & Outputs | `atomic_energy` and `total_energy`. |
| Return & Side Effects | Updates and returns the input dictionary in place. |
| Field Naming | Listed keys are the default concrete key names, resolved through this module's `key_mapping`. |

## equitorch.nn.models.ggnn.edge_embedding

### EdgeEmbedding

| Item | Contract |
|---|---|
| Required Reads | `edge_vec`. |
| Writes & Outputs | `edge_length`, `edge_embedding`, and `edge_attr`. |
| Return & Side Effects | Updates and returns the input dictionary in place. |
| Field Naming | Listed keys are the default concrete key names, resolved through this module's `key_mapping`. |

## equitorch.nn.models.ggnn.force_output

### ForceStressOutputFromEdge

| Item | Contract |
|---|---|
| Required Reads | `total_energy`, `edge_vec`, `edge_index`, `batch`, `cell`, and `natoms`. |
| Conditional Reads | `edge_vec` must be connected to autograd prior to energy forward. `per_graph` controls stress reduction, and `symmetrize` controls symmetrization. |
| Writes & Outputs | Dictionary writes are ∅; returns the `(forces, stress)` tensor tuple. |
| Return & Side Effects | Consumes the dictionary and returns a tensor tuple. |
| Field Naming | Fixed key names. |

## equitorch.nn.models.ggnn.interaction_blocks

### InteractionBlock

| Item | Contract |
|---|---|
| Required Reads | `x`, `edge_index`, `edge_embedding`, and `edge_attr`. |
| Conditional Reads | Reads the optional fixed key `lmp_data` and passes it to the convolution. |
| Writes & Outputs | `x`. |
| Return & Side Effects | Updates and returns the input dictionary in place. |
| Field Naming | Listed keys are the default concrete key names, resolved through this module's `key_mapping`. |

## equitorch.nn.models.ggnn.model

### EquFlash

| Item | Contract |
|---|---|
| Required Reads | `atom_types`, `edge_vec`, and `edge_index`. When forces or stress are requested, `batch`, `cell`, and `natoms` are also required. |
| Conditional Reads | In the energy-only branch, `batch` and `natoms` are consumed per AtomicReduce's single-graph/batched-graph rules. |
| Writes & Outputs | Returns `energy` and `atomic_energy`, and conditionally returns `forces` and `stress` per `regress_forces` and `regress_stress`. The internal energy pipeline writes `x`, `edge_length`, `edge_embedding`, `edge_attr`, `atomic_energy`, and `total_energy`. |
| Return & Side Effects | Returns a new physical output dictionary; internal `forward_energy` updates feature and energy fields in the passed dictionary, and enables gradients on `edge_vec` when derivatives are requested. |
| Field Naming | Fixed key names. |

Required keys in the construction config dictionary are `type_map`, `cutoff_function`, `radial_basis`, `act_scalar`, and `act_gate`. Other consumed config keys are `act_radial`, `channel`, `contraction_channels`, `conv_denominator`, `conv_kwargs`, `convolution_channels`, `cutoff`, `feed_forward`, `irreps_manual`, `is_parity`, `lmax`, `normalize_sph`, `num_convolution_layer`, `regress_forces`, `regress_stress`, `scale`, `self_connection`, `shift`, `symmetric_contraction`, `train_denominator`, `use_bias_in_linear`, and `weight_nn_hidden_neurons`, with default behavior following `.get()` defaults in the source code. Nested convolution and feedforward kwargs are passed to the corresponding submodule constructors.

## equitorch.nn.models.ggnn.model_v2

### EquFlashV2

| Item | Contract |
|---|---|
| Required Reads | `atom_types`, `edge_vec`, and `edge_index`. When forces or stress are requested, `batch`, `cell`, and `natoms` are also required. |
| Conditional Reads | In the energy-only branch, `batch` and `natoms` are consumed per AtomicReduce's single-graph/batched-graph rules. |
| Writes & Outputs | Returns `energy` and `atomic_energy`, and conditionally returns `forces` and `stress` per `regress_forces` and `regress_stress`. The internal energy pipeline writes `x`, `edge_length`, `edge_embedding`, `edge_attr`, `atomic_energy`, and `total_energy`. |
| Return & Side Effects | Returns a new physical output dictionary; internal `forward_energy` updates feature and energy fields in the passed dictionary, and enables gradients on `edge_vec` when derivatives are requested. |
| Field Naming | Fixed key names. |

Required keys in the construction config dictionary are `type_map`, `cutoff_function`, and `radial_basis`. Other consumed config keys are `channel`, `conv_kwargs`, `cutoff`, `feedforward_kwargs`, `feedforward_type`, `interaction_kwargs`, `interaction_type`, `irreps_manual`, `is_parity`, `lmax`, `normalize_sph`, `num_convolution_layer`, `regress_forces`, `regress_stress`, `scale`, and `shift`, with default behavior following `.get()` defaults in the source code. Nested convolution and feedforward kwargs are passed to the corresponding submodule constructors.

## equitorch.nn.models.ggnn.node_embedding

### OneHotNodeEmbedding

| Item | Contract |
|---|---|
| Required Reads | `atom_types`. |
| Writes & Outputs | `x`. |
| Return & Side Effects | Updates and returns the input dictionary in place. |
| Field Naming | Listed keys are the default concrete key names, resolved through this module's `key_mapping`. |

## equitorch.nn.models.ggnn.v2

### FeedForwardBlockV2

| Item | Contract |
|---|---|
| Required Reads | `x`. |
| Writes & Outputs | `x`. |
| Return & Side Effects | Updates and returns the input dictionary in place. |
| Field Naming | Fixed key names. |

### InteractionBlockV2

| Item | Contract |
|---|---|
| Required Reads | `x`, `edge_index`, `edge_embedding`, and `edge_attr`. |
| Writes & Outputs | `x`. |
| Return & Side Effects | Updates and returns the input dictionary in place. |
| Field Naming | Fixed key names. |

## equitorch.nn.readouts.gradient

### ForceStressOutput

| Item | Contract |
|---|---|
| Required Reads | All inputs consumed by the energy submodule. The position branch reads `pos`, and the edge branch reads `edge_vectors`. The submodule result must contain `total_energy`. |
| Conditional Reads | When actually entering the position-and-strain branch, consumes optional `cell`, and `ptr` must be provided if `batch` exists in this branch. Without a unit cell, `stress` is a declared empty tensor. Position-force-only and precomputed-edge-gradient branches execute along their respective input domains. |
| Writes & Outputs | The position branch writes `forces`. The stress branch also writes `virial` and `stress`, temporarily writes `_displacement` and removes it before returning, and restores the original `pos` and `cell` in the returned dictionary. The edge branch writes `edge_forces`. |
| Return & Side Effects | The derivative path invokes the submodule on a shallow copy of the input and returns its result dictionary. `do_derivatives=False` directly returns the submodule output. |
| Field Naming | Listed keys are the default concrete key names, resolved through this module's `key_mapping`. `_displacement` is a fixed internal key. |

### GradientOutput

| Item | Contract |
|---|---|
| Required Reads | The scalar field specified by `scalar_key` (default `total_energy`), and fields in `keys` that actually exist for differentiation. |
| Conditional Reads | Missing inputs in `keys` are skipped. If no fields exist for differentiation, `scalar_key` is not read. `keys` defaults to an empty list. |
| Writes & Outputs | `prefix + k + suffix`, written only for existing inputs `k` whose gradients are non-None, defaulting to forms like `grad_pos`. |
| Return & Side Effects | Returns a shallow copy of the input with gradients enabled on the specified fields. |
| Field Naming | Fields are declared directly by `scalar_key`, `keys`, `prefix`, and `suffix`. |

## equitorch.nn.readouts.operator_readout

### OperatorBlockReadout

| Item | Contract |
|---|---|
| Required Reads | `data["pair_index"]`; `data["atomic_numbers"]` for element-mapping `orbitals`; `data["pair_reverse"]` when `symmetrize != None`; optional `data["pair_shifts"]` passed through if present; node and pair features are passed separately as tensor arguments. |
| Writes & Outputs | `onsite_key` (default `onsite_blocks`), `offsite_key` (default `offsite_blocks`), `pair_index`, plus `mask_key` (default `orbital_mask`, element-mapping mode) and optional `pair_shifts`. |
| Return & Side Effects | Returns a new dictionary containing only the listed outputs, sharing pair metadata tensors with the input. |
| Field Naming | Output block and mask keys are declared by `onsite_key`, `offsite_key`, and `mask_key`; metadata keys are fixed. |

## equitorch.nn.initial_embedding

### ChargeSpinCondition

| Item | Contract |
|---|---|
| Required Reads | `conditions["charge"]` and `conditions["spin"]`. |
| Writes & Outputs | Returns `(B,C)` condition tensor. |
| Return & Side Effects | Consumes the condition dictionary and outputs a tensor. |
| Field Naming | Fixed key names. |

## equitorch.nn.models.mace.interaction

### RealAgnosticResidualInteractionBlock

| Item | Contract |
|---|---|
| Required Reads | `node_attrs`, `node_features`, `edge_attrs`, `edge_embedding`, and `edge_index`. |
| Conditional Reads | Optionally reads `edge_cutoff`. |
| Writes & Outputs | `node_features` and fixed key `node_features_sc`. |
| Return & Side Effects | Updates and returns the input dictionary in place. |
| Field Naming | Listed keys are the default concrete key names, resolved through this module's `key_mapping`. `node_features_sc` is consumed by the outer product block. |

## equitorch.nn.models.mace.model

### MACE

| Item | Contract |
|---|---|
| Required Reads | `pos`, `node_attrs`, `edge_index`, `batch`, `ptr`, `cell`, and `unit_shifts`. |
| Conditional Reads | Optional fixed key `head` specifies the per-graph output head. When `joint_embedding` is configured, fixed key `conditions` is required with inner keys `condition_specs[*].name`. Existing cached `edge_vectors` are removed at entry and rebuilt internally from current positions. |
| Writes & Outputs | `node_features`, `edge_vectors`, `edge_lengths`, `edge_attrs`, `edge_embedding`, `total_energy`, plus fixed keys `atomic_energy`, `contributions`, and `node_feats`. The independent cutoff branch writes `edge_cutoff`. `node_features_sc` produced by interaction is consumed and removed inside the energy pipeline. The outer wrapper writes `forces`, `virial`, and `stress`, and `_displacement` for stress computation is removed before returning. |
| Return & Side Effects | Creates a shallow copy at entry and returns results containing intermediate graph fields and physical outputs. |
| Field Naming | Listed keys are the default concrete key names, resolved through this module's `key_mapping`. Fixed keys in the energy pipeline follow the convention of `_EnergyModel`. |

### ScaleShiftMACE

| Item | Contract |
|---|---|
| Required Reads | `pos`, `node_attrs`, `edge_index`, `batch`, `ptr`, `cell`, and `unit_shifts`. |
| Conditional Reads | Optional fixed key `head` specifies the per-graph output head. When `joint_embedding` is configured, fixed key `conditions` is required with inner keys `condition_specs[*].name`. |
| Writes & Outputs | `node_features`, `edge_vectors`, `edge_lengths`, `edge_attrs`, `edge_embedding`, `total_energy`, plus fixed keys `atomic_energy`, `contributions`, and `node_feats`. The independent cutoff branch writes `edge_cutoff`. `node_features_sc` produced by interaction is consumed and removed inside the energy pipeline. Also writes fixed key `interaction_energy`, and the outer wrapper writes `forces`, `virial`, and `stress`. |
| Return & Side Effects | Entry and derivative wrappers use shallow copies and return full intermediate fields and physical outputs. |
| Field Naming | Listed keys are the default concrete key names, resolved through this module's `key_mapping`. Scaled energy breakdowns such as `interaction_energy` are fixed keys. |

### _EnergyModel

| Item | Contract |
|---|---|
| Required Reads | `pos`, `node_attrs`, `edge_index`, `batch`, `ptr`, `cell`, and `unit_shifts`. |
| Conditional Reads | Optional fixed key `head` specifies the per-graph output head. When `joint_embedding` is configured, fixed key `conditions` is required with inner keys `condition_specs[*].name`. |
| Writes & Outputs | `node_features`, `edge_vectors`, `edge_lengths`, `edge_attrs`, `edge_embedding`, `total_energy`, plus fixed keys `atomic_energy`, `contributions`, and `node_feats`. The independent cutoff branch writes `edge_cutoff`. `node_features_sc` produced by interaction is consumed and removed inside the energy pipeline. Also writes fixed key `interaction_energy` when `scale_shift` is configured. |
| Return & Side Effects | Updates and returns the input dictionary in place. |
| Field Naming | Listed keys are the default concrete key names, resolved through this module's `key_mapping`. `atomic_energy`, `contributions`, `node_feats`, `head`, `conditions`, and `node_features_sc` are fixed keys. |


## equitorch.nn.models.nequip.atomwise

### AtomwiseReduce

| Item | Contract |
|---|---|
| Required Reads | Node field specified by `field`. |
| Conditional Reads | When batched, reads both `batch` and `ptr`; when `batch` is absent, reduces the input as a single graph. |
| Writes & Outputs | `out_field`, defaulting to `f"{reduce}_{field}"`. `normalized_sum` is converted to `sum` at construction, so its default output name is `f"sum_{field}"`. |
| Return & Side Effects | Updates and returns the input dictionary in place. |
| Field Naming | Constructs field names first, then resolves them via `key_mapping`. |

### ScalarMLP

| Item | Contract |
|---|---|
| Required Reads | Field specified by `field`, default `node_features`. |
| Writes & Outputs | `out_field`, overwriting input `field` when omitted. |
| Return & Side Effects | Updates and returns the input dictionary in place. |
| Field Naming | Constructs field names first, then resolves them via `key_mapping`. |

## equitorch.nn.models.nequip.convnetlayer

### ConvNetLayer

| Item | Contract |
|---|---|
| Required Reads | `node_features` and fields consumed by the passed convolution submodule. |
| Conditional Reads | Standard InteractionBlock consumes `edge_index`, `edge_attrs`, and `edge_embedding`, and consumes `node_attrs`, `atom_types`, and `feature_norm_factor` per switches. |
| Writes & Outputs | `node_features` and caches written by the convolution submodule. |
| Return & Side Effects | Updates and returns the input dictionary in place. |
| Field Naming | Listed keys are the default concrete key names, resolved through this module's `key_mapping`. |

## equitorch.nn.models.nequip.embedding

### ApplyFactor

| Item | Contract |
|---|---|
| Required Reads | Field specified by `in_field`. |
| Writes & Outputs | Field specified by `out_field`, overwriting `in_field` when omitted. |
| Return & Side Effects | Updates and returns the input dictionary in place. |
| Field Naming | Uses `in_field` and `out_field` settings first, then resolves concrete key names via `key_mapping`. |

### BesselEdgeLengthEncoding

| Item | Contract |
|---|---|
| Required Reads | `norm_length`. |
| Writes & Outputs | `edge_embedding` and `edge_cutoff`. |
| Return & Side Effects | Updates and returns the input dictionary in place. |
| Field Naming | Listed keys are the default concrete key names, resolved through this module's `key_mapping`. |

### EdgeLengthNormalizer

| Item | Contract |
|---|---|
| Required Reads | `edge_lengths`, which may be prepared by the geometry helper. |
| Conditional Reads | Consumes cached `edge_vectors` first. When vectors are missing, reads `pos` and `edge_index`, and also reads `unit_shifts` and optional `batch` when `cell` is provided. The length branch consumes or computes `edge_lengths`. The per-edge-type branch uses existing `edge_type`, or gathers endpoint types from `atom_types` and `edge_index`. |
| Writes & Outputs | `norm_length`. Writes `edge_vectors` and `edge_lengths` when geometry preparation is needed. The per-edge-type branch writes `edge_type` via setdefault. |
| Return & Side Effects | Updates and returns the input dictionary in place. |
| Field Naming | Listed keys are the default concrete key names, resolved through this module's `key_mapping`. |

### NodeTypeEmbed

| Item | Contract |
|---|---|
| Required Reads | `atom_types`. |
| Conditional Reads | When categorical graph conditioning is enabled, reads fixed outer key `conditions` with inner keys given by `name` in `condition_specs`, typically from `categorical_graph_field_embed[*]["field"]`. Broadcasts graph conditions using `batch` when provided. |
| Writes & Outputs | `node_attrs`. Also writes `node_features` when `set_features=True`. |
| Return & Side Effects | Updates and returns the input dictionary in place. |
| Field Naming | Listed keys are the default concrete key names, resolved through this module's `key_mapping`. Outer `conditions` and its inner condition names are read directly by their prepared names. |

### SphericalHarmonicEdgeAttrs

| Item | Contract |
|---|---|
| Required Reads | `edge_vectors`, which may be prepared by the geometry helper. |
| Conditional Reads | Consumes cached `edge_vectors` first. When vectors are missing, reads `pos` and `edge_index`, and also reads `unit_shifts` and optional `batch` when `cell` is provided. Length evaluation is disabled in this module's helper call. |
| Writes & Outputs | `edge_attrs`. Backfills `edge_vectors` when geometric cache is missing. |
| Return & Side Effects | Updates and returns the input dictionary in place. |
| Field Naming | Listed keys are the default concrete key names, resolved through this module's `key_mapping`. |

### with_edge_vectors_

| Item | Contract |
|---|---|
| Required Reads | Reads the field specified by `keys["edge_vectors"]` first. When missing, reads `keys["pos"]` and `keys["edge_index"]`, plus `keys["cell"]`, `keys["unit_shifts"]`, and optional `keys["batch"]` when a unit cell is present. |
| Conditional Reads | Default keys correspond to `edge_vectors`, `pos`, `edge_index`, `cell`, `unit_shifts`, `batch`, and `edge_lengths`. |
| Writes & Outputs | Writes `keys["edge_vectors"]` when vectors are missing. When `with_lengths=True`, writes `keys["edge_length"]` if vectors are recomputed or lengths are missing. |
| Return & Side Effects | Updates and returns the input dictionary in place. |
| Field Naming | `keys` is a pre-resolved mapping from logical names to concrete field names; this helper uses its values directly. |

## equitorch.nn.graph_model

NequIP and Allegro use these two shared graph containers.

### GraphModel

| Item | Contract |
|---|---|
| Required Reads | Keys specified by `model_input_fields` that exist in the input. |
| Conditional Reads | When the field list is omitted, uses the keys of `model.irreps_in`; if empty, uses the default input set `conditions`, `pos`, `atom_types`, `edge_index`, `cell`, `pbc`, `batch`, `ptr`, `edge_vectors`, `unit_shifts`, `edge_lengths`, `edge_attrs`, `edge_embedding`, `node_attrs`, `node_features`, and `norm_length`. |
| Writes & Outputs | Outputs adopt `model`'s result fields entirely; the default energy/derivative pipeline outputs `total_energy`, `forces`, `stress`, `virial`, etc. |
| Return & Side Effects | Creates a new filtered input dictionary first, then returns the inner model result. |
| Field Naming | Field filtering uses concrete string names; submodule mappings are configured separately. |

### SequentialGraphNetwork

| Item | Contract |
|---|---|
| Required Reads | Consumes input fields declared by each submodule in the order of `modules`, with the previous layer's output serving as the next layer's input. |
| Conditional Reads | Keys of the construction dictionary `modules` are module registration names; the default NequIP pipeline sequentially writes `node_attrs`, `node_features`, `norm_length`, `edge_embedding`, `edge_attrs`, `atomic_energy`, `total_energy`, etc. |
| Writes & Outputs | Execution produces fields declared by each submodule; final output keys use the dictionary actually returned by the last submodule. |
| Return & Side Effects | Returns the result dictionary of the last submodule. Whether the concrete object is returned in place is determined by the submodule. |
| Field Naming | Mappings are declared separately by each submodule. |

## equitorch.nn.models.nequip.interaction_block

### InteractionBlock

| Item | Contract |
|---|---|
| Required Reads | `node_features`, `edge_attrs`, `edge_embedding`, and `edge_index`. |
| Conditional Reads | Reads `node_attrs` when `use_sc=True`. The per-type normalization branch reads `atom_types`, and an existing `feature_norm_factor` cache is handled per the inner contract. |
| Writes & Outputs | `node_features`; inner neighbor normalization may write `feature_norm_factor`. |
| Return & Side Effects | Updates and returns the input dictionary in place. |
| Field Naming | Listed keys are the default concrete key names, resolved through this module's `key_mapping`. At construction, the `irreps_in` dictionary declares corresponding irreps for `node_features`, `node_attrs`, `edge_attrs`, `edge_embedding`, etc. |

## equitorch.nn.models.nequip.norm

### AvgNumNeighborsNorm

| Item | Contract |
|---|---|
| Required Reads | `node_features`. |
| Conditional Reads | If `feature_norm_factor` has an applicable number of node rows, consumes the cache directly. When looking up per type without an applicable cache, also reads `atom_types`. |
| Writes & Outputs | `node_features`, and also writes `feature_norm_factor` when the normalization factor needs to be rebuilt. |
| Return & Side Effects | Updates and returns the input dictionary in place. |
| Field Naming | Listed keys are the default concrete key names, resolved through this module's `key_mapping`. |

## equitorch.nn.models.nequip.pair_potential

### AddRadialCutoffToData

| Item | Contract |
|---|---|
| Required Reads | Reads `norm_length` when `edge_cutoff` is missing. |
| Conditional Reads | Returns directly when `edge_cutoff` already exists. |
| Writes & Outputs | Writes `edge_cutoff` when missing. |
| Return & Side Effects | Updates and returns the input dictionary in place. |
| Field Naming | Fixed key names. |

### ZBL

| Item | Contract |
|---|---|
| Required Reads | `atom_types`, `edge_index`, `norm_length`, and `edge_lengths`. |
| Conditional Reads | Consumes cached `edge_vectors` first. When vectors are missing, reads `pos` and `edge_index`, and also reads `unit_shifts` and optional `batch` when `cell` is provided. The length branch consumes or computes `edge_lengths`. Optionally consumes prior `atomic_energy`. |
| Writes & Outputs | `per_atom_energy_field` (default `atomic_energy`), accumulating onto existing atomic energy if present. Geometry preparation may write `edge_vectors` and `edge_lengths`. |
| Return & Side Effects | Updates and returns the input dictionary in place. |
| Field Naming | Listed keys are the default concrete key names, resolved through this module's `key_mapping`. `per_atom_energy_field` is used verbatim as explicitly parameterized. |

## equitorch.nn.normalization

### IrrepsScaleShift

| Item | Contract |
|---|---|
| Required Reads | Input fields corresponding to the union of keys in `shift_irreps` and `scale_irreps`. |
| Conditional Reads | When `per_type=True`, must also read `type_key` (default `atom_types`). |
| Writes & Outputs | Scaled fields write `scale_prefix + key + scale_suffix`. Shift-only fields write `shift_prefix + key + shift_suffix`. Fields that are both shifted and scaled use the scale output name. |
| Return & Side Effects | Updates and returns the input dictionary in place. |
| Field Naming | Uses the field names from the irreps dictionaries and `type_key` directly; output names are constructed from prefixes and suffixes. |

Construction dictionaries `shift_irreps`, `scale_irreps`, `shifts`, and `scales` are all indexed by the corresponding input field names.

## equitorch.nn.readouts.physical_readout

### DenoisingReadout

| Item | Contract |
|---|---|
| Required Reads | Inputs are explicit tensor arguments such as energy, clean forces, denoising forces, types, graph indices, and masks. |
| Writes & Outputs | `atomic_energy`, `total_energy`, `forces`, `normalized_atomic_energy`, `normalized_total_energy`, `normalized_forces`, `normalized_clean_forces`, `normalized_denoising_forces`, and `atom_mask`. |
| Return & Side Effects | Returns a new dictionary containing only the listed outputs. |
| Field Naming | Fixed key names. |

## equitorch.nn.models.qhnet.model

### QHNet

| Item | Contract |
|---|---|
| Required Reads | Prepared inputs consume `pos`, `atomic_numbers`, `edge_index`, `pair_index`, and `pair_reverse`. |
| Conditional Reads | Calls `prepare_edge_domain` when the graph domain is missing; raw inputs must have `pos` and `atomic_numbers` or `atoms`, with optional `batch` and `ptr`. Full-matrix mode reads `matrix_index` and `matrix_shape`, generating them via `pair_matrix_indices` when missing. |
| Writes & Outputs | Returns `hamiltonian_diagonal_blocks` and `hamiltonian_non_diagonal_blocks` when `keep_blocks=True`; otherwise returns `hamiltonian`. |
| Return & Side Effects | Returns a new dictionary containing only the listed outputs. |
| Field Naming | Fixed key names. |

## equitorch.nn.models.qhnet_v2.model

### QHNetV2

| Item | Contract |
|---|---|
| Required Reads | Prepared inputs consume `pos`, `atomic_numbers`, `edge_index`, `pair_index`, `pair_reverse`, and `pair_shifts`. When `cell` is provided, also reads `unit_shifts` and `batch`. |
| Conditional Reads | Calls prepare when `pair_reverse` is missing; raw inputs require `pos` and `atomic_numbers`, with optional `batch`, `cell`, `pbc`, message/pair indices, and lattice shifts, preparing the complete molecular pair domain. |
| Writes & Outputs | `onsite_blocks`, `offsite_blocks`, `orbital_mask`, `pair_index`, and `pair_shifts`. |
| Return & Side Effects | Returns a new dictionary containing only the listed outputs. |
| Field Naming | Fixed key names. |

## equitorch.processing.graph

### radius_graph

| Item | Contract |
|---|---|
| Required Reads | Geometry and graph ownership passed via tensor/scalar arguments `pos`, `batch`, `num_graphs`, and `cutoff`. |
| Conditional Reads | Optional `cell` and `pbc` control periodic search. |
| Writes & Outputs | `edge_index`, `unit_shifts`, `nedges`, `cell`, and `pbc`. |
| Return & Side Effects | Returns a new dictionary containing only the listed outputs. |
| Field Naming | Fixed key names. |

### prepare_edge_domain

| Item | Contract |
|---|---|
| Required Reads | `pos` and `atomic_numbers` (optionally compatible with `atoms`). |
| Conditional Reads | May consume `batch`, `ptr`, `cell`, `pbc`, as well as existing edge fields specified by `edge_index_key` and `shifts_key`. |
| Writes & Outputs | Standardizes `atomic_numbers`, `batch` (including `ptr` when `contiguous=True`), `edge_index_key`, and optional `shifts_key`, `reverse_key`, and `nedges_key`. |
| Return & Side Effects | Returns a shallow copy of the input, uniformly completing periodic/non-periodic edge-domain preparation and validation. |
| Field Naming | `edge_index_key`, `shifts_key`, `reverse_key`, and `nedges_key` are explicitly specified by the caller. |

## equitorch.nn.models.qhflow2.model

### QHFlowBackbone

| Item | Contract |
|---|---|
| Required Reads | `pos`, `atomic_numbers`, `t`, `edge_index`, `pair_index`, `pair_reverse`, `pair_message_index`, plus the separate argument `conditions`. |
| Conditional Reads | Optional graph-domain fields such as `batch` and `ptr`; geometry and time inputs are prepared uniformly by `QHFlow2` in the full network. |
| Writes & Outputs | Returns the node- and edge-feature 2-tuple `(node_features, edge_features)`. |
| Return & Side Effects | Reads the input dictionary only; does not modify the original dictionary. |
| Field Naming | Fixed key names; see [QHFlow2 Network Page](../networks/qhflow2.md#inputs) for the complete graph-domain contract. |

### QHFlow2

| Item | Contract |
|---|---|
| Required Reads | Prepared inputs consume `pos`, `atomic_numbers`, `t`, `edge_index`, `pair_index`, `pair_reverse`, and `pair_message_index`, plus the tensor argument `H` (`(N,14,14)`). |
| Conditional Reads | Calls `prepare` when `pair_message_index` is missing (returns a shallow copy based on `prepare_edge_domain` and preserves continuous input gradients); reads `diagonal_init_ham` and `diagonal_overlap` when initial/overlap matrix conditioning is enabled. |
| Writes & Outputs | `hamiltonian_diagonal_blocks`, `hamiltonian_non_diagonal_blocks`, `pair_index`, and `pair_vectors`; when `o3=False` (SO(3) configuration), also returns `node_attr`, `node_attr_init`, `fii`, and `fij`. |
| Return & Side Effects | `forward` returns a new dictionary containing only the listed outputs; `prepare` and `convert_atomic_data` return shallow copies. |
| Field Naming | Fixed key names. |
