# Equitorch Equivariant Neural Network Library

![equitorch](assets/logo-banner.svg)

`equitorch` connects atomic graphs, equivariant operations, network composition, and physical readouts through explicit representations and data contracts. When constructing a computation graph, the transformation laws of inputs and outputs determine allowed couplings, irreps and channel declarations determine tensor layouts, graph and condition plans determine data row domains, and parameterization determines the learnable mappings.

$$
f_\theta(\rho_{\mathrm{in}}(g)x)=\rho_{\mathrm{out}}(g)f_\theta(x).
$$

Here $g$ is an element of the declared symmetry group, and $\rho$ specifies the input and output representations.

## Entering by Task {#task-entry}

If you are systematically learning the principles of equivariant neural networks and the `equitorch` operator ecosystem for the first time, we recommend starting with the [Tutorial Series](tutorials/index.md), following the progressive path: "Symmetry Foundations $\to$ Non-periodic Graphs and Radial Bases $\to$ $SO(3)/O(3)$ Single-Input Operators $\to$ Tensor Products and Second-Order / Spin Readouts $\to$ $O(2)/SO(2)$ Edge Alignment and `mmax` Truncation $\to$ Periodic Systems and Stress Autodiff", to master all core mechanisms and hands-on code.

The [Development and Reuse Guide](guide.md) starts from the transformation laws of predicted quantities and explains the dependencies among representations, data, local interactions, conditioning, and task readouts. It also links the selection criteria and APIs for each operation, making it suitable for building custom networks or downstream tasks.

Existing input structures first enter [Graph Data, Species, and Conditions](data/index.md), and then generate discrete interaction domains and differentiable geometry via [Graph Processing](data/processing.md). See [Mathematical Definitions Overview](math/index.md) for criteria on choosing tensor operations, and [Dictionary Contracts](data/dictionary_contracts.md) for field consumption and return policies in dictionary-based compositions.

## Locating by Software Layer {#layers}

| Software Layer | Responsibility | Documentation Entry |
|---|---|---|
| `equitorch.irreps` | Group representations, multiplicity, channels, storage, and coupling plans | [SO(3)/O(3)](irreps/o3.md), [O(2) / SO(2)](irreps/o2.md), [Channels](irreps/channeled.md), [Layout](irreps/layout.md) |
| `equitorch.data` | Fields, species, conditions, and discrete row domains | [Data Preparation](data/index.md) |
| `equitorch.processing` | Neighbor graphs, periodic shifts, and matrix pair domains | [Graph Processing](data/processing.md) |
| `equitorch.core` | Equivariant primitives acting directly on tensors | [Primitive Math Definitions](math/core.md) |
| `equitorch.nn` | Message, attention, feedforward, conditioning, and readout compositions | [Network Compositions](math/shared.md) |
| `equitorch.convert` | Source architecture verification, weight and fixed-state migration, equivalence checks | [Conversion and Verification](conversion/index.md) |

Primitive, network composition, and model pages each declare input/output shapes, irreps, matching rules for multiple inputs, and mathematical definitions. Reference network pages provide sources and corresponding architectures; when building similar tasks using shared modules, you can navigate to the corresponding operations from the task index.

```python
from equitorch.irreps import ChanneledIrreps, Irreps
from equitorch.core import TensorProduct

features = ChanneledIrreps(Irreps("1x0+1x1+1x2"), 16)
product = TensorProduct(features, features, features, mode="uuu")
```

In this example, the base dimension is D=1+3+5=9, and independent channels C=16. After declaring one-to-one channel matching across all three endpoints, both inputs and the output use `(N,9,16)`. For more general copy connections, external weights, and batching rules, see [Tensor Products](primitives/tensor_product.md).

## Overall Documentation Structure {#doc-structure}

This documentation is organized along "Task Entry → Representations and Data → Core Primitives → Shared Network Modules → Reference Networks → Conversion and Verification → Mathematical Reference":

| Section | Coverage | Primary Entries |
|---|---|---|
| **Tutorial Series** | Progressive theory + `equitorch` hands-on and visualization tutorials covering symmetry foundations, molecular graphs and radial bases, $SO(3)/O(3)$ primitives, tensor products and spin/second-order readouts, $O(2)/SO(2)$ edge alignment and truncation, and periodic system stress autodiff | [Tutorials Overview](tutorials/index.md), [Chapter 1](tutorials/01_symmetry_and_equivariance.md), [Chapter 4](tutorials/04_tensor_product_and_readouts.md), [Chapter 5](tutorials/05_o2_alignment_and_mmax.md), [Chapter 6](tutorials/06_periodic_systems.md) |
| **Development and Reuse Guide** | Locate modules and APIs by predicted target transformation laws, data domains, couplings, and readout requirements | [Development and Reuse Guide](guide.md) |
| **Data and Graph Domains** | Atomic graph dictionary structures, species and global condition encodings, physical constants, differentiable graph construction and periodic shifts, field read/write contracts, and test dataset loading | [Graph Data, Species, and Conditions](data/index.md), [Graph Processing and Differentiable Geometry](data/processing.md), [Dictionary Consumption and Writing](data/dictionary_contracts.md), [Test Data and Fixtures](data/testing.md) |
| **Irreducible Representations** | $O(3)/SO(3)$ and $O(2)/SO(2)$ real irreducible representations, independent channel wrapper `ChanneledIrreps`, memory layouts, and tensor product coupling plans | [SO(3)/O(3)](irreps/o3.md), [O(2) / SO(2)](irreps/o2.md), [Independent Channel Representations](irreps/channeled.md), [Storage Layouts](irreps/layout.md), [Couplings and Execution Plans](irreps/coupling.md) |
| **Core Primitives** | Organized into the following operator categories:<br>1. **$O(3)/SO(3)$ Operations**: spherical harmonics, tensor products, linear maps, Wigner-$D$ rotations, activation gating, normalization, and direct-product decomposition;<br>2. **$O(2)/SO(2)$ Operations and Alignment**: $O(2)$ linear/tensor product/gating, $O(3)\leftrightarrow O(2)$ alignment, and aligned spherical harmonic convolution;<br>3. **General and Group-Agnostic Primitives**: radial bases and cutoffs, grouped aggregation, spherical grids, and representation splitting | [Spherical Harmonics](primitives/spherical_harmonics.md), [Tensor Products](primitives/tensor_product.md), [O(2) Linear, Tensor Product, and Gating](primitives/o2_ops.md), [O(2) Group Actions and O(3)↔O(2) Alignment](primitives/o2_alignment.md), [Radial Bases and Cutoffs](primitives/radials.md) |
| **Shared Network Modules** | Reusable high-level components for graphs and message passing, including local messages and geometry, edge attention, extended linear/gating/normalization/grid networks, scalar conditioning, physical and tensor readouts, low-rank/expert parameterization, and execution control | [Messages and Local Compositions](nn/interactions.md), [Edge Attention and Multi-Head Aggregation](nn/attention.md), [Physical Readouts](nn/physical_readout.md), [Tensor Readouts](nn/tensor_readout.md), [Gradient Outputs](nn/gradient_output.md) |
| **Reference Networks** | Architectural documentation for equivariant backbones and full networks, covering potentials and graph networks (NequIP, Allegro, MACE, GGNN), spherical Transformers and $SO(2)$ models (EquiformerV2/V3, eSEN, eSCN, UMA, DPA-4), and quantum Hamiltonian models (QHNet, QHNetV2, QHFlow2, DeepH-2, DeePTB-E3) | [NequIP](networks/nequip.md), [MACE](networks/mace.md), [EquiformerV2](networks/equiformer_v2.md), [Fairchem UMA](networks/fairchem.md), [QHFlow2](networks/qhflow2.md), [DeePTB-E3](networks/deeptb_e3.md) |
| **Conversion and Verification** | Migration tools from external frameworks to `equitorch`, input field and basic operator mappings, full-network conversion entry points, parameter snapshots, and forward/backward/higher-order derivative equivalence verification | [Overview and State Submission](conversion/index.md), [Input Graphs and Source Fields](conversion/input_fields.md), [Parameterization and Snapshots](conversion/parameter_state.md), [Numerical and Higher-Order Verification](conversion/verification.md) |
| **Mathematical Reference** | Unified group-theoretic notation conventions and complete mathematical formula references for primitives, shared network modules, reference networks, representation/graph data, and conversion verification | [Overview and Notation](math/index.md), [Core Primitives](math/core.md), [Shared Network Modules](math/shared.md), [Networks and Submodules](math/networks.md), [Representations and Graph Data](math/representations.md), [Conversion and Verification](math/conversion.md) |
