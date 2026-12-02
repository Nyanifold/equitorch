# Equitorch LLM Guide (v0.2.0)

> Authoritative quick reference, core conventions, online documentation map, and live docstring inspection commands for LLMs and coding agents using `equitorch` (`0.2.0`).
>
> - **Chinese version**: [`llms.zh.md`](https://raw.githubusercontent.com/Nyanifold/equitorch/main/llms.zh.md)
> - **GitHub repository**: `https://github.com/Nyanifold/equitorch`
> - **Online Markdown fetch convention**: All documentation links below point to `https://raw.githubusercontent.com/Nyanifold/equitorch/main/...` so LLMs can fetch clean Markdown directly without HTML overhead. For browser viewing, replace the prefix with `https://github.com/Nyanifold/equitorch/blob/main/...`.

---

## 0. Global Outline

1. **[Package Scope and Software Layers](#1-package-scope-and-software-layers)**
   - Responsibilities and dependency boundaries of each top-level subpackage
   - When to use `core`, `nn`, `processing`, or `convert`
2. **[Mandatory Conventions and Common Pitfalls for LLMs](#2-mandatory-conventions-and-common-pitfalls-for-llms)**
   - 2.1 Naming, Imports, and Runtime Environment
   - 2.2 Symmetry Groups, Active Transformations, Real Spherical Harmonics Basis, and Angle Conventions (`SO(3)/O(3)` & `O(2)/SO(2)`)
   - 2.3 `ir_mul` Memory Layout, Multiplicity $\mu$, and Independent Channels `ChanneledIrreps` (Key Differences from `e3nn`)
   - 2.4 Tensor Product Channel Modes (`uuu` / `u1u` / `uu1`), Paths, and Weight Coordinates
   - 2.5 `AtomicDataDict`, Edge Direction, Periodic Geometry, and Physical Derivatives
   - 2.6 Device/Dtype Migration, Execution Policies, Higher-Order AD, and Equivariance Testing
3. **[Online Documentation Map (`docs/en/`)](#3-online-documentation-map)**
   - 3.1 Getting Started, Tutorials, and Global Reuse Guide
   - 3.2 Irreducible Representations, Layouts, and Coupling Plans (`irreps/`)
   - 3.3 Graph Data Contracts, Geometry Processing, and Physical Constants (`data/`)
   - 3.4 Core Equivariant Primitives (`primitives/`)
   - 3.5 Shared Network Modules and Readouts (`nn/`)
   - 3.6 Reference Network Architectures (`networks/`)
   - 3.7 Cross-Framework Conversion and Verification (`conversion/`)
   - 3.8 Mathematical Definitions Reference (`math/`)
4. **[Guidance for Building Custom Networks and Reusing Reference Models](#4-guidance-for-building-custom-networks-and-reusing-reference-models)**
   - 4.1 Task-to-Module Decision Table
   - 4.2 Minimal Canonical Code Templates (Tensor Primitives / Periodic Force & Stress Readout)
5. **[Source Locations and Python Commands for Live Docstring Inspection](#5-source-locations-and-python-commands-for-live-docstring-inspection)**
   - 5.1 Generic One-Liners for Signatures and Docstrings
   - 5.2 Layer-by-Layer Source Paths and Docstring Lookup Commands
   - 5.3 Listing Exported Symbols and Keyword Search

---

## 1. Package Scope and Software Layers

`equitorch` is a unified equivariant neural network library for molecular, materials, and quantum-chemical modeling. Every equivariant module satisfies the exact transformation law for its declared symmetry group $G \in \{SO(3), O(3), SO(2), O(2)\}$:

$$
f_\theta\big(\rho_{\mathrm{in}}(g)x\big) = \rho_{\mathrm{out}}(g)f_\theta(x), \qquad g \in G.
$$

The library is organized into the following public subpackages with strict responsibilities:

| Subpackage | Responsibility | Typical Usage Boundary |
|---|---|---|
| `equitorch.constants` | Fundamental physical unit conversions and periodic table data | Unit conversions, atomic numbers, chemical symbols, masses, and radii |
| `equitorch.irreps` | `O(3)/SO(3)` & `O(2)/SO(2)` irreps, independent channels, layout transposes, and TP/contraction plans | Declaring transformation laws, validating trailing tensor shapes, planning couplings and layouts |
| `equitorch.data` | Canonical `AtomicDataDict` keys, `SpeciesTable`, condition specs, `GraphPartition`, and offline fixtures | Species index encoding, global/node condition prep, batched graph partitions, test fixtures |
| `equitorch.processing` | Neighbor-graph search, periodic shifts, differentiable edge geometry, symmetric strain, orbital block packing | Discrete graph construction + differentiable geometry/strain/block packing on fixed topology |
| `equitorch.core` | Equivariant and general primitives operating directly on tensors | Spherical harmonics, Wigner-$D$, block linears, tensor products, symmetric contractions, $O(2)$ ops, $O(3)\leftrightarrow O(2)$ alignment, radials, grids, scatter |
| `equitorch.nn` | Reusable graph/network layers, physical/tensor/Hamiltonian readouts (`readouts/`), and reference architectures (`models/`) | Building custom GNNs/Transformers, reusing edge frames/attention/experts/low-rank/readouts, or instantiating reference models |
| `equitorch.convert` | Cross-framework conversion (NequIP, Allegro, MACE, EquiformerV2/V3, eSCN, eSEN, UMA, GGNN, DPA-4, QHNet/V2, QHFlow2, DeePTB-E3) and numerical/higher-AD verification | Lossless weight/graph migration and forward/backward/HVP equivalence verification |

**Layer selection rule**:
- Operating directly on tensors without dictionary keys $\rightarrow$ `equitorch.irreps` + `equitorch.core`.
- Building graph message passing, edge frames, spherical attention, conditioning, physical/tensor/Hamiltonian readouts, or full networks $\rightarrow$ `equitorch.nn`.
- Neighbor graphs, periodic shifts, virtual strain, or orbital pair packing $\rightarrow$ `equitorch.data` + `equitorch.processing`. Do not hardcode neighbor searches or atomic-number lookups inside model `forward()`.

---

## 2. Mandatory Conventions and Common Pitfalls for LLMs

### 2.1 Naming, Imports, and Runtime Environment

1. **Exact spelling**: Always write **`equitorch` / `Equitorch`**—**never `EquiTorch`**. Internal abbreviations, env vars, and custom op namespaces use **`eqt` / `Eqt` / `EQT`** (e.g., `EQT_WEIGHTED_TP_GROUPING`, `EQT_TEST_DATA_DIR`, `EQT_QHFLOW2_FAIRCHEM_PATH`, `torch.ops.eqt_wigner`).
2. **Environment management**: The repository uses `uv` (Python >= 3.12). Run scripts/tests via `uv run --no-sync python ...` / `uv run --no-sync pytest ...`. In read-only home directories (sandboxes/containers), set `TRITON_CACHE_DIR=/tmp/triton_cache` for GPU/Triton execution.
3. **Top-level exports**: Most core irreps and primitives are re-exported directly from `equitorch` (e.g., `Irrep`, `Irreps`, `IrrepO2`, `IrrepsO2`, `ChanneledIrreps`, `SphericalHarmonics`, `PerIrrepLinear`, `TensorProduct`, `Gate`, `EquivariantNorm`, `RadialBasis`, `ScatterSum`, `GradientOutput`). However, `IrrepsProduct`, `IrrepsFactorize`, `configure_execution`, `clear_execution_caches`, and `representation_from_*` must be imported from `equitorch.core`. See [Section 5.3](#53-listing-exported-symbols-and-keyword-search) to inspect all `__all__` lists.

### 2.2 Symmetry Groups, Active Transformations, Real Spherical Harmonics Basis, and Angle Conventions

1. **Active transformation semantics**: The coordinate frame stays fixed while group elements $g$ act directly on positions and features: $\mathbf{r} \mapsto g\mathbf{r}$ and $x \mapsto \rho(g)x$.
2. **Degree-1 real spherical harmonics follow `(y, z, x)`, NOT `(x, y, z)` (most frequent pitfall)**:
   - Cartesian physical vectors (`pos`, `edge_vectors`, `forces`) always use **`(x, y, z)`**.
   - Real spherical harmonics and internal $l=1$ irreps coefficients ($m = -1, 0, +1$) always use **`(y, z, x)`**:
     $$\mathbf{Y}^0 = (1), \qquad \mathbf{Y}^1(\hat{\mathbf{r}}) = \sqrt{3}\,(\hat{r}_y, \hat{r}_z, \hat{r}_x).$$
   - Always use **`FromEuc` / `ToEuc`** to convert between Cartesian `(x, y, z)` vectors and $l=1$ irreps coefficients `(y, z, x)` (pure permutation, no $\sqrt{3}$ scaling).
3. **`SO(3)` / `O(3)` irreps and parity (`Irrep` / `Irreps`)**:
   - `Irrep(l, p)`: `p = +1` is even `e` (true scalar `0e`, axial vector `1e`), `p = -1` is odd `o` (pseudoscalar `0o`, polar vector `1o`), `p = None` is parity-less `SO(3)`.
   - `Irreps` enforces canonical ordering on construction: merges duplicate `(l, p)` blocks and sorts by **ascending `l`, then `e < o` (`+1` before `-1`)**; unsorted string input emits a warning and auto-sorts.
   - **Mixing `O(3)` (with parity) and `SO(3)` (without parity) in the same `Irreps` or operator is strictly forbidden.**
   - Biases are only permitted on trivial scalars (`0e` or `SO(3)` `0`); scalar gates in `Gate` must be invariant scalars (`0e` or `SO(3)` `0`).
4. **`O(2)` / `SO(2)` real representations and alignment (`IrrepO2` / `IrrepsO2`)**:
   - Canonical primary names are `IrrepO2`, `IrrepsO2`, `LinearO2`, `TensorProductO2`, `FullTensorProductO2`, `GateO2`, `NormO2`, `O3ToO2`, `O2ToO3`, `O3ToO2Aligned`, and `O2AlignedToO3` (exact aliases `SO2Irrep`, `SO2RealIrreps`, `SO2Linear`, `SO2TensorProduct`, `SO2RealGate`, `SO2RealNorm`, `SO3ToSO2*` remain available).
   - `m = 0` has `dim = 1` (`0e`/`0o` in `O(2)`, `0` in `SO(2)`); `m >= 1` has `dim = 2` in **`cos/sin` order** (`+m` first, `-m` second; no `e/o` suffix).
   - Use `"o2:3x1 + 2x2"` / `"so2:3x1 + 2x2"` prefixes when only `m >= 1` blocks are present. **Mixing `O(2)` and `SO(2)` is strictly forbidden.**
   - **Strict `O(2)` reflection-equivariance rules**: In `O(2)` mode, `LinearO2` enforces `mixing="real"` (rejects `"complex"`, no bias on `0o`), `GateO2` enforces `mode="real"`, and `NormO2` forbids `center=True` when `0o` is present. When aligning global `O(3)` features to local `O(2)`, use `O3ToO2(..., o2=True)` / `O3ToO2Aligned(..., o2=True)` so $s_0 = p(-1)^l$ splitting and $J$-twist standardization are applied.
5. **Special `Irreps` Construction Forms for `SO(3)` / `O(3)` / `SO(2)` / `O(2)`**:

| Group / Form | Construction Syntax | Expansion & Notes |
|---|---|---|
| `SO(3)` integer shorthand | `Irreps(2)`, `16 * Irreps(2)` | `1x0 + 1x1 + 1x2` (parity-less `SO(3)`, 1 copy per degree); integer `*` scales all multiplicities |
| `O(3)` natural spherical parity | `Irreps.spherical(3)` | `1x0e + 1x1o + 1x2e + 1x3o` ($p_l = (-1)^l$); scale copies via `32 * Irreps.spherical(3)` |
| `O(3)` both parities | `Irreps.both_parities(1)` | `1x0e + 1x0o + 1x1e + 1x1o` (1 `e` and 1 `o` copy for every $l = 0\dots k$) |
| `SO(3)` / `O(3)` shorthand, sequences & empty | `Irreps("0e + 1o")`, `Irreps([(4, (0, 1)), (3, "1o")])`, `Irreps([])` | `1x` may be omitted in strings (unsorted strings warn); tuple sequences sort/merge silently; empty irreps require `Irreps([])` (`Irreps("")` raises `ValueError`) |
| `SO(2)` integer shorthand | `IrrepsO2(2)` (equiv. `o2=False`) | `1x0 + 1x1 + 1x2` (parity-less `SO(2)`) |
| `O(2)` integer shorthand | `IrrepsO2(2, o2=True)` | `1x0e + 1x0o + 1x1 + 1x2` (`O(2)`, bare integer `k` expands to `0e + 0o + 1 + ... + k`) |
| `O(2)` / `SO(2)` positive-frequency only (`m >= 1`) | `IrrepsO2("o2:3x1 + 2x2")` / `IrrepsO2("3x1 + 2x2", o2=True)`<br>`IrrepsO2("so2:3x1 + 2x2")` / `IrrepsO2("3x1 + 2x2", o2=False)` | Without `m=0`, unprefixed strings default to `SO(2)`; use `"o2:"` or `o2=True` for `O(2)`. Under `o2=True` / `"o2:"`, bare `0` is forbidden in strings/collections (must write `0e`/`0o`); `1e`/`1o` raises `ValueError` |
| `O(2)` / `SO(2)` empty irreps | `IrrepsO2("o2:")` / `IrrepsO2([], o2=True)` (empty `O(2)`)<br>`IrrepsO2("so2:")` / `IrrepsO2([])` (empty `SO(2)`) | Bare `IrrepsO2("")` raises `ValueError`; same-group `+`, integer `*`, and `.filter(...)` are supported |
| `ChanneledIrreps` group shortcuts | `ChanneledIrreps(4, C)`, `ChanneledIrreps(Irreps.spherical(4), C)`<br>`ChanneledIrreps(2, C, "SO2")`, `ChanneledIrreps(2, C, "O2")`<br>`ChanneledIrreps("o2:2x0e + 3x1", C)`, `ChanneledIrreps.from_actual(ir, C)` | Integer `k` defaults to `SO(3)` (invalid with `group="O3"`); `"o2:"`/`"so2:"` prefixes auto-route to `IrrepsO2`, while unprefixed `O(2)/SO(2)` strings require explicit `group="O2"`/`"SO2"` |

6. **Rotation and angle conventions**:
   - Quaternions use `(w, x, y, z)`; Euler angles use active ZYZ convention $R = Z(\alpha)Y(\beta)Z(\gamma)$; spherical polar angle $\theta$ is measured from $+Z$ and azimuth $\phi$ increases from $+X$ toward $+Y$.

### 2.3 `ir_mul` Memory Layout, Multiplicity $\mu$, and Independent Channels `ChanneledIrreps` (Key Differences from `e3nn`)

This is the **#1 source of shape/numerical bugs** for LLMs familiar with `e3nn`:

1. **Intra-block axis order is `ir_mul` = `(m, copy)`, OPPOSITE to `e3nn`'s `mul_ir` = `(copy, m)`**:
   - A `2x1o` block in `equitorch` is ordered `(y_0, y_1, z_0, z_1, x_0, x_1)`, whereas in `e3nn` it is `(y_0, z_0, x_0, y_1, z_1, x_1)`.
   - A positive-frequency `2x1` block in `IrrepsO2` is ordered `(c_0, c_1, s_0, s_1)` (all cosine copies before all sine copies).
   - At `e3nn` boundaries, always bridge via `TransposeIrrepsLayout` (intra-block `ir_mul` $\leftrightarrow$ `mul_ir`) and `IrrepsOrderPlan` (source block permutation)—never `view` directly.
2. **Base multiplicity $\mu$ and independent channels $C$ are strictly orthogonal—no automatic channel inference**:
   - Plain `Irreps("4x0e + 2x1o")` declares flat storage `(..., D)` with $C=1$.
   - Independent channels **must be explicitly declared** via `ChanneledIrreps(Irreps("4x0e + 2x1o"), C)` (or tuple `(irreps, C)`), storing `(..., D, C)` with conceptual block view `(..., d, mu, C)`. Even when $C=1$, `ChanneledIrreps(ir, 1)` keeps a trailing channel axis of size 1.
   - To factor total multiplicities $\nu_a = \mu_a C$ into base $\mu_a$ and explicit $C$, use `ChanneledIrreps.from_actual(actual_irreps, C)`. The library does **not** guess $C = \gcd(\nu_a)$.
3. **Check whether each primitive consumes flat `(..., D * C)` or 3D `(..., D, C)`**:

| Primitive Family | Plain `Irreps` Shape | `ChanneledIrreps(..., C)` Shape | Crucial Note |
|---|---|---|---|
| `PerIrrepLinear` | `(..., D)` | **`(..., D * C)` (flat!)** | Uses a flat trailing axis even for `ChanneledIrreps`; bridge with `IrrepsReshape` |
| `PerIrrepsBilinear` | `(N, D_in)` + `(N, A)` | Plain `Irreps` only | `irreps_attr` must contain only `0e` or `SO(3)` `0` |
| `TensorProduct` / `FullTensorProduct` (`SO(3)/O(3)`) | First input is still `(N, D1, 1)` | `(N, D1, C)` | First input is always 3D `(N, D1, C)`; `u1u` second input & `uu1` output follow plain vs channeled declaration |
| `SymmetricContraction` | `(..., D_in, 1)` | `(..., D_in, C)` | Always uses explicit trailing channel axis `C` |
| `Gate` / `EquivariantNorm` / `TensorDot` / `TensorNorm` / `RepresentationAction` / `SplitIrreps` / `O3ToO2` | `(..., D)` | `(..., D, C)` | Strictly follows plain vs `ChanneledIrreps` declaration |
| `LinearO2` / `GateO2` / `NormO2` / `TensorProductO2` / `RepresentationActionO2` | `(..., D)` | `(..., D, C)` | Unlike `PerIrrepLinear`, `LinearO2` keeps `(..., D, C)` when given `ChanneledIrreps` |
| `IrrepsProduct` / `IrrepsFactorize` | `channeled=False`: `(..., D)` | `channeled=True`: `(..., D, C)` | Controlled explicitly by boolean `channeled`, never inferred from rank |

### 2.4 Tensor Product Channel Modes (`uuu` / `u1u` / `uu1`), Paths, and Weight Coordinates

- **`uuu`**: All three operands have `C` channels matched 1-to-1; each copy path holds `(C,)` weights (equivalent to `e3nn` `uuu`).
- **`u1u`**: Second operand is single-channel (e.g., edge spherical harmonics) shared across all `C` channels (equivalent to `e3nn` `uvu` with $v=1$).
- **`uu1`**: Input channels match 1-to-1 and sum into a single output channel (equivalent to `e3nn` `uuw` with $w=1$).
- **`paths` (blocks) vs `copy_paths` (global copies)**:
  - `paths=[(i1, i2, i3), ...]` selects canonical block indices; `copy_paths=[(I, J, K), ...]` selects global copy indices (`O(2)/SO(2)` uses 4-tuples `(..., branch)`).
  - External weights have shape `(C, P)` (shared) or `(N, C, P)` (per-sample), where `P = len(tp.weight_paths)`. **External weight generators MUST follow `tp.weight_paths` (`tp.plan.copy_paths`) column order verbatim.**

### 2.5 `AtomicDataDict`, Edge Direction, Periodic Geometry, and Physical Derivatives

1. **Canonical dictionary keys** (`equitorch.data.keys`):
   - `pos (N, 3)`, `atomic_numbers (N,)` (atomic $Z$), `atom_types (N,)` (`0..T-1` indices via `SpeciesTable.encode`), `edge_index (2, E)`, `batch (N,)`, `ptr (B+1,)`, `cell (B, 3, 3)` (row-major lattice vectors), `pbc (B, 3)` bool, `unit_shifts (E, 3)` (integer lattice shifts).
   - `edge_vectors (E, 3)`, `edge_lengths (E, 1)` (note: dictionary contract is `(E, 1)`, whereas pure tensor function `edge_geometry` returns `(E,)`).
   - Outputs: `total_energy (B,)`, `atomic_energy (N,)`, `forces (N, 3)`, `stress (B, 3, 3)`, `virial (B, 3, 3)`.
2. **Directed edge convention**:
   - Canonical `equitorch.processing` and `ScatterSum` use **`edge_index[0] = src (sender)` and `edge_index[1] = dst (receiver)`**, with directed displacement:
     $$\mathbf{r}_e = \mathbf{r}_{t(e)} - \mathbf{r}_{s(e)} + \mathbf{n}_e^{\mathsf T} A_{b(s(e))}.$$
   - Individual reference models (e.g., NequIP/Allegro, EquiformerV2/V3, DPA-4 SeZM) may retain source-paper conventions for specific fields—always check `docs/en/data/dictionary_contracts.md` and `docs/en/nn/edge_frames.md` when reusing reference submodules.
3. **Separate discrete topology from differentiable geometry (essential for forces & stress)**:
   - `ase_neighborlist`, `radius_graph`, `molecular_radius_graph`, and `prepare_edge_domain` compute discrete `(edge_index, unit_shifts)` and are **non-differentiable**.
   - For conservative forces ($-\partial E/\partial \mathbf{r}$) and stress (via virtual strain `apply_graph_strain`), fix the discrete edge domain first, then run `edge_displacements` / `edge_geometry` on `requires_grad=True` positions and strain tensors, and differentiate with `GradientOutput` or `scalar_gradients`.
   - Always apply a smooth cutoff envelope (`PolynomialCutoff`, `C3Cutoff`, `XPLORCutoff`) at $r_{\mathrm{cut}}$ so forces remain continuous as atoms cross the cutoff.

### 2.6 Device/Dtype Migration, Execution Policies, Higher-Order AD, and Equivariance Testing

1. **Never hardcode `dtype` or `device`**: Always infer from input tensors and move modules via `.to(device=..., dtype=...)` prior to forward. For `RebuildableExecution` subclasses (`TensorProduct`, `FullTensorProduct`, `TensorProductO2`, `SymmetricContraction`), `cuet` execution kernels are automatically rebuilt during `Module.to()` / `_apply()` to match the anchor device and math dtype.
2. **Execution policy & caches**:
   - `equitorch.core.configure_execution(module, policy="auto" | "autograd")` switches execution backends while preserving exact parameter coordinates; use `policy="autograd"` if higher-order derivatives encounter fused-kernel limitations.
   - `EQT_WEIGHTED_TP_GROUPING` (default `1`, accepts `1/true/on` or `0/false/off`) toggles construction-time grouped polynomial execution without altering parameter coordinates.
   - After merging low-rank adapters or exporting experts, call `equitorch.core.clear_execution_caches(module)`.
3. **Equivariance verification rules**:
   - **Never compare equivariant features, gradients, or HVPs using component-wise `abs(diff)` on representation axes.** Always compute **L2 norms (`torch.norm(p=2)`)** over representation axes (or reuse `equitorch.convert.base.verification.compare_tensor`).
   - Always test non-trivial dimensions (`N >= 2`, `C >= 2`, `l_max >= 1`, `M >= 1`), both `torch.float32` and `torch.float64`, and include $\det R = -1$ reflections/inversions for $O(3)$ / $O(2)$ checks.

---

## 3. Online Documentation Map

All URLs below use `https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/...` for direct raw Markdown fetching.

### 3.1 Getting Started, Tutorials, and Global Reuse Guide

| Goal | Online Markdown File |
|---|---|
| Documentation home and layer map | [docs/en/index.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/index.md) |
| **Task-driven developer & reuse guide (read first)** | [docs/en/guide.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/guide.md) |
| Tutorial series overview | [docs/en/tutorials/index.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/tutorials/index.md) |
| Ch. 1: Symmetry & equivariance foundations (`FromEuc`/`ToEuc`, chirality) | [docs/en/tutorials/01_symmetry_and_equivariance.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/tutorials/01_symmetry_and_equivariance.md) |
| Ch. 2: Molecular graphs, radials, and cutoff force continuity | [docs/en/tutorials/02_molecular_graphs_and_radials.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/tutorials/02_molecular_graphs_and_radials.md) |
| Ch. 3: $SO(3)/O(3)$ representations and single-input operators | [docs/en/tutorials/03_so3_representations_and_operators.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/tutorials/03_so3_representations_and_operators.md) |
| Ch. 4: Tensor products and rank-2 / Hamiltonian / spin readouts | [docs/en/tutorials/04_tensor_product_and_readouts.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/tutorials/04_tensor_product_and_readouts.md) |
| Ch. 5: $O(2)/SO(2)$ alignment and `mmax` truncation | [docs/en/tutorials/05_o2_alignment_and_mmax.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/tutorials/05_o2_alignment_and_mmax.md) |
| Ch. 6: Periodic boundary conditions (PBC) and virtual-strain stress | [docs/en/tutorials/06_periodic_systems.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/tutorials/06_periodic_systems.md) |

### 3.2 Irreducible Representations, Layouts, and Coupling Plans

| Topic | Online Markdown File |
|---|---|
| `Irrep`, `Irreps` ($SO(3)/O(3)$ parity, sorting, queries) | [docs/en/irreps/o3.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/irreps/o3.md) |
| `IrrepO2`, `IrrepsO2` ($O(2)/SO(2)$ frequencies, `0e`/`0o`, `cos/sin`) | [docs/en/irreps/o2.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/irreps/o2.md) |
| `ChanneledIrreps`, `channeled_coerce` (base copies vs independent channels) | [docs/en/irreps/channeled.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/irreps/channeled.md) |
| `IrrepsLayout`, `IrrepsOrderPlan`, `TransposeIrrepsLayout`, `IrrepsReshape`, `SphericalLayout` | [docs/en/irreps/layout.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/irreps/layout.md) |
| `TensorProductPlan`, `TensorProductPlanO2`, `cg_couplings`, `o2_couplings`, execution grouping | [docs/en/irreps/coupling.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/irreps/coupling.md) |

### 3.3 Graph Data Contracts, Geometry Processing, and Physical Constants

| Topic | Online Markdown File |
|---|---|
| `AtomicDataDict` keys, `SpeciesTable`, `ConditionSpec`, `GraphPartition` | [docs/en/data/index.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/data/index.md) |
| Fundamental physical constants and periodic table (`equitorch.constants`) | [docs/en/data/constants.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/data/constants.md) |
| Neighbor search, periodic shifts, virtual strain, `prepare_edge_domain`, block packing | [docs/en/data/processing.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/data/processing.md) |
| **Per-module dictionary read/write/mutation contracts** | [docs/en/data/dictionary_contracts.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/data/dictionary_contracts.md) |
| Built-in offline fixtures (`load_mp` / `load_qm9` / `load_all`) | [docs/en/data/testing.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/data/testing.md) |

### 3.4 Core Equivariant Primitives (`equitorch.core`)

| Topic | Online Markdown File |
|---|---|
| `SphericalHarmonics` | [docs/en/primitives/spherical_harmonics.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/primitives/spherical_harmonics.md) |
| `TensorProduct`, `FullTensorProduct`, `TensorDot`, `TensorNorm` | [docs/en/primitives/tensor_product.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/primitives/tensor_product.md) |
| `PerIrrepLinear`, `PerIrrepsBilinear` | [docs/en/primitives/linears.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/primitives/linears.md) |
| `RepresentationMatrix`, `RepresentationAction`, `WignerD`, `RotationBlockPlan`, `ToEuc`/`FromEuc` | [docs/en/primitives/rotation.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/primitives/rotation.md) |
| `Gate`, `ScalarActivation`, `SwiGLU`, `PairProduct` | [docs/en/primitives/activations.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/primitives/activations.md) |
| `EquivariantNorm` and `normalization_kernels` | [docs/en/primitives/normalization.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/primitives/normalization.md) |
| `IrrepsProduct`, `IrrepsFactorize`, `SymmetricContraction`, `ContractionPlan` | [docs/en/primitives/irreps_product.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/primitives/irreps_product.md) |
| `LinearO2`, `TensorProductO2`, `FullTensorProductO2`, `GateO2`, `NormO2` | [docs/en/primitives/o2_ops.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/primitives/o2_ops.md) |
| `RepresentationMatrixO2`/`ActionO2`, `O3ToO2`, `O2ToO3`, `O3ToO2Aligned`, `O2AlignedToO3` | [docs/en/primitives/o2_alignment.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/primitives/o2_alignment.md) |
| `AlignedSO3Convolution` | [docs/en/primitives/aligned_convolution.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/primitives/aligned_convolution.md) |
| `RadialBasis`, `ExponentialBernsteinRadialBasis`, cutoffs, and `radial_functions` | [docs/en/primitives/radials.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/primitives/radials.md) |
| `ScatterSum`, `ScatterSoftmax`, `segment` | [docs/en/primitives/scatter.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/primitives/scatter.md) |
| `GridProjection`, `ToSphericalGrid`/`FromSphericalGrid`, `SO3GridProjection`, `FourierBasis`, `ZRotation` | [docs/en/primitives/grid.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/primitives/grid.md) |
| `SplitIrreps`, `Separable` | [docs/en/primitives/others.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/primitives/others.md) |

### 3.5 Shared Network Modules and Readouts (`equitorch.nn`)

| Topic | Online Markdown File |
|---|---|
| Local messages & polynomials (`TensorProductMessage`, `SphericalInteraction`, `SO2Polynomial`, `SymmetricPolynomial`) | [docs/en/nn/interactions.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/nn/interactions.md) |
| Edge attention & multi-head aggregation (`EnvelopeAttentionWeights`, `MultiHeadAttentionAggregation`, `FocusEdgeAttention`) | [docs/en/nn/attention.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/nn/attention.md) |
| Edge frames, smooth quaternions & angle origins (`EdgeFrame`, `LocalFrameMap`, `smooth_edge_quaternion`) | [docs/en/nn/edge_frames.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/nn/edge_frames.md) |
| Spherical & feature-group linears (`SphericalChannelLinear`, `DegreeChannelLinear`, `FocusSO2Linear`) | [docs/en/nn/linears.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/nn/linears.md) |
| Scalar activations & degree-wise gating (`IrrepsGatedActivation`, `IrrepsNormGate`, `SphericalGate`, `SO2GatedMLP`) | [docs/en/nn/gating.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/nn/gating.md) |
| Spherical & scalar normalization (`SphericalNorm`, `IrrepsRMSNorm`, `ScalarNorm`) | [docs/en/nn/normalization.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/nn/normalization.md) |
| Spherical grid nonlinearities & polynomial grids (`SphericalGridActivation`, `PolynomialGridNetwork`) | [docs/en/nn/grid.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/nn/grid.md) |
| Scalar networks & normalized activations (`NormalizedSiLU`, `VarianceScalarMLP`, `ScalarFeedForward`) | [docs/en/nn/scalar_networks.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/nn/scalar_networks.md) |
| Scalar conditioning & label routing (`ScalarConditionEmbedding`, `ChargeSpinCondition`) | [docs/en/nn/scalar_conditions.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/nn/scalar_conditions.md) |
| Scalar/species scaling & shifting (`ScalarScaleShift`, `AtomwiseAffine`, `IrrepsScaleShift`) | [docs/en/nn/scalar_scaling.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/nn/scalar_scaling.md) |
| Physical readouts (`ConservativeEdgeReadout`, `DenoisingReadout`, `ScreenedPairEnergy`, `ScalarPropertyFitting`) | [docs/en/nn/physical_readout.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/nn/physical_readout.md) |
| Rank-2 tensor & orbital operator readouts (`Rank2TensorReadout`, `SymmetricTensorReadout`, `PairMatrixReadout`, `OrbitalExpansion`, `OperatorBlockReadout`) | [docs/en/nn/tensor_readout.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/nn/tensor_readout.md) |
| Conservative force/stress gradient wrapper (`GradientOutput`) | [docs/en/nn/gradient_output.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/nn/gradient_output.md) |
| Low-rank weight parameterization & merging (`LowRankWeight`, `parametrize_low_rank`, `merge_low_rank`) | [docs/en/nn/low_rank.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/nn/low_rank.md) |
| Expert weights & export (`ExpertLinear`, `ExpertSO2Linear`, `merge_expert_layers`) | [docs/en/nn/experts.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/nn/experts.md) |
| Stochastic regularization, checkpointing & execution policy (`GraphDropPath`, `EquivariantDropout`, `checkpoint_call`, `configure_execution`) | [docs/en/nn/regularization.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/nn/regularization.md) |
| Execution engine, Triton $L=2$ aligned kernels & higher-order autodiff | [docs/en/nn/execution.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/nn/execution.md) |

### 3.6 Reference Network Architectures (`docs/en/networks/`)

| Category | Model | Online Markdown File |
|---|---|---|
| Potentials & GNNs | NequIP | [docs/en/networks/nequip.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/networks/nequip.md) |
| Potentials & GNNs | Allegro | [docs/en/networks/allegro.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/networks/allegro.md) |
| Potentials & GNNs | MACE | [docs/en/networks/mace.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/networks/mace.md) |
| Potentials & GNNs | GGNN EquFlash / V2 | [docs/en/networks/ggnn.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/networks/ggnn.md) |
| Spherical Transformers / $SO(2)$ | EquiformerV2 | [docs/en/networks/equiformer_v2.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/networks/equiformer_v2.md) |
| Spherical Transformers / $SO(2)$ | EquiformerV3 | [docs/en/networks/equiformer_v3.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/networks/equiformer_v3.md) |
| Spherical Transformers / $SO(2)$ | eSEN | [docs/en/networks/esen.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/networks/esen.md) |
| Spherical Transformers / $SO(2)$ | Fairchem eSCN | [docs/en/networks/escn.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/networks/escn.md) |
| Spherical Transformers / $SO(2)$ | Fairchem UMA | [docs/en/networks/fairchem.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/networks/fairchem.md) |
| Spherical Transformers / $SO(2)$ | DPA-4 SeZM | [docs/en/networks/dpa4.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/networks/dpa4.md) |
| Quantum Hamiltonians | QHNet | [docs/en/networks/qhnet.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/networks/qhnet.md) |
| Quantum Hamiltonians | QHNetV2 | [docs/en/networks/qhnet_v2.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/networks/qhnet_v2.md) |
| Quantum Hamiltonians | QHFlow2 | [docs/en/networks/qhflow2.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/networks/qhflow2.md) |
| Quantum Hamiltonians | DeepH-2 | [docs/en/networks/deeph2.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/networks/deeph2.md) |
| Quantum Hamiltonians | DeePTB-E3 (SLEM/LEM) | [docs/en/networks/deeptb_e3.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/networks/deeptb_e3.md) |

### 3.7 Cross-Framework Conversion and Verification (`docs/en/conversion/`)

| Topic | Online Markdown File |
|---|---|
| Overview & state submission (`ConversionSession`, `ConversionReport`) | [docs/en/conversion/index.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/conversion/index.md) |
| Input graphs & source field mappings | [docs/en/conversion/input_fields.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/conversion/input_fields.md) |
| Linear/TP maps, contractions, grids, stochastic compositions | [tensor_maps.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/conversion/tensor_maps.md), [contractions.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/conversion/contractions.md), [grid_fields.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/conversion/grid_fields.md), [stochastic.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/conversion/stochastic.md) |
| Full-model conversion guides (NequIP/Allegro, MACE, EV2/EV3, eSEN/eSCN, UMA, QHNet/QHFlow2/DeePTB-E3, DPA-4) | [local_potentials.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/conversion/local_potentials.md), [manybody_potentials.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/conversion/manybody_potentials.md), [spherical_models.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/conversion/spherical_models.md), [esen_models.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/conversion/esen_models.md), [uma_models.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/conversion/uma_models.md), [orbital_models.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/conversion/orbital_models.md), [conditioned_models.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/conversion/conditioned_models.md) |
| Parameterization, snapshots & numerical/higher-order verification | [parameter_state.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/conversion/parameter_state.md), [verification.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/conversion/verification.md) |

### 3.8 Mathematical Definitions Reference (`docs/en/math/`)

Consult these pages whenever you need exact formulas or symbol conventions:
- Overview & notation: [docs/en/math/index.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/math/index.md)
- Core primitives: [docs/en/math/core.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/math/core.md)
- Shared network modules: [docs/en/math/shared.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/math/shared.md)
- Reference networks & submodules: [docs/en/math/networks.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/math/networks.md)
- Representations, layouts & graph data: [docs/en/math/representations.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/math/representations.md)
- Conversion & verification: [docs/en/math/conversion.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/math/conversion.md)

---

## 4. Guidance for Building Custom Networks and Reusing Reference Models

### 4.1 Task-to-Module Decision Table

| Modeling Target | Recommended Symmetry & Irreps | Recommended Component Pipeline | Key Docs & Reference Models |
|---|---|---|---|
| **Conservative interatomic potential (energy + forces + stress)** | `O(3)` or `SO(3)` scalar readout (`0e`/`0`) | `prepare_edge_domain` $\rightarrow$ `apply_graph_strain` $\rightarrow$ `edge_geometry` $\rightarrow$ `RadialFeatures` + `SphericalHarmonics` $\rightarrow$ `TensorProductMessage` / `SymmetricContraction` $\rightarrow$ `ScatterSum` $\rightarrow$ `AtomwiseAffine` $\rightarrow$ `GradientOutput` | [guide.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/guide.md), [tutorials/06_periodic_systems.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/tutorials/06_periodic_systems.md), NequIP / MACE |
| **High-degree efficient convolution ($O(L^6) \to O(L^3)$)** | Global `SO(3)`/`O(3)` $\leftrightarrow$ local `SO(2)`/`O(2)` | `EdgeFrame` $\rightarrow$ `O3ToO2Aligned` / `SO3ToSO2Aligned` $\rightarrow$ `LinearO2` / `GateO2` / `TensorProductO2` $\rightarrow$ `O2AlignedToO3` (or `AlignedSO3Convolution`) | [tutorials/05_o2_alignment_and_mmax.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/tutorials/05_o2_alignment_and_mmax.md), EquiformerV2/V3, eSEN, eSCN |
| **Rank-2 physical tensors (polarizability, stress, dielectric)** | `O(3)`: `0e + 2e` (symmetric) or `0e + 1e + 2e` (general) | `PerIrrepLinear` / `SphericalChannelLinear` $\rightarrow$ `Rank2TensorReadout` / `SymmetricTensorReadout` (backed by `IrrepsFactorize`) | [nn/tensor_readout.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/nn/tensor_readout.md), [tutorials/04_tensor_product_and_readouts.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/tutorials/04_tensor_product_and_readouts.md) |
| **Quantum Hamiltonians / orbital operators / spin-orbital matrices** | Global `O(3)` or `SO(3)` (spinful couples Rank-3 `0e+1e`/`0+1`) + optional local `O(2)` | `prepare_edge_domain(..., reverse_key="pair_reverse")` $\rightarrow$ `LocalFrameMap` / `O3ToO2Aligned(..., o2=True)` $\rightarrow$ `OperatorBlockReadout` (over `OrbitalExpansion`; static/dynamic weights, irreps-level masking, `factorize=False`, configurable output keys) $\rightarrow$ `pack_pair_matrix` | [nn/tensor_readout.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/nn/tensor_readout.md), QHNet / QHNetV2 / QHFlow2 / DeepH-2 |
| **Multi-task / multi-species / global conditioning (charge, spin, T)** | Invariant scalar conditions + equivariant backbone | `ConditionSpec` + `prepare_conditions` $\rightarrow$ `ScalarConditionEmbedding` / `ExpertLinear` / `ExpertSO2Linear` / `LowRankWeight` | [nn/scalar_conditions.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/nn/scalar_conditions.md), [nn/experts.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/en/nn/experts.md), UMA / DPA-4 |

### 4.2 Minimal Canonical Code Templates

#### Template A: Channeled `O(3)` Tensor Product + Flat `PerIrrepLinear` Bridge

```python
import torch
from equitorch import (
    ChanneledIrreps, EquivariantNorm, Irreps, IrrepsReshape,
    PerIrrepLinear, SphericalHarmonics, TensorProduct,
)

C = 16
feat_spec = ChanneledIrreps(Irreps("1x0e + 1x1o + 1x2e"), C)
sh = SphericalHarmonics(l_max=2)  # irreps_out = 1x0e + 1x1o + 1x2e (plain, C=1)

tp = TensorProduct(feat_spec, sh.irreps_out, feat_spec, mode="u1u")
norm = EquivariantNorm(feat_spec, kind="layer_rms")
reshape = IrrepsReshape(feat_spec)
linear = PerIrrepLinear(feat_spec, feat_spec)

x = torch.randn(8, feat_spec.irreps.dim, C)            # (E, 9, 16)
edge_vec = torch.randn(8, 3)                           # Cartesian (x, y, z)
y_sh = sh(edge_vec)                                    # (E, 9)
h = norm(tp(x, y_sh))                                  # (E, 9, 16)
out = reshape.to_channels(linear(reshape.to_flat(h)))  # PerIrrepLinear consumes flat (E, 9*16)
```

#### Template B: Differentiable Periodic Geometry, Virtual Strain, Forces & Stress

```python
import torch
from equitorch import PolynomialCutoff, RadialBasis, ScatterSum
from equitorch.data import load_mp
from equitorch.processing import apply_graph_strain, edge_geometry, prepare_edge_domain

sample = load_mp(num=1, dtype=torch.float64)[0]
pos = sample["pos"].clone().requires_grad_(True)
cell = sample["cell"].unsqueeze(0).clone()             # (B=1, 3, 3)
pbc = sample["pbc"].unsqueeze(0)                       # (B=1, 3)
batch = torch.zeros(pos.shape[0], dtype=torch.long)

# 1. Discrete topology construction (non-differentiable), keeping autograd links on pos/cell
graph = prepare_edge_domain(
    {"pos": pos, "atomic_numbers": sample["atomic_numbers"], "batch": batch, "cell": cell, "pbc": pbc},
    cutoff=4.0,
)

# 2. Apply symmetric virtual strain and compute differentiable geometry on fixed edges
disp = torch.zeros(1, 3, 3, dtype=torch.float64, requires_grad=True)
pos_s, cell_s = apply_graph_strain(graph["pos"], disp, graph["batch"], cell=graph["cell"])
vec, dist = edge_geometry(pos_s, graph["edge_index"], unit_shifts=graph["unit_shifts"], cell=cell_s, batch=graph["batch"])

# 3. Smooth radial encoding -> scalar energy -> conservative forces & stress
rbf = RadialBasis(16, r_cut=4.0, kind="bessel_sin").double()
cut = PolynomialCutoff(r_max=4.0, p=6)
edge_e = (rbf(dist) * cut(dist).unsqueeze(-1)).sum(dim=-1)
node_e = ScatterSum()(edge_e, graph["edge_index"], num_nodes=pos.shape[0])
total_energy = node_e.sum()

dE_dpos, dE_ddisp = torch.autograd.grad(total_energy, (pos, disp), create_graph=True)
forces = -dE_dpos
volume = torch.linalg.det(cell).abs()
stress = dE_ddisp / volume.view(-1, 1, 1)
```

---

## 5. Source Locations and Python Commands for Live Docstring Inspection

Every public module, class, and function in `equitorch` includes Google-style docstrings with mathematical definitions, `Args`, `Attributes`, `Shape`, and `Note` sections. When working in a local environment, **inspect live signatures and docstrings via Python instead of guessing argument names or defaults**.

> Inside the repository's `uv` environment, replace `python` with `uv run --no-sync python`.

### 5.1 Generic One-Liners for Signatures and Docstrings

**1. Print the exact signature and full docstring of any class or function**:

```bash
python -c "import inspect; from equitorch.core import TensorProduct as T; print(inspect.signature(T)); print(); print(inspect.getdoc(T))"
```

**2. Print a class docstring plus all public method signatures and docstrings (e.g., `forward`, `to_so2_weights`)**:

```bash
python -c "import inspect; from equitorch.core import AlignedSO3Convolution as T; print('===', T.__name__, inspect.signature(T), '===\n', inspect.getdoc(T)); [print(f'\n--- .{k}{inspect.signature(v)} ---\n{inspect.getdoc(v)}') for k, v in T.__dict__.items() if not k.startswith('_') and callable(v)]"
```

**3. Print a module docstring and one-line summaries for every symbol in `__all__`**:

```bash
python -c "import importlib, inspect; m = importlib.import_module('equitorch.core.o2'); print(inspect.getdoc(m), '\n'); [print(f'- {n}: {(inspect.getdoc(getattr(m, n)) or \"\").splitlines()[0]}') for n in getattr(m, '__all__', [])]"
```

### 5.2 Layer-by-Layer Source Paths and Docstring Lookup Commands

| Domain | Source Path (Relative to Repo Root) | Live Docstring Inspection Command |
|---|---|---|
| **`SO(3)/O(3)` & `O(2)/SO(2)` irreps** | `equitorch/irreps/o3.py`, `o2.py`, `channeled.py`, `blocks.py`, `layout.py`, `spherical.py`, `tensor_product.py`, `o2_tensor_product.py`, `contraction.py` | `python -c "import inspect, equitorch.irreps as m; [print(f'=== {n} ===\n{inspect.getdoc(getattr(m, n))}\n') for n in ('Irrep', 'Irreps', 'IrrepO2', 'IrrepsO2', 'ChanneledIrreps', 'IrrepsLayout')]"` |
| **Spherical harmonics, rotations & Wigner-$D$** | `equitorch/core/spherical_harmonics.py`, `rotation.py`, `wigner_d.py` | `python -c "import inspect; from equitorch.core import SphericalHarmonics, RepresentationMatrix, RepresentationAction, RotationBlockPlan; [print(f'=== {c.__name__}{inspect.signature(c)} ===\n{inspect.getdoc(c)}\n') for c in (SphericalHarmonics, RepresentationMatrix, RepresentationAction, RotationBlockPlan)]"` |
| **Linears, tensor products, contractions & factorization** | `equitorch/core/linears.py`, `tensor_product.py`, `tensor_dot.py`, `symmetric_contraction.py`, `irreps_product.py`, `aligned_convolution.py` | `python -c "import inspect; from equitorch.core import PerIrrepLinear, PerIrrepsBilinear, TensorProduct, FullTensorProduct, SymmetricContraction, IrrepsProduct; [print(f'=== {c.__name__}{inspect.signature(c)} ===\n{inspect.getdoc(c)}\n') for c in (PerIrrepLinear, PerIrrepsBilinear, TensorProduct, FullTensorProduct, SymmetricContraction, IrrepsProduct)]"` |
| **`O(2)/SO(2)` ops & `O(3)` $\leftrightarrow$ `O(2)` alignment** | `equitorch/core/o2/{linear,tensor_product,gate,norm,fourier}.py`, `equitorch/core/o2_o3.py` | `python -c "import inspect; from equitorch.core import LinearO2, TensorProductO2, GateO2, NormO2, O3ToO2, O3ToO2Aligned; [print(f'=== {c.__name__}{inspect.signature(c)} ===\n{inspect.getdoc(c)}\n') for c in (LinearO2, TensorProductO2, GateO2, NormO2, O3ToO2, O3ToO2Aligned)]"` |
| **Gates, norms, radials, scatter & grids** | `equitorch/core/{activations,normalized_activation,normalization,radials,scatter,grid,spherical_grid,so3_grid,others}.py` | `python -c "import inspect; from equitorch.core import Gate, EquivariantNorm, RadialBasis, PolynomialCutoff, ScatterSum, ScatterSoftmax, ToSphericalGrid; [print(f'=== {c.__name__}{inspect.signature(c)} ===\n{inspect.getdoc(c)}\n') for c in (Gate, EquivariantNorm, RadialBasis, PolynomialCutoff, ScatterSum, ScatterSoftmax, ToSphericalGrid)]"` |
| **Execution policies & Triton Wigner kernels** | `equitorch/core/_execution.py`, `equitorch/core/_triton_wigner/` | `python -c "import inspect; from equitorch.core import configure_execution, clear_execution_caches; [print(f'=== {f.__name__}{inspect.signature(f)} ===\n{inspect.getdoc(f)}\n') for f in (configure_execution, clear_execution_caches)]"` |
| **Graph data, species, conditions & geometry** | `equitorch/data/{keys,species,conditions,routing,fixtures}.py`, `equitorch/processing/{graph,topology,strain,packing}.py` | `python -c "import inspect; from equitorch.data import SpeciesTable, ConditionSpec, prepare_conditions; from equitorch.processing import prepare_edge_domain, edge_displacements, edge_geometry, apply_graph_strain; [print(f'=== {x.__name__}{inspect.signature(x)} ===\n{inspect.getdoc(x)}\n') for x in (SpeciesTable, ConditionSpec, prepare_conditions, prepare_edge_domain, edge_displacements, edge_geometry, apply_graph_strain)]"` |
| **Shared network layers, readouts & gradients** | `equitorch/nn/{geometry,message_passing,attention,linears,gating,feature_normalization,experts,low_rank,regularization}.py`, `equitorch/nn/readouts/` | `python -c "import inspect; from equitorch.nn import EdgeFrame, TensorProductMessage, Rank2TensorReadout, OrbitalExpansion, OperatorBlockReadout, ConservativeEdgeReadout; from equitorch import GradientOutput; [print(f'=== {c.__name__}{inspect.signature(c)} ===\n{inspect.getdoc(c)}\n') for c in (EdgeFrame, TensorProductMessage, Rank2TensorReadout, OrbitalExpansion, OperatorBlockReadout, ConservativeEdgeReadout, GradientOutput)]"` |
| **Reference model architectures** | `equitorch/nn/models/{nequip,allegro,mace,ggnn,equiformer_v2,equiformer_v3,esen,escn.py,fairchem,dpa4.py,qhnet,qhnet_v2,qhflow2,deeph2,deeptb_e3}` | `python -c "import importlib, inspect; m = importlib.import_module('equitorch.nn.models.mace'); print(m.__all__); print(inspect.getdoc(m.MACE))"` (replace `mace` and `MACE` with target model) |
| **Conversion & verification** | `equitorch/convert/{base,modules,models}/` | `python -c "import inspect; from equitorch.convert import verify_module_conversion, ConversionReport, LinearConversionPlan; [print(f'=== {x.__name__}{inspect.signature(x)} ===\n{inspect.getdoc(x)}\n') for x in (verify_module_conversion, ConversionReport, LinearConversionPlan)]"` |

### 5.3 Listing Exported Symbols and Keyword Search

**List complete `__all__` exports across all top-level subpackages**:

```bash
python -c "import importlib; [print(f'[{name}]\n ', ', '.join(getattr(importlib.import_module(name), '__all__', []))) for name in ('equitorch', 'equitorch.irreps', 'equitorch.core', 'equitorch.data', 'equitorch.processing', 'equitorch.nn', 'equitorch.convert', 'equitorch.constants')]"
```

**Search exported classes/functions by keyword and print their one-line summaries** (e.g., `"Operator"` or `"Strain"`):

```bash
python -c "import importlib, inspect; kw = 'Operator'.lower(); [print(f'{m}.{n}: {(inspect.getdoc(getattr(mod, n)) or \"\").splitlines()[0]}') for m in ('equitorch.irreps', 'equitorch.core', 'equitorch.data', 'equitorch.processing', 'equitorch.nn', 'equitorch.convert') for mod in [importlib.import_module(m)] for n in getattr(mod, '__all__', []) if kw in n.lower()]"
```
