<p align="center">
  <img src="assets/logo-banner.svg" alt="equitorch" width="720">
</p>

# Equitorch: Unified Equivariant Neural Network Package

**Language / 语言:** English | [中文](README.zh.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python >= 3.12](https://img.shields.io/badge/Python-%3E%3D3.12-blue.svg)
![Version: 0.2.0](https://img.shields.io/badge/Version-0.2.0-green.svg)

`equitorch` (`0.2.0`) targets molecular, materials, and quantum-chemical modeling. It provides a unified irreducible-representation (`irreps`) system for $O(3)/SO(3)$ and $O(2)/SO(2)$ symmetries, high-performance equivariant primitives, shared network building blocks, differentiable graph processing, reference model implementations, and conversion/verification pipelines from external frameworks—including higher-order derivative checks.

All equivariant modules mathematically satisfy the exact transformation law between the declared input representation $\rho_{\mathrm{in}}$ and output representation $\rho_{\mathrm{out}}$ under symmetry group $G$:

$$
f_\theta(\rho_{\mathrm{in}}(g)x)=\rho_{\mathrm{out}}(g)f_\theta(x), \qquad g \in G.
$$

---

## Repository Structure

Public repository layout:

- **`equitorch/`**: Core package source
  - [`equitorch/constants/`](equitorch/constants/): Physical constants and periodic table definitions.
  - [`equitorch/irreps/`](equitorch/irreps/): $O(3)/SO(3)$ and $O(2)/SO(2)$ irreducible representations, independent-channel wrapper `ChanneledIrreps`, memory layouts, and tensor-product / contraction plans.
  - [`equitorch/data/`](equitorch/data/): `AtomicDataDict` field contracts, species tables, global scalar condition specs, and built-in fixture loaders (`load_mp` / `load_qm9`).
  - [`equitorch/processing/`](equitorch/processing/): Neighbor-graph construction, periodic shifts, symmetric strain `apply_graph_strain`, and orbital-matrix pair / block-tensor packing utilities.
  - [`equitorch/core/`](equitorch/core/): Equivariant and general primitives acting directly on tensors (real spherical harmonics, Wigner-$D$ rotations, $O(3)/SO(3)$ and $O(2)/SO(2)$ linears/tensor products/gates/normalizations, symmetric contractions, $O(3)\leftrightarrow O(2)$ alignment and aligned convolutions, spherical grids, radial bases and cutoffs, scatter reductions, and Triton Wigner kernels in [`_triton_wigner/`](equitorch/core/_triton_wigner/)).
  - [`equitorch/nn/`](equitorch/nn/): Reusable higher-level network modules (edge frames, attention, feed-forward blocks, conditioning, low-rank and expert layers), physical/tensor/Hamiltonian readouts ([`readouts/`](equitorch/nn/readouts/)), and reference architectures ([`models/`](equitorch/nn/models/): NequIP, Allegro, MACE, GGNN EquFlash/EquFlashV2, EquiformerV2/V3, eSEN, eSCN, UMA, DPA-4 SeZM, QHNet/QHNetV2, QHFlow2, DeepH-2, and DeePTB-E3).
  - [`equitorch/convert/`](equitorch/convert/): Cross-framework conversion pipelines for weights, graph inputs, and numerical equivalence verification.
  - [`equitorch/tests/`](equitorch/tests/): Unit tests, contract checks, and forward/backward/higher-derivative/equivariance parity tests against reference frameworks.
- **`docs/`**: MkDocs Material documentation source (English at [`docs/en/`](docs/en/index.md) and Chinese at [`docs/zh/`](docs/zh/index.md)), configured via [`mkdocs.en.yml`](mkdocs.en.yml) and [`mkdocs.yml`](mkdocs.yml).
- **`scripts/`**: Public utility scripts including local doc serving ([`serve_docs.sh`](scripts/serve_docs.sh)), tutorial training and figure generation, and model verification/benchmarking scripts.
- **`test_data/`**: Lightweight fixture datasets (`mp8.pt`, `qm9_32.pt`) used by tests and tutorials.
- **Root configuration & licensing**: [`pyproject.toml`](pyproject.toml), [`uv.lock`](uv.lock), [`LICENSE`](LICENSE), and `.python-version`.

---

## Installation

Requires **Python >= 3.12** on Linux with CUDA 12 (core dependencies in [`pyproject.toml`](pyproject.toml): `torch>=2.13`, `cuequivariance-torch>=0.10.0`, `cuequivariance-ops-torch-cu12`, `e3nn`, etc.). `uv` is recommended for environment and package management:

```bash
uv venv
source .venv/bin/activate

# Base install from GitHub
uv pip install git+https://github.com/Nyanifold/equitorch.git
```

Install optional dependency extras as needed:

```bash
# Neighbor-graph construction only (torch-cluster, ase)
uv pip install "equitorch[graph] @ git+https://github.com/Nyanifold/equitorch.git"

# Cross-framework conversion and graph preparation (torch-cluster, ase, torch-geometric)
uv pip install "equitorch[convert] @ git+https://github.com/Nyanifold/equitorch.git"

# Full test suite and tutorial figure plotting (pytest + graph/convert deps + matplotlib)
uv pip install "equitorch[test] @ git+https://github.com/Nyanifold/equitorch.git"

# Full development environment (test + ruff + pre-commit)
uv pip install "equitorch[dev] @ git+https://github.com/Nyanifold/equitorch.git"
```

---

## Quick Start

Constructing an equivariant `(N, D, C)` bilinear mapping with `ChanneledIrreps` and `TensorProduct`:

```python
import torch
from equitorch.irreps import ChanneledIrreps, Irreps
from equitorch.core import TensorProduct

features = ChanneledIrreps(Irreps("1x0+1x1+1x2"), 16)  # D = 1+3+5 = 9, C = 16
product = TensorProduct(features, features, features, mode="uuu")

x1 = torch.randn(4, 9, 16)
x2 = torch.randn(4, 9, 16)
out = product(x1, x2)  # (4, 9, 16)
```

---

## Common Development & Verification Commands

- **Run tests** (set `TRITON_CACHE_DIR` explicitly if home is read-only):
  ```bash
  TRITON_CACHE_DIR=/tmp/triton_cache uv run pytest
  ```
- **Static lint check**:
  ```bash
  uv run ruff check equitorch/ scripts/
  ```
- **Build or preview documentation locally**:
  ```bash
  uv run mkdocs build --strict --clean -f mkdocs.en.yml
  uv run mkdocs build --strict --clean
  ./scripts/serve_docs.sh  # serves both /en/ and /zh/ on http://localhost:9997
  ```

---

## Documentation Navigation

Full English documentation lives under [`docs/en/`](docs/en/index.md) (and Chinese under [`docs/zh/`](docs/zh/index.md)):

- **Tutorials & Getting Started**: Start from the [Documentation Home](docs/en/index.md) or the [Tutorial Series](docs/en/tutorials/index.md) covering symmetry foundations, molecular graphs and radials, $SO(3)/O(3)$ primitives, tensor products and higher-order readouts, $O(2)/SO(2)$ edge alignment, and periodic stress differentiation.
- **Custom Networks & Module Index**: See the [Developer & Reuse Guide](docs/en/guide.md) and [Channeled Irreps & Layouts](docs/en/irreps/channeled.md).
- **Data Flow & Graph Geometry**: See [Graph Data, Species & Conditions](docs/en/data/index.md), [Graph Processing & Differentiable Geometry](docs/en/data/processing.md), and [Dictionary Contracts](docs/en/data/dictionary_contracts.md).
- **Mathematical Definitions & Reference Networks**: See the [Mathematical Definitions Overview](docs/en/math/index.md) and architecture pages under [`docs/en/networks/`](docs/en/networks/).
- **Framework Conversion & Verification**: See [Conversion & Verification](docs/en/conversion/index.md) and [Numerical & Higher-Order Verification](docs/en/conversion/verification.md).

---

## License

This project is open-sourced under the **MIT License**; see [`LICENSE`](LICENSE). The bundled local Triton Wigner execution backend is adapted from the Fairchem MIT reference implementation; see [`equitorch/core/_triton_wigner/PROVENANCE.md`](equitorch/core/_triton_wigner/PROVENANCE.md) and [`equitorch/core/_triton_wigner/LICENSE.txt`](equitorch/core/_triton_wigner/LICENSE.txt) for attribution and local modifications.
