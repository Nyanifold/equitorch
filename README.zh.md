<p align="center">
  <img src="assets/logo-banner.svg" alt="equitorch" width="720">
</p>

# Equitorch：统一等变神经网络包

**语言 / Language:** 中文 | [English](README.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python >= 3.12](https://img.shields.io/badge/Python-%3E%3D3.12-blue.svg)
![Version: 0.2.0](https://img.shields.io/badge/Version-0.2.0-green.svg)

`equitorch`（`0.2.0`）面向分子、材料与量子化学建模，提供基于 $O(3)/SO(3)$ 与 $O(2)/SO(2)$ 等变群表示的统一不可约表示体系、高性能通用等变原语、共享网络组合、可微图处理、参考模型实现，以及外部框架到统一接口的转换与高阶导数验证工具。

所有等变模块在数学上严格满足声明对称群 $G$ 下输入表示 $\rho_{\mathrm{in}}$ 与输出表示 $\rho_{\mathrm{out}}$ 之间的变换律：

$$
f_\theta(\rho_{\mathrm{in}}(g)x)=\rho_{\mathrm{out}}(g)f_\theta(x), \qquad g \in G.
$$

---

## 仓库结构

以下为公开仓库的目录与文件组织：

- **`equitorch/`**：核心库源码
  - [`equitorch/constants/`](equitorch/constants/)：物理常数与元素周期表定义。
  - [`equitorch/irreps/`](equitorch/irreps/)：$O(3)/SO(3)$ 与 $O(2)/SO(2)$ 不可约表示、独立通道包装 `ChanneledIrreps`、存储布局与张量积/缩并计划。
  - [`equitorch/data/`](equitorch/data/)：`AtomicDataDict` 字段契约、物种表、全局标量条件规范与内置测试样本加载器（`load_mp` / `load_qm9`）。
  - [`equitorch/processing/`](equitorch/processing/)：邻居图构建、周期镜像位移、对称应变 `apply_graph_strain` 与轨道矩阵 pair / 块张量打包工具。
  - [`equitorch/core/`](equitorch/core/)：直接作用于张量的等变与通用原语（实球谐函数、Wigner-$D$ 旋转、$O(3)/SO(3)$ 与 $O(2)/SO(2)$ 线性/张量积/门控/归一化、对称缩并、$O(3)\leftrightarrow O(2)$ 对齐与卷积、球面网格、径向基截断、图聚合及 Triton Wigner 核 [`_triton_wigner/`](equitorch/core/_triton_wigner/)）。
  - [`equitorch/nn/`](equitorch/nn/)：可复用高层网络组件（边坐标架、注意力、前馈、条件编码、低秩与专家层）、物理/张量/哈密顿量读出（[`readouts/`](equitorch/nn/readouts/)）以及参考网络实现（[`models/`](equitorch/nn/models/)，涵盖 NequIP、Allegro、MACE、GGNN EquFlash/EquFlashV2、EquiformerV2/V3、eSEN、eSCN、UMA、DPA-4 SeZM、QHNet/QHNetV2、QHFlow2、DeepH-2、DeePTB-E3）。
  - [`equitorch/convert/`](equitorch/convert/)：参考框架权重、输入图构造与等价性验证的转换流水线。
  - [`equitorch/tests/`](equitorch/tests/)：单元测试、契约验证及参考模型前向/反向/高阶导数与等变性对拍测试。
- **`docs/`**：基于 MkDocs Material 构建的文档源码（中文位于 [`docs/zh/`](docs/zh/index.md)，英文位于 [`docs/en/`](docs/en/index.md)），分别由 [`mkdocs.yml`](mkdocs.yml) 与 [`mkdocs.en.yml`](mkdocs.en.yml) 配置。
- **`scripts/`**：公开辅助工具脚本，包含本地文档预览脚本 [`serve_docs.sh`](scripts/serve_docs.sh)、教程训练与可视化脚本以及基准/核对脚本。
- **`test_data/`**：测试与教程使用的轻量内置样例数据（`mp8.pt`、`qm9_32.pt`）。
- **根目录配置与协议**：[`pyproject.toml`](pyproject.toml)、[`uv.lock`](uv.lock)、[`LICENSE`](LICENSE) 与 `.python-version`。

---

## 环境安装

项目要求 **Python >= 3.12**（Linux + CUDA 12 环境，核心依赖见 [`pyproject.toml`](pyproject.toml)，包括 `torch>=2.13`、`cuequivariance-torch>=0.10.0`、`cuequivariance-ops-torch-cu12`、`e3nn` 等），推荐使用 `uv` 管理虚拟环境与安装：

```bash
uv venv
source .venv/bin/activate

# 从 GitHub 安装基础包
uv pip install git+https://github.com/Nyanifold/equitorch.git
```

按实际需求选择可选依赖组：

```bash
# 仅构建分子/晶体邻居图（torch-cluster, ase）
uv pip install "equitorch[graph] @ git+https://github.com/Nyanifold/equitorch.git"

# 跨框架模型转换与图输入准备（torch-cluster, ase, torch-geometric）
uv pip install "equitorch[convert] @ git+https://github.com/Nyanifold/equitorch.git"

# 运行完整测试套件与教程绘图（含 pytest 及转换/图依赖）
uv pip install "equitorch[test] @ git+https://github.com/Nyanifold/equitorch.git"

# 完整开发环境（含 test + ruff + pre-commit）
uv pip install "equitorch[dev] @ git+https://github.com/Nyanifold/equitorch.git"
```

---

## 快速上手

下面展示使用 `ChanneledIrreps` 与 `TensorProduct` 构造 `(N, D, C)` 等变双线性映射的基本用法：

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

## 常用开发与验证命令

- **运行测试**（若主目录只读，可显式指定 `TRITON_CACHE_DIR`）：
  ```bash
  TRITON_CACHE_DIR=/tmp/triton_cache uv run pytest
  ```
- **静态代码检查**：
  ```bash
  uv run ruff check equitorch/ scripts/
  ```
- **构建或本地预览文档**：
  ```bash
  uv run mkdocs build --strict --clean
  uv run mkdocs build --strict --clean -f mkdocs.en.yml
  ./scripts/serve_docs.sh  # 在 http://localhost:9997 同时提供 /zh/ 与 /en/
  ```

---

## 文档导航

完整文档源码位于 [`docs/zh/`](docs/zh/index.md)（英文版位于 [`docs/en/`](docs/en/index.md)），推荐按场景查阅：

- **入门与原理教程**：从[文档首页](docs/zh/index.md)或[系列教程](docs/zh/tutorials/index.md)开始，循序了解对称性、分子图与径向基、$SO(3)/O(3)$ 原语、张量积与高阶读出、$O(2)/SO(2)$ 边对齐以及周期体系应力微分。
- **自定义网络与模块检索**：参见[开发与复用索引](docs/zh/guide.md)及[不可约表示与通道布局](docs/zh/irreps/channeled.md)。
- **数据流与几何接口**：参见[图数据、物种与条件](docs/zh/data/index.md)、[图处理与可微几何](docs/zh/data/processing.md)和[字典契约](docs/zh/data/dictionary_contracts.md)。
- **数学定义与参考实现**：全部原语与网络公式见[数学定义总览](docs/zh/math/index.md)，已有模型架构参考 [`docs/zh/networks/`](docs/zh/networks/)。
- **模型转换与等价性验证**：参见[转换与验证](docs/zh/conversion/index.md)与[数值与高阶验证](docs/zh/conversion/verification.md)。

---

## 开源协议

本项目基于 **MIT License** 开源，完整条款见 [`LICENSE`](LICENSE)。随包分发的局部 Triton Wigner 执行后端来自 Fairchem MIT 参考实现并在本仓库保持独立适配，具体归属与修改说明见 [`equitorch/core/_triton_wigner/PROVENANCE.md`](equitorch/core/_triton_wigner/PROVENANCE.md) 与 [`equitorch/core/_triton_wigner/LICENSE.txt`](equitorch/core/_triton_wigner/LICENSE.txt)。
