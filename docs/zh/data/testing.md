# 测试数据与离线结构样例

`equitorch.data.load_mp`、`equitorch.data.load_qm9` 与 `equitorch.data.load_all` 为单元测试、等变性验证与转换对拍提供离线晶体及分子结构样例。它们仅用于测试与样例验证，不属于模型前向或生产数据管线接口。

## 离线结构样例 {#fixtures}

`load_mp`、`load_qm9` 和 `load_all` 从本地测试文件加载晶体与分子结构。每个结构提供 `name`、`atomic_numbers`、`pos`、`cell` 和 `pbc`。单结构晶胞为 `(3,3)`，周期标志为 `(3,)`；批图接口按其契约组织成图维。

加载器按以下顺序查找 `mp8.pt` 与 `qm9_32.pt`：显式参数 `data_dir`（支持相对路径）$\to$ 环境变量 `EQT_TEST_DATA_DIR`（支持相对路径）$\to$ 当前工作目录相对路径 `test_data/` $\to$ 源码仓库根目录 `test_data/` $\to$ 用户缓存目录 `~/.cache/equitorch/test_data/`（或 `$XDG_CACHE_HOME/equitorch/test_data/`）。若本地未找到文件且 `download=True`（默认），则自动从 GitHub raw（`https://raw.githubusercontent.com/Nyanifold/equitorch/main/test_data/`，可通过 `EQT_TEST_DATA_URL` 覆盖）下载并缓存到本地；若本地已有文件或设 `download=False`，则完全离线不触网。结果张量位于 CPU。`load_mp`、`load_qm9` 返回列表，`load_all` 返回包含 `mp`、`qm9` 列表的字典，数量范围分别为 0–8 和 0–32。`num` 选择已保存结构的前缀，`dtype` 转换位置和晶胞。`seed` 在加载阶段不参与采样。

下面读取各一个晶体和分子，用分子样例建立显式非周期图。结构加载与邻接/几何准备沿各自入口接续。

```python
import torch
from equitorch.data import load_all
from equitorch.convert.base.graphs import atomic_geometries
from equitorch.processing import ase_neighborlist

structures = load_all(num_mp=1, num_qm9=1, dtype=torch.float64)
molecule = structures["qm9"][0]
graph = atomic_geometries(molecule, r_max=3., neighborlist=ase_neighborlist)
assert len(structures["mp"]) == len(structures["qm9"]) == 1
assert graph["pos"].shape == molecule["pos"].shape
assert graph["pos"].dtype == graph["cell"].dtype == torch.float64
assert graph["atomic_numbers"].dtype == torch.int64
```

## API {#api}

::: equitorch.data.load_mp

::: equitorch.data.load_qm9

::: equitorch.data.load_all
