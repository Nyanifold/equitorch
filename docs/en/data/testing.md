# Test Data and Offline Structure Fixtures

`equitorch.data.load_mp`, `equitorch.data.load_qm9`, and `equitorch.data.load_all` provide offline crystal and molecule structure fixtures for unit tests, equivariance verification, and conversion cross-checks. They are intended strictly for testing and fixture validation, and are not model forward or production data-pipeline interfaces.

## Offline Structure Fixtures {#fixtures}

`load_mp`, `load_qm9`, and `load_all` load crystal and molecular structures from local test files. Each structure provides `name`, `atomic_numbers`, `pos`, `cell`, and `pbc`. Single-structure unit cells have shape `(3,3)` and periodicity flags `(3,)`; batched graph interfaces organize these into graph dimensions according to their contracts.

The loaders search for `mp8.pt` and `qm9_32.pt` in the following order: explicit `data_dir` (relative paths supported) $\to$ `EQT_TEST_DATA_DIR` (relative paths supported) $\to$ current working directory `./test_data/` $\to$ source repository root `test_data/` $\to$ user cache `~/.cache/equitorch/test_data/` (or `$XDG_CACHE_HOME/equitorch/test_data/`). If the file is absent locally and `download=True` (default), it is automatically downloaded from GitHub raw (`https://raw.githubusercontent.com/Nyanifold/equitorch/main/test_data/`, overridable via `EQT_TEST_DATA_URL`) and cached locally; when present locally or when `download=False`, loading stays strictly offline. Resulting tensors reside on CPU. `load_mp` and `load_qm9` return lists, and `load_all` returns a dictionary containing `mp` and `qm9` lists, with counts in `0–8` and `0–32` respectively. `num` selects a prefix of the saved structures, and `dtype` casts positions and unit cells. `seed` does not perform sampling during loading.

Below we load one crystal and one molecule, and construct an explicit non-periodic graph from the molecule fixture. Structure loading and neighbor/geometry preparation proceed through their respective entry points.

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
