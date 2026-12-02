r"""晶体与分子结构样例加载器。

load_mp 与 load_qm9 优先从本地相对路径 `test_data/`、源码仓库根 `test_data/`
或用户缓存目录读取固定结构（也可通过 `data_dir` 或环境变量 `EQT_TEST_DATA_DIR`
显式指定目录）。若本地文件缺失且 `download=True`，则自动从 GitHub raw
下载并缓存到本地后再加载；位置与晶胞转换为请求精度。

每个单结构字典包含 name、atomic_numbers (N,)、pos (N,3)、cell (3,3)
和 pbc (3,)。原子序数为 int64，位置单位为 Å。批图接口按其契约添加图维。
图拓扑及边几何由 equitorch.processing 和对应数据转换器准备。
"""

from __future__ import annotations

import os
import tempfile
import urllib.request
from pathlib import Path

import torch

__all__ = ["load_mp", "load_qm9", "load_all"]

_DEFAULT_GITHUB_RAW_BASE = (
    "https://raw.githubusercontent.com/Nyanifold/equitorch/main/test_data"
)
_MP_FILE = "mp8.pt"
_QM9_FILE = "qm9_32.pt"
_MP_MAX = 8
_QM9_MAX = 32
_DOWNLOAD_TIMEOUT = 30


def _default_cache_dir() -> Path:
    """返回下载样例数据的默认用户缓存目录。"""
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg_cache) if xdg_cache else (Path.home() / ".cache")
    return base / "equitorch" / "test_data"


def _fixture_url(filename: str) -> str:
    """构造指定样例文件的远程下载 URL（默认指向 GitHub raw）。"""
    base = (os.environ.get("EQT_TEST_DATA_URL") or _DEFAULT_GITHUB_RAW_BASE).rstrip("/")
    return f"{base}/{filename}"


def _download_file(filename: str, target: Path) -> Path:
    """从 GitHub raw 下载样例文件并原子写入目标路径。"""
    url = _fixture_url(filename)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent,
            prefix=f".{filename}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            with urllib.request.urlopen(url, timeout=_DOWNLOAD_TIMEOUT) as response:
                while True:
                    chunk = response.read(65536)
                    if not chunk:
                        break
                    tmp_file.write(chunk)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()
        raise
    return target


def _resolve_file(
    filename: str,
    *,
    data_dir: str | os.PathLike[str] | None = None,
    download: bool = True,
) -> Path:
    """按相对路径 / 环境变量 / 源码目录 / 用户缓存查找文件，缺失时可选下载。"""
    if not isinstance(download, bool):
        raise ValueError("download must be bool")

    if data_dir is not None:
        target = Path(data_dir) / filename
        if target.is_file():
            return target
        if download:
            return _download_file(filename, target)
        raise FileNotFoundError(
            f"固化数据缺失: {target}（可传 download=True 从 GitHub raw 自动下载）。"
        )

    env_dir = os.environ.get("EQT_TEST_DATA_DIR")
    if env_dir:
        target = Path(env_dir) / filename
        if target.is_file():
            return target
        if download:
            return _download_file(filename, target)
        raise FileNotFoundError(
            f"固化数据缺失: {target}（来自 EQT_TEST_DATA_DIR；"
            "可传 download=True 从 GitHub raw 自动下载）。"
        )

    candidates = [
        Path("test_data") / filename,
        Path(__file__).resolve().parents[2] / "test_data" / filename,
        _default_cache_dir() / filename,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    if download:
        return _download_file(filename, candidates[-1])

    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"固化数据缺失，已查找: {searched}。"
        "可传 download=True 从 GitHub raw 自动下载，或通过 data_dir / EQT_TEST_DATA_DIR 指定目录。"
    )


def _load_file(
    filename: str,
    *,
    data_dir: str | os.PathLike[str] | None = None,
    download: bool = True,
) -> list[dict]:
    """读取固化文件（只含基本类型 + tensor, 安全用 `weights_only=True`）。"""
    path = _resolve_file(filename, data_dir=data_dir, download=download)
    return torch.load(path, map_location="cpu", weights_only=True)


def _take(structures: list[dict], num: int, max_num: int, name: str) -> list[dict]:
    """校验请求数量并按序取前 `num` 个。"""
    if not 0 <= num <= max_num:
        raise ValueError(
            f"{name} 固化数量为 {max_num}, 请求 num={num} 超出范围"
        )
    return structures[:num]


def _cast(structures: list[dict], dtype: torch.dtype) -> list[dict]:
    """坐标/晶胞转换为 `dtype`（原子序数保持 int64）。"""
    cast = []
    for s in structures:
        s = dict(s)
        s["pos"] = s["pos"].to(dtype)
        s["cell"] = s["cell"].to(dtype)
        cast.append(s)
    return cast


def load_mp(
    num: int = 8,
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
    *,
    data_dir: str | os.PathLike[str] | None = None,
    download: bool = True,
) -> list[dict]:
    r"""读取 MP 固定晶体结构序列，本地缺失时可选从 GitHub raw 下载缓存。

    查找顺序：显式 `data_dir`（支持相对路径）$\to$ 环境变量 `EQT_TEST_DATA_DIR`
    $\to$ 当前目录相对路径 `test_data/` $\to$ 源码仓库根 `test_data/` $\to$
    用户缓存目录 `~/.cache/equitorch/test_data/`。

    Args:
        num (int): 返回文件中的前 num 个结构，范围为 0 到 8。
        seed (int): 数据集样例的标识参数，加载阶段按文件顺序读取。
        dtype (torch.dtype): 返回位置和晶胞的浮点精度。
        data_dir (str | os.PathLike[str] | None): 可选数据目录（支持相对路径）；
            None 时按默认顺序查找。
        download (bool): 本地缺失时是否从 GitHub raw 自动下载并缓存，默认 True。

    Returns:
        list[dict]: 每个结构包含 name、atomic_numbers (N,)、pos (N,3)、
            cell (3,3) 和 pbc (3,)，结果张量位于 CPU。

    Raises:
        FileNotFoundError: 本地样例文件缺失且 `download=False`。
        ValueError: 请求结构数超出固定序列范围或参数非法。
    """
    return _cast(
        _take(
            _load_file(_MP_FILE, data_dir=data_dir, download=download),
            num,
            _MP_MAX,
            "MP",
        ),
        dtype,
    )


def load_qm9(
    num: int = 32,
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
    *,
    data_dir: str | os.PathLike[str] | None = None,
    download: bool = True,
) -> list[dict]:
    r"""读取 QM9 固定分子结构序列，本地缺失时可选从 GitHub raw 下载缓存。

    查找顺序：显式 `data_dir`（支持相对路径）$\to$ 环境变量 `EQT_TEST_DATA_DIR`
    $\to$ 当前目录相对路径 `test_data/` $\to$ 源码仓库根 `test_data/` $\to$
    用户缓存目录 `~/.cache/equitorch/test_data/`。

    Args:
        num (int): 返回文件中的前 num 个结构，范围为 0 到 32。
        seed (int): 数据集样例的标识参数，加载阶段按文件顺序读取。
        dtype (torch.dtype): 返回位置和晶胞的浮点精度。
        data_dir (str | os.PathLike[str] | None): 可选数据目录（支持相对路径）；
            None 时按默认顺序查找。
        download (bool): 本地缺失时是否从 GitHub raw 自动下载并缓存，默认 True。

    Returns:
        list[dict]: 每个结构包含 name、atomic_numbers (N,)、pos (N,3)、
            cell (3,3) 和 pbc (3,)，结果张量位于 CPU。

    Raises:
        FileNotFoundError: 本地样例文件缺失且 `download=False`。
        ValueError: 请求结构数超出固定序列范围或参数非法。
    """
    return _cast(
        _take(
            _load_file(_QM9_FILE, data_dir=data_dir, download=download),
            num,
            _QM9_MAX,
            "QM9",
        ),
        dtype,
    )


def load_all(
    num_mp: int = 8,
    num_qm9: int = 32,
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
    *,
    data_dir: str | os.PathLike[str] | None = None,
    download: bool = True,
) -> dict[str, list[dict]]:
    r"""读取晶体与分子样例，本地缺失时可选从 GitHub raw 下载缓存。

    Args:
        num_mp (int): 晶体数，范围为 0 到 8。
        num_qm9 (int): 分子数，范围为 0 到 32。
        seed (int): 数据集样例的标识参数。
        dtype (torch.dtype): 返回位置与晶胞的浮点精度。
        data_dir (str | os.PathLike[str] | None): 可选数据目录（支持相对路径）。
        download (bool): 本地缺失时是否从 GitHub raw 自动下载并缓存，默认 True。

    Returns:
        dict[str, list[dict]]: mp 与 qm9 两个结构列表，元素字段与对应加载器相同。
    """
    return {
        "mp": load_mp(num_mp, seed=seed, dtype=dtype, data_dir=data_dir, download=download),
        "qm9": load_qm9(num_qm9, seed=seed, dtype=dtype, data_dir=data_dir, download=download),
    }
