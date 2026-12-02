"""Tests for offline data fixtures (MP 8 crystals + QM9 32 molecules).

规范依据:
- dev-docs/04-testing-spec.md §12（测试 fixtures: MP 8 + QM9 32, 固化入库）
- dev-docs/19-network-migration.md §6（分子 + 晶体双体系）
- dev-docs/00-conventions.md §3.2（键集语义: `pos` (N,3)、`cell` (3,3)
  单结构、`pbc` bool、原子序数 int64）

关键约束:
- 加载**不触网**: fixtures 模块只读 `test_data/*.pt` 固化文件。
- 可复现: 同 seed 两次加载逐位一致。
- 坐标单位 Å, 原子序数 int64。
"""

from __future__ import annotations

import io
import shutil
import socket
import urllib.request
from pathlib import Path

import pytest
import torch

import equitorch.data.fixtures as fixtures_mod
from equitorch.data import load_all, load_mp, load_qm9

STRUCTURE_KEYS = {"name", "atomic_numbers", "pos", "cell", "pbc"}


def _assert_same_structures(a: list[dict], b: list[dict]) -> None:
    """逐位比较两个结构 dict 列表（tensor 用 `torch.equal`）。"""
    assert len(a) == len(b)
    for sa, sb in zip(a, b):
        assert set(sa) == set(sb)
        for key, va in sa.items():
            vb = sb[key]
            if isinstance(va, torch.Tensor):
                assert torch.equal(va, vb)
            else:
                assert va == vb


class TestFixtures:
    # ------------------------------------------------------------------
    # 规模（04 §12）
    # ------------------------------------------------------------------

    @pytest.mark.unit
    def test_scale(self):
        """MP=8 晶体、QM9=32 分子。"""
        assert len(load_mp()) == 8
        assert len(load_qm9()) == 32

    # ------------------------------------------------------------------
    # 形状 / 语义（00 §3.2）
    # ------------------------------------------------------------------

    @pytest.mark.unit
    def test_mp_semantics(self):
        """MP: 每项含 cell + pbc 全 True, 原子序数 int64, 坐标 (N,3)。"""
        for s in load_mp():
            assert set(s) == STRUCTURE_KEYS
            assert isinstance(s["name"], str) and s["name"].startswith("mp-")
            assert s["atomic_numbers"].dtype == torch.int64
            assert s["atomic_numbers"].ndim == 1
            n = s["atomic_numbers"].shape[0]
            assert n >= 1
            assert s["pos"].shape == (n, 3)
            assert s["pos"].dtype == torch.float32
            assert torch.isfinite(s["pos"]).all()
            assert s["cell"].shape == (3, 3)
            assert s["cell"].dtype == torch.float32
            assert torch.isfinite(s["cell"]).all()
            assert s["pbc"].shape == (3,)
            assert s["pbc"].dtype == torch.bool
            assert s["pbc"].all()  # 晶体

    @pytest.mark.unit
    def test_qm9_semantics(self):
        """QM9: pbc 全 False（分子）, cell 全零, 原子序数 int64, 坐标 (N,3)。"""
        for s in load_qm9():
            assert set(s) == STRUCTURE_KEYS
            assert isinstance(s["name"], str) and s["name"].startswith("gdb_")
            assert s["atomic_numbers"].dtype == torch.int64
            assert s["atomic_numbers"].ndim == 1
            n = s["atomic_numbers"].shape[0]
            assert n >= 2
            assert s["pos"].shape == (n, 3)
            assert s["pos"].dtype == torch.float32
            assert torch.isfinite(s["pos"]).all()
            assert s["cell"].shape == (3, 3)
            assert (s["cell"] == 0).all()  # 无晶胞
            assert s["pbc"].shape == (3,)
            assert s["pbc"].dtype == torch.bool
            assert not s["pbc"].any()  # 分子

    @pytest.mark.unit
    def test_qm9_pos_in_angstrom(self):
        """QM9 坐标量纲: 分子内最小原子间距应 ≈ 键长 (≥ 0.7 Å)。

        标准 QM9 为 Å; 若为 bohr（≈1.9× 放大）最小间距将接近 2 Å 以上,
        此检验用于防止坐标单位漂移。
        """
        for s in load_qm9():
            d = torch.cdist(s["pos"], s["pos"])
            d.fill_diagonal_(float("inf"))
            assert d.min() > 0.7

    @pytest.mark.unit
    def test_mp_names_unique(self):
        """MP material_id 唯一（便于追溯）。"""
        names = [s["name"] for s in load_mp()]
        assert len(names) == len(set(names))

    # ------------------------------------------------------------------
    # 可复现（同 seed 逐位一致）
    # ------------------------------------------------------------------

    @pytest.mark.unit
    def test_reproducible_same_seed(self):
        """同 seed 两次加载逐位一致（torch.equal, 非近似比较）。"""
        _assert_same_structures(load_mp(), load_mp())
        _assert_same_structures(load_qm9(), load_qm9())

    # ------------------------------------------------------------------
    # 不触网（固化后加载只走本地文件）
    # ------------------------------------------------------------------

    @pytest.mark.unit
    def test_load_does_not_touch_network(self, monkeypatch):
        """阻塞一切 socket 连接, 加载仍成功 → 固化加载路径不触网。"""
        def _block(*args, **kwargs):
            raise RuntimeError("network access during fixture load")

        monkeypatch.setattr(socket.socket, "connect", _block)
        monkeypatch.setattr(socket, "create_connection", _block)
        assert len(load_mp()) == 8
        assert len(load_qm9()) == 32

    @pytest.mark.unit
    def test_relative_path_and_github_raw_fallback(self, monkeypatch, tmp_path):
        """支持相对路径加载；本地缺失时按 download 决定报错或从 GitHub raw 下载缓存。"""
        repo_test_data = Path(fixtures_mod.__file__).resolve().parents[2] / "test_data"
        mp_bytes = (repo_test_data / "mp8.pt").read_bytes()
        qm9_bytes = (repo_test_data / "qm9_32.pt").read_bytes()

        # 1. 相对路径 test_data/ 优先加载且不触网
        work = tmp_path / "work"
        rel_dir = work / "test_data"
        rel_dir.mkdir(parents=True)
        shutil.copy2(repo_test_data / "mp8.pt", rel_dir / "mp8.pt")
        monkeypatch.chdir(work)
        monkeypatch.delenv("EQT_TEST_DATA_DIR", raising=False)

        def _block(*args, **kwargs):
            raise RuntimeError("network should not be touched when local file exists")

        monkeypatch.setattr(urllib.request, "urlopen", _block)
        _assert_same_structures(load_mp(num=2), load_mp(num=2, data_dir="test_data"))

        # 2. 本地缺失且 download=False -> 抛 FileNotFoundError 且不触网
        empty_rel = "empty_fixtures"
        with pytest.raises(FileNotFoundError):
            load_mp(num=2, data_dir=empty_rel, download=False)

        # 3. 本地缺失且 download=True -> 从 GitHub raw 下载并缓存，二次加载不再触网
        seen_urls: list[str] = []

        class _FakeResponse(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                self.close()

        def _fake_urlopen(url, timeout=30):
            seen_urls.append(url)
            if url.endswith("/mp8.pt"):
                return _FakeResponse(mp_bytes)
            if url.endswith("/qm9_32.pt"):
                return _FakeResponse(qm9_bytes)
            raise AssertionError(f"Unexpected URL: {url}")

        monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

        # 指定相对 data_dir 缺失时直接下载到该相对目录
        mp_dl = load_mp(num=3, data_dir=empty_rel, download=True)
        assert len(mp_dl) == 3
        assert (work / empty_rel / "mp8.pt").is_file()
        assert seen_urls == [
            "https://raw.githubusercontent.com/Nyanifold/equitorch/main/test_data/mp8.pt"
        ]

        # 二次调用命中本地文件，不再触发 urlopen
        monkeypatch.setattr(urllib.request, "urlopen", _block)
        _assert_same_structures(load_mp(num=3, data_dir=empty_rel, download=True), mp_dl)

        # EQT_TEST_DATA_DIR 动态生效（支持相对路径）并下载 qm9_32.pt
        monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
        monkeypatch.setenv("EQT_TEST_DATA_DIR", "env_rel_dir")
        qm9_dl = load_qm9(num=4, download=True)
        assert len(qm9_dl) == 4
        assert (work / "env_rel_dir" / "qm9_32.pt").is_file()
        assert seen_urls[-1] == (
            "https://raw.githubusercontent.com/Nyanifold/equitorch/main/test_data/qm9_32.pt"
        )

        # 4. 模拟 pip install（无 ./test_data 且无源码根 test_data）-> 下载至用户缓存目录
        monkeypatch.delenv("EQT_TEST_DATA_DIR", raising=False)
        cache_root = tmp_path / "xdg_cache"
        monkeypatch.setenv("XDG_CACHE_HOME", str(cache_root))
        isolated = tmp_path / "isolated_cwd"
        isolated.mkdir()
        monkeypatch.chdir(isolated)
        fake_pkg_file = tmp_path / "site_packages" / "equitorch" / "data" / "fixtures.py"
        monkeypatch.setattr(fixtures_mod, "__file__", str(fake_pkg_file))
        mp_cached = load_mp(num=2, download=True)
        assert len(mp_cached) == 2
        assert (cache_root / "equitorch" / "test_data" / "mp8.pt").is_file()
        monkeypatch.setattr(urllib.request, "urlopen", _block)
        _assert_same_structures(load_mp(num=2, download=True), mp_cached)

    # ------------------------------------------------------------------
    # 数量参数与 dtype
    # ------------------------------------------------------------------

    @pytest.mark.unit
    def test_num_subset(self):
        """num 取前 num 个; 越界报 ValueError。"""
        mp_full = load_mp()
        _assert_same_structures(load_mp(num=4), mp_full[:4])
        assert load_mp(num=0) == []
        with pytest.raises(ValueError):
            load_mp(num=9)

        qm9_full = load_qm9()
        _assert_same_structures(load_qm9(num=16), qm9_full[:16])
        with pytest.raises(ValueError):
            load_qm9(num=33)
        with pytest.raises(ValueError):
            load_qm9(num=-1)

    @pytest.mark.unit
    def test_dtype_conversion(self):
        """dtype 参数作用于 pos/cell; 原子序数保持 int64。"""
        for loader, kwargs in ((load_mp, {}), (load_qm9, {})):
            s = loader(**kwargs)[0]
            assert s["pos"].dtype == torch.float32
            assert s["cell"].dtype == torch.float32

            s64 = loader(dtype=torch.float64)[0]
            assert s64["pos"].dtype == torch.float64
            assert s64["cell"].dtype == torch.float64
            assert s64["atomic_numbers"].dtype == torch.int64

    # ------------------------------------------------------------------
    # 合并加载（19 §6 双体系）
    # ------------------------------------------------------------------

    @pytest.mark.unit
    def test_load_all(self):
        data = load_all()
        assert set(data) == {"mp", "qm9"}
        assert len(data["mp"]) == 8
        assert len(data["qm9"]) == 32
        assert data["mp"][0]["pbc"].all()
        assert not data["qm9"][0]["pbc"].any()

        partial = load_all(num_mp=2, num_qm9=4)
        assert len(partial["mp"]) == 2
        assert len(partial["qm9"]) == 4

    @pytest.mark.unit
    def test_atomic_numbers_valid(self):
        """原子序数应在元素周期表范围内。"""
        for s in load_mp() + load_qm9():
            z = s["atomic_numbers"]
            assert z.min() >= 1 and z.max() <= 118
