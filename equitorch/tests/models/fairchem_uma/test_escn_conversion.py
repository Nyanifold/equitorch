"""eSCN 前向与来源坐标回归。能量不变，力及位置梯度按笛卡尔向量作用。"""

import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.subprocess
@pytest.mark.parametrize(
    "dtype,device,profile",
    [
        ("float32", "cpu", "single"),
        ("float64", "cpu", "multi"),
        ("float32", "cpu", "high"),
        ("float64", "cpu", "pbc"),
        ("float32", "cpu", "pbc_otf"),
        ("float32", "cpu", "sigmoid"),
        ("float32", "cpu", "linearsigmoid"),
        ("float64", "cpu", "silu"),
        ("float64", "cpu", "energy_only"),
        ("float64", "cpu", "hydra"),
        ("float32", "cpu", "hydra_flat"),
        ("float32", "cpu", "compile"),
        ("float64", "cpu", "checkpoint_frozen"),
        ("float32", "cuda", "multi"),
        ("float64", "cuda", "pbc"),
    ],
)
def test_fairchem1_escn_end_to_end(dtype, device, profile, record_property):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    worker = Path(__file__).resolve().parents[2] / "utils" / "escn_contract_worker.py"
    result = subprocess.run(
        [sys.executable, str(worker), dtype, device, profile],
        cwd=Path(__file__).resolve().parents[4],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    summary = json.loads(result.stdout.strip().splitlines()[-1])
    assert {
        "forward",
        "input_gradients",
        "input_hvp",
        "parameter_gradients",
        "input_parameter_mixed",
        "parameter_hvp",
    } <= set(summary["scope"])
    record_property("max_errors", json.dumps(summary["max_errors"]))
