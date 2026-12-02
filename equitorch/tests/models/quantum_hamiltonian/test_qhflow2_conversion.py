"""QHFlow2 当前来源、完整转换与群作用的独立进程验收。"""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch


def _run_reference(dtype, device, profile, tmp_path):
    """在独立运行时执行一个完整验收配置。"""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    root = Path(__file__).resolve().parents[4]
    environment = dict(os.environ)
    runtime = environment.get("EQT_QHFLOW2_FAIRCHEM_PATH")
    if runtime is None:
        pytest.skip(
            "Set EQT_QHFLOW2_FAIRCHEM_PATH to the isolated fairchem-core 2.6 runtime"
        )
    process = subprocess.run(
        [
            sys.executable,
            str(root / "equitorch/tests/utils/qhflow2_contract_worker.py"),
            dtype,
            device,
            profile,
        ],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    report = json.loads(process.stdout.strip().splitlines()[-1])
    (tmp_path / "metrics.json").write_text(json.dumps(report, indent=2))
    assert {
        "forward",
        "parameter_gradients",
        "input_parameter_mixed",
        "parameter_hvp",
    } <= set(report["scope"])


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("profile", ["minimal", "conditioned", "o3"])
def test_qhflow2_reference(dtype, device, profile, tmp_path):
    """双轨道输出、全部输入/参数梯度、HVP 及物理群作用。"""
    _run_reference(dtype, device, profile, tmp_path)


@pytest.mark.model
@pytest.mark.parity
def test_qhflow2_mixed_source_precision(tmp_path):
    """来源显式 FP32 径向状态与 FP64 主干独立保持精度。"""
    _run_reference("float64", "cpu", "mixed", tmp_path)


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
def test_qhflow2_native_entrypoint(request):
    """原始字典、固定图和完整 AOT 计算图保持输出与输入梯度一致。"""
    from equitorch.nn import QHFlow2
    from equitorch.convert.base.verification import compare_tensor

    previous_threads = torch.get_num_threads()
    request.addfinalizer(lambda: torch.set_num_threads(previous_threads))
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model = QHFlow2(
        hidden_size=2,
        bottle_hidden_size=1,
        num_gnn_layers=1,
        num_ham_gnn_layers=1,
    )
    data = dict(
        pos=torch.tensor(
            [[0.1, 0.2, 0.3], [0.8, -0.1, 0.3], [-0.2, 0.9, 0.4]],
            requires_grad=True,
        ),
        atomic_numbers=torch.tensor([6, 1, 8]),
        t=torch.tensor([0.1, 0.4, 0.7]),
    )
    matrix = torch.eye(14).repeat(3, 1, 1).requires_grad_()
    prepared = model.prepare(data)
    assert "matrix_index" not in prepared and "matrix_shape" not in prepared
    torch.manual_seed(711)
    raw = model(data, matrix)
    torch.manual_seed(711)
    eager = model(prepared, matrix)
    compiled = torch.compile(model, backend="aot_eager", fullgraph=True)
    torch.manual_seed(711)
    actual = compiled(prepared, matrix)
    keys = ("hamiltonian_diagonal_blocks", "hamiltonian_non_diagonal_blocks")
    for key in keys:
        for expected in (raw[key], eager[key]):
            compare_tensor(
                expected,
                actual[key],
                representation_axes=(-2, -1),
                atol=2e-6,
                rtol=2e-5,
            )
    gradients = []
    for output in (eager, actual):
        loss = sum(output[key].square().sum() for key in keys)
        gradients.append(torch.autograd.grad(loss, (data["pos"], matrix)))
    for index, axes in ((0, (-1,)), (1, (-2, -1))):
        compare_tensor(
            gradients[0][index],
            gradients[1][index],
            representation_axes=axes,
            atol=2e-6,
            rtol=2e-5,
        )


@pytest.mark.model
@pytest.mark.parity
def test_qhflow2_upcast_reference(tmp_path):
    """FP32 构造再升到 FP64 时保留实际 Gaussian 和 CG 常量。"""
    _run_reference("float64", "cpu", "upcast", tmp_path)
