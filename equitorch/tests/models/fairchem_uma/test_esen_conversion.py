"""独立进程验证固定fairchem1来源，避免与UMA来源模块缓存混用。"""

from pathlib import Path
import subprocess
import sys

import pytest
import torch


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.subprocess
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("execution", ["spectral", "grid"])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA unavailable"
            ),
        ),
    ],
)
def test_original_esen_public_conversion_contracts(dtype, device, execution):
    """检查两种前馈与激活配置的 E 标量、F 向量、应力及转换状态。"""
    script = Path(__file__).resolve().parents[2] / "utils/esen_contract_worker.py"
    result = subprocess.run(
        [sys.executable, str(script), dtype, device, execution],
        cwd=Path(__file__).resolve().parents[4],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("model_dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("default_dtype", [torch.float32, torch.float64])
def test_rank2_output_uses_model_dtype(model_dtype, default_dtype):
    """重建、标量及四极矩使用模型精度，全局默认精度在前向时独立变化。"""
    from equitorch.nn.models.esen import ESENBackbone, ESENRank2Head

    previous = torch.get_default_dtype()
    rng_state = torch.random.get_rng_state()
    try:
        torch.set_default_dtype(model_dtype)
        backbone = ESENBackbone(
            sphere_channels=3,
            hidden_channels=4,
            edge_channels=3,
            num_distance_basis=4,
            num_layers=1,
            act_type="gate",
            mlp_type="spectral",
        )
        head = ESENRank2Head(backbone, decompose=True)
        torch.set_default_dtype(default_dtype)
        embedding = {
            "node_embedding": torch.randn(3, 9, 3, dtype=model_dtype),
            "edge_index": torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]]),
            "edge_distance_vec": torch.tensor(
                [
                    [0.8, 0.2, 0.3],
                    [-0.8, -0.2, -0.3],
                    [0.1, 0.6, -0.2],
                    [-0.1, -0.6, 0.2],
                ],
                dtype=model_dtype,
            ),
        }
        data = {"batch": torch.zeros(3, dtype=torch.long), "natoms": torch.tensor([3])}
        output = head(data, embedding)
        assert all(value.dtype == model_dtype for value in output.values())
        gradients = torch.autograd.grad(
            sum(value.square().mean() for value in output.values()), head.parameters()
        )
        assert all(
            value.dtype == model_dtype and torch.isfinite(value).all()
            for value in gradients
        )
    finally:
        torch.set_default_dtype(previous)
        torch.random.set_rng_state(rng_state)


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_esen_s2_grid_cuda_fullgraph_forward_backward(dtype):
    """能量为标量、位置梯度为向量，参数梯度为不变量。"""
    from equitorch.nn.models.esen import ESENBackbone, ESENModel
    from equitorch.convert.base.verification import compare_tensor

    torch.manual_seed(1009)
    backbone = ESENBackbone(
        max_num_elements=10,
        sphere_channels=3,
        hidden_channels=4,
        edge_channels=3,
        num_distance_basis=4,
        num_layers=1,
        lmax=2,
        mmax=1,
        grid_resolution=12,
        act_type="s2",
        mlp_type="grid",
        direct_forces=False,
        regress_forces=False,
        use_envelope=True,
    )
    model = ESENModel(backbone, mode="energy").to(device="cuda", dtype=dtype)
    data = dict(
        pos=torch.tensor(
            [[0.1, 0.2, 0.3], [0.8, -0.1, 0.4], [-0.2, 0.8, -0.3]],
            device="cuda",
            dtype=dtype,
            requires_grad=True,
        ),
        atomic_numbers=torch.tensor([1, 6, 8], device="cuda"),
        batch=torch.zeros(3, device="cuda", dtype=torch.long),
        natoms=torch.tensor([3], device="cuda"),
        edge_index=torch.tensor(
            [[0, 1, 1, 2, 0, 2], [1, 0, 2, 1, 2, 0]], device="cuda"
        ),
    )
    # 为即时和编译执行匹配同一份随机坐标架，隔离有限网格对 roll 的数值依赖。
    with torch._inductor.config.patch(fallback_random=True):
        compiled = torch.compile(model, fullgraph=True, dynamic=False)
        torch.manual_seed(1021)
        expected = model(data)["total_energy"]
        torch.manual_seed(1021)
        actual = compiled(data)["total_energy"]
    budget = (
        dict(atol=1e-10, rtol=1e-8)
        if dtype == torch.float64
        else dict(atol=1e-5, rtol=1e-4)
    )
    compare_tensor(
        expected,
        actual,
        representation_axes=(),
        name="eSEN compiled grid energy",
        **budget,
    )
    variables = (data["pos"], *model.parameters())
    gradients = [
        torch.autograd.grad(value.square().mean(), variables, allow_unused=True)
        for value in (expected, actual)
    ]
    for i, (first, second) in enumerate(zip(*gradients)):
        if first is None or second is None:
            assert first is None and second is None
        else:
            compare_tensor(
                first,
                second,
                representation_axes=(-1,) if i == 0 else (),
                name="eSEN compiled grid gradient",
                **budget,
            )
