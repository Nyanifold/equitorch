"""MACE 整网 compile 测试（equitorch/tests/test_mace_compile.py）。

覆盖（19 §6 / 04 §2）：`torch.compile(fullgraph=True, dynamic=False)`
下前向 + 反向与 eager 一致。平台：CUDA 必须；CPU (inductor) 可选不阻塞
（19 §6 平台补充）。二阶 HVP 的 compile 限制按 dev-docs/20 E2 记录。

**注意**：compile 必须在 `no_grad` 外运行（模型内部 autograd 求力，
dev-docs/20 B1/C4 教训）。
"""

from __future__ import annotations

import sys

import pytest
import torch

from equitorch.data.fixtures import load_qm9
from equitorch.convert.base.verification import compare_tensor

from equitorch.tests.utils.mace import (
    build_eqt_model,
    default_cfg,
    default_dtype,
    fixture_data,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="compile 验证为 CUDA 要求（19 §6 平台补充：CPU 可选不阻塞）",
)


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
def test_self_check_uses_original_class():
    """04 §8 自检。"""
    assert "mace.modules.blocks" in sys.modules


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_compile_forward_backward(dtype):
    """compiled 前向 + 反向与 eager 一致（CUDA）。"""
    torch.set_default_dtype(dtype)
    cfg = default_cfg(
        num_elements=4,
        num_layers=2,
        l_max=2,
        num_features=32,
        correlation=3,
        avg_num_neighbors=5.0,
    )
    with default_dtype(dtype):
        eqt = build_eqt_model(cfg)
    src = load_qm9(1)[0]
    data = fixture_data(src, cfg, dtype)
    data = {k: v.to("cuda") for k, v in data.items()}
    eqt.train().to("cuda")

    compiled = torch.compile(eqt, fullgraph=True, dynamic=False)
    # warmup（compile 生效；禁止 no_grad——模型内部 autograd）
    _ = compiled({k: v.clone() for k, v in data.items()})
    torch.cuda.synchronize()
    # 前向
    out_eager = eqt(data)
    out_compiled = compiled(data)
    torch.cuda.synchronize()
    tolerance = (
        dict(atol=1e-10, rtol=1e-8)
        if dtype == torch.float64
        else dict(atol=1e-5, rtol=1e-4)
    )
    compare_tensor(
        out_eager["total_energy"],
        out_compiled["total_energy"],
        name="compiled energy",
        representation_axes=(),
        **tolerance,
    )
    compare_tensor(
        out_eager["forces"],
        out_compiled["forces"],
        name="compiled force",
        representation_axes=(-1,),
        **tolerance,
    )

    # 反向（权重梯度）
    loss_e = out_eager["total_energy"].sum()
    loss_c = out_compiled["total_energy"].sum()
    g_eager = torch.autograd.grad(loss_e, list(eqt.parameters()), retain_graph=True)
    g_compiled = torch.autograd.grad(loss_c, list(eqt.parameters()))
    for ge, gc in zip(g_eager, g_compiled):
        compare_tensor(
            ge,
            gc,
            name="compiled parameter gradient",
            representation_axes=tuple(range(ge.ndim)),
            **tolerance,
        )


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
def test_compile_double_backward_limitation_recorded():
    """记录 torch 2.13 AOTAutograd 对 compile 下二阶的限制（dev-docs/20 E2）。

    最小函数 `torch.compile(x.pow(3).sum())` 的二阶 HVP 即失败——
    与 equitorch 实现无关；eager 二阶由 test_mace_model 全量覆盖。
    """
    x = torch.randn(4, requires_grad=True)

    def f(t):
        return t.pow(3).sum()

    v = torch.randn(4)
    eager_hvp = torch.autograd.functional.hvp(f, x, v)[1]
    compiled_f = torch.compile(f, fullgraph=True, dynamic=False)
    try:
        compiled_hvp = torch.autograd.functional.hvp(compiled_f, x, v)[1]
    except RuntimeError as exc:
        if "double backward" not in str(exc).lower():
            raise
        pytest.skip(f"torch.compile double backward 不支持（记录 E2）：{exc}")
    else:
        torch.testing.assert_close(compiled_hvp, eager_hvp)
