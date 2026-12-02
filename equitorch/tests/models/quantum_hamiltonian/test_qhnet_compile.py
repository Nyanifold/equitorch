"""QHNet 预先准备图域后的完整编译前向与反向。

Hamiltonian 携带两端轨道表示，位置梯度为笛卡尔向量，参数为不变量。
这里比较相同原生模型的即时/编译执行，原始框架对照由独立整网测试覆盖。
"""

import pytest
import torch

from equitorch.core import configure_execution
from equitorch.convert.models.qhnet import from_reference, convert_atomic_data
from equitorch.tests.utils.qhnet import stable_reference
from equitorch.tests.utils.allegro import default_dtype
from equitorch.tests.utils.qhnet_model_helpers import _data, _target_inputs
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_prepared_model_inductor_forward_and_backward(dtype):
    torch.manual_seed(172)
    with default_dtype(dtype):
        source = stable_reference(
            hidden_size=2, bottle_hidden_size=2, num_gnn_layers=4, radius_embed_dim=3
        )
        target, _ = from_reference(source)
        target = target.cuda()
        configure_execution(target, policy="autograd")
        raw = _data(dtype)
        prepared = _target_inputs(
            convert_atomic_data(raw), raw["pos"], target.node_embedding.weight
        )

        def call(position):
            values = target({**prepared, "pos": position}, keep_blocks=True)
            return torch.cat(
                (
                    values["hamiltonian_diagonal_blocks"],
                    values["hamiltonian_non_diagonal_blocks"],
                ),
                0,
            )

        compiled = torch.compile(call, fullgraph=True, dynamic=False)
        x = prepared["pos"].detach().requires_grad_()
        compiled(x)
        a, b = call(x), compiled(x)
        _compare(a, b, "QHNet full compiled forward", representation_axes=(-2, -1))
        variables = (x, *[p for p in target.parameters() if p.requires_grad])
        gradients = [
            torch.autograd.grad(value.square().sum(), variables, allow_unused=True)
            for value in (a, b)
        ]
        for i, (first, second) in enumerate(zip(*gradients)):
            if first is None or second is None:
                assert first is None and second is None
                continue
            _compare(
                first,
                second,
                "QHNet full compiled gradient",
                representation_axes=(-1,) if i == 0 else tuple(range(first.ndim)),
            )
