"""原始 clean QHNet 的完整模型、参数映射与几何验收。

位置及位置梯度为笛卡尔向量，Hamiltonian 两端携带对应轨道表示。
原子序数、路径权重、类型嵌入与统计参数为不变量。原子重排通过轨道块
置换作用于矩阵。数值参数梯度及 HVP 在实际来源参数坐标下比较。
"""

from types import SimpleNamespace

import pytest
import torch

from equitorch.convert.models.qhnet import from_reference, convert_atomic_data, verify_conversion
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.tests.utils.qhnet import reference_module
from equitorch.tests.utils.qhnet import stable_reference
from equitorch.tests.utils.allegro import default_dtype
from equitorch.tests.utils import symmetry
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401

from equitorch.tests.utils.qhnet_model_helpers import (
    _data as _data,
    _target_inputs as _target_inputs,
)

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("layers,channels,bottle,radial", [(4, 2, 2, 3), (5, 3, 2, 4)])
def test_actual_complete_model_and_source_parameter_three_hvps(
    layers, channels, bottle, radial, dtype, device
):
    torch.manual_seed(172)
    with default_dtype(dtype):
        source = reference_module().QHNet(
            hidden_size=channels,
            bottle_hidden_size=bottle,
            num_gnn_layers=layers,
            radius_embed_dim=radial,
        )
        source.set("cpu")
        # 控制未训练乘法门的幅度，使两种精度都在原始模型的有限数值域验收。
        # 原始类、前向、图构建及参数自由度保持实际实现。
        with torch.no_grad():
            for module in source.modules():
                if type(module).__name__ == "NormGate":
                    module.fc[2].weight.mul_(0.2)
                    module.fc[2].bias.mul_(0.2)
        target, conversion = from_reference(source)
        target = target.to(device)
        assert conversion.complete
        assert sum(p.numel() for p in source.parameters()) == sum(
            p.numel() for p in target.parameters()
        )
        raw = _data(dtype)
        prepared = convert_atomic_data(raw, cutoff=source.max_radius)
        expected = source(SimpleNamespace(**raw), keep_blocks=True)
        actual = target(
            _target_inputs(prepared, raw["pos"], target.node_embedding.weight),
            keep_blocks=True,
        )
        for key, value in actual.items():
            _compare(
                expected[key],
                value.cpu(),
                "QHNet complete blocks",
                representation_axes=(-2, -1),
            )
        expected_full = source(SimpleNamespace(**raw))["hamiltonian"]
        actual_full = target(
            _target_inputs(prepared, raw["pos"], target.node_embedding.weight)
        )["hamiltonian"]
        _compare(
            expected_full,
            actual_full.cpu(),
            "QHNet full matrix",
            representation_axes=(-2, -1),
        )

        def scalar(output):
            values = torch.cat(
                (
                    output["hamiltonian_diagonal_blocks"],
                    output["hamiltonian_non_diagonal_blocks"],
                ),
                0,
            )
            probe = torch.linspace(
                -0.1, 0.2, values.numel(), device=values.device, dtype=values.dtype
            ).reshape_as(values)
            return ((values * probe).sum() * 0.01).sin() + values.square().sum() * 0.003

        def source_objective(module, position):
            return scalar(
                module(SimpleNamespace(**{**raw, "pos": position}), keep_blocks=True)
            )

        def target_objective(module, position):
            inputs = _target_inputs(prepared, position, module.node_embedding.weight)
            return scalar(module(inputs, keep_blocks=True)).cpu()

        check = parameter_gradient_check(
            conversion,
            source,
            target,
            variable=raw["pos"],
            reference_objective=source_objective,
            target_objective=target_objective,
            parameter_hvp_projections=3,
        )
        verified = verify_conversion(source, target, raw, parameter_check=check)
        assert verified.fully_verified


@pytest.mark.model
@pytest.mark.parity
def test_reference_graph_indices_and_variable_molecule_batch(dtype, device):
    with default_dtype(dtype):
        source = reference_module().QHNet(
            hidden_size=2, bottle_hidden_size=2, num_gnn_layers=4, radius_embed_dim=3
        )
        source.set("cpu")
        target, _ = from_reference(source)
        target = target.to(device)
        a = _data(dtype)
        raw = dict(
            pos=torch.cat(
                (a["pos"], a["pos"] + torch.tensor([3.0, 0.0, 0.0], dtype=dtype)), 0
            ),
            atoms=torch.tensor([[1], [8], [1], [1], [1], [1]]),
            batch=torch.tensor([0, 0, 0, 1, 1, 1]),
            ptr=torch.tensor([0, 3, 6]),
        )
        prepared = convert_atomic_data(raw, cutoff=source.max_radius)
        original_edges = source.build_graph(SimpleNamespace(**raw), source.max_radius)[
            1
        ]
        original_pairs = source.build_graph(SimpleNamespace(**raw), 10000)[1]
        assert torch.equal(prepared["edge_index"], original_edges.flip(0))
        assert torch.equal(prepared["pair_index"], original_pairs.flip(0))
        expected = source(SimpleNamespace(**raw), keep_blocks=True)
        actual = target(
            _target_inputs(prepared, raw["pos"], target.node_embedding.weight),
            keep_blocks=True,
        )
        for key, value in actual.items():
            _compare(
                expected[key],
                value.cpu(),
                "QHNet ragged molecule batch",
                representation_axes=(-2, -1),
            )
        assert prepared["matrix_shape"] is None
        with pytest.raises(ValueError, match="orbital counts"):
            target(_target_inputs(prepared, raw["pos"], target.node_embedding.weight))


@pytest.mark.model
@pytest.mark.parity
def test_default_network_forward_and_complete_parameter_coverage():
    torch.manual_seed(91)
    with default_dtype(torch.float32):
        source = stable_reference()
        target, report = from_reference(source)
        assert report.complete
        assert sum(p.numel() for p in source.parameters()) == sum(
            p.numel() for p in target.parameters()
        )
        raw = _data(torch.float32)
        expected = source(SimpleNamespace(**raw), keep_blocks=True)
        actual = target(convert_atomic_data(raw), keep_blocks=True)
        for key, value in actual.items():
            _compare(
                expected[key],
                value,
                "QHNet default 128 channels",
                representation_axes=(-2, -1),
            )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.cuda
def test_native_training_decreases_matrix_loss():
    torch.manual_seed(712)
    with default_dtype(torch.float32):
        source = stable_reference(
            hidden_size=3, bottle_hidden_size=2, num_gnn_layers=4, radius_embed_dim=3
        )
        raw = _data(torch.float32)
        with torch.no_grad():
            expected = source(SimpleNamespace(**raw))["hamiltonian"]
        target, _ = from_reference(source)
        target = target.to("cuda" if torch.cuda.is_available() else "cpu")
        inputs = _target_inputs(
            convert_atomic_data(raw), raw["pos"], target.node_embedding.weight
        )
        expected = expected.to(target.node_embedding.weight)
        with torch.no_grad():
            target.fc_ii["hamiltonian"].linear_2.bias.add_(0.05)
        optimizer = torch.optim.Adam(target.parameters(), lr=1e-3)
        values = []
        for _ in range(12):
            optimizer.zero_grad(set_to_none=True)
            loss = (target(inputs)["hamiltonian"] - expected).square().mean()
            assert torch.isfinite(loss)
            loss.backward()
            optimizer.step()
            values.append(float(loss.detach()))
        assert values[-1] < values[0]
