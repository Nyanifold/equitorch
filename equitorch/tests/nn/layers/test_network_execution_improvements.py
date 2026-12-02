"""网络执行精简回归。

角向特征与输入导数按SO(2)/O(3)表示变换，标量权重与参数坐标不变。
矩阵乘法次数在ATen图上核对。输入HVP与源参数映射由各框架的实际来源
回归验证，本文件检查自动路径、通道传递及额外拼接的具体退化。
"""

from collections import Counter

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from equitorch.core import FullTensorProduct, Gate, PerIrrepLinear
from equitorch.core.o2 import SO2Linear
from equitorch.irreps import ChanneledIrreps, Irreps, SO2RealIrreps, SphericalLayout
from equitorch.nn.linears import DegreeChannelLinear
from equitorch.nn.message_passing import TensorProductMessage
from equitorch.nn.models.ggnn.model_v2 import EquFlashV2
from equitorch.tests.utils.ggnn_v2_helpers import configuration


@pytest.mark.backend
@pytest.mark.parametrize("execution", ["matmul", "einsum"])
@pytest.mark.parametrize("mixing", ["complex", "real"])
def test_stacked_pair_map_uses_one_matrix_product(execution, mixing):
    layer = SO2Linear(
        ChanneledIrreps(SO2RealIrreps("2x1"), 3),
        ChanneledIrreps(SO2RealIrreps("3x1"), 4),
        matrix_execution=execution,
        mixing=mixing,
    ).double()
    assert layer.complex_execution == "stacked"
    x = torch.randn(5, 4, 3, dtype=torch.float64)
    graph = make_fx(layer)(x)
    ops = Counter(str(node.target) for node in graph.graph.nodes)
    assert sum(ops[name] for name in (
        "aten.mm.default", "aten.bmm.default", "aten.addmm.default"
    )) == 1


@pytest.mark.backend
def test_scalar_degree_linear_has_no_concatenation():
    layer = DegreeChannelLinear(
        SphericalLayout(0, 0), 3, 4, num_focus=2, bias=True, dtype=torch.float64
    )
    x = torch.randn(5, 1, 2, 3, dtype=torch.float64)
    graph = make_fx(layer)(x)
    assert all(node.target != torch.ops.aten.cat.default for node in graph.graph.nodes)


@pytest.mark.backend
def test_single_irrep_linear_has_no_concatenation():
    layer = PerIrrepLinear("3x0e", "4x0e", bias=True).double()
    x = torch.randn(5, 3, dtype=torch.float64)
    graph = make_fx(layer)(x)
    assert all(node.target != torch.ops.aten.cat.default for node in graph.graph.nodes)


@pytest.mark.backend
@pytest.mark.parametrize("conv_type", ["full", "efficient"])
@pytest.mark.parametrize("explicit_channels", [None, 1, 3])
def test_ggnn_v2_generated_channel_declaration(conv_type, explicit_channels):
    config = configuration(conv=conv_type, ff="identity")
    config.pop("irreps_manual")
    config.update(channel=3, num_convolution_layer=2)
    if explicit_channels is not None:
        config["interaction_kwargs"]["conv_kwargs"]["channels"] = explicit_channels
    model = EquFlashV2(config)
    expected = 3 if explicit_channels is None else explicit_channels
    assert all(block.conv.C == expected for block in model.interaction_blocks)
    assert all(
        isinstance(block.conv.messages, TensorProductMessage)
        for block in model.interaction_blocks
    )


@pytest.mark.backend
def test_automatic_weighted_outputs_keep_independent_copy_paths():
    message = TensorProductMessage(
        ChanneledIrreps(Irreps("2x0e+1x1o"), 3), Irreps("1x0e+1x1o"),
        output_filter=["0e", "1o"],
    )
    assert len(message.plan.copy_paths) == message.plan.output_layout.num_copies
    assert len({path.output for path in message.plan.copy_paths}) == len(
        message.plan.copy_paths
    )
    assert message.weight_numel == 3 * len(message.plan.copy_paths)
    assert message.tensor_product.mode == "u1u"
    assert not any(
        isinstance(module, (FullTensorProduct, Gate)) for module in message.modules()
    )
