"""NequIP 构造期副本与通道声明的回归。

通道和基础副本独立，图字段采用规范扁平存储。能量及参数坐标为不变标量，
位置、力及其输入梯度按笛卡尔向量变换，Hessian 在两端按相应表示变换。
实际来源权重通过完整可执行映射比较，参数误差保留完整 Frobenius 范数。
"""

import pytest
import torch

from equitorch.irreps import ChanneledIrreps, Irreps
from equitorch.nn.models.nequip import build_simple_nequip_model
from equitorch.nn.message_passing import TensorProductMessage
from equitorch.convert.models.nequip import convert_weights, verify_conversion
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.tests.utils import nequip as utils, symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.model
@pytest.mark.parity
def test_simple_builder_passes_declared_channels():
    model = build_simple_nequip_model(
        num_layers=3, num_features=8, type_embed_num_features=5,
        type_names=["H", "O"], avg_num_neighbors=2.0, do_derivatives=False,
    )
    blocks = [getattr(model.model.func, f"layer{i}_convnet") for i in range(3)]
    assert [block.input_layout.channels for block in blocks] == [5, 8, 8]
    assert [block.output_layout.channels for block in blocks] == [8, 8, 8]
    assert [block.conv.tp_scatter.C for block in blocks] == [5, 8, 8]
    assert all(
        mu == 1 for block in blocks for mu, _ in block.input_layout.irreps
    )
    assert all(
        block.conv.linear_1.input_layout.channels == block.input_layout.channels
        for block in blocks
    )
    for block in blocks:
        message = block.conv.tp_scatter
        assert isinstance(message, TensorProductMessage)
        assert message.tensor_product.mode == "u1u"
        assert message.tensor_product.input_layouts[1].channels == 1
        assert len(message.plan.copy_paths) == message.plan.output_layout.num_copies


@pytest.mark.model
@pytest.mark.parity
def test_explicit_feature_declaration_is_required():
    cfg = utils.default_cfg(num_features=3)
    with pytest.raises(TypeError, match="ChanneledIrreps"):
        utils.build_eqt_model(cfg, feature_irreps_hidden=cfg["feature_irreps_hidden"])


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("widths", [[2, 3], [4, 4]])
def test_simple_builder_per_degree_widths(widths):
    model = build_simple_nequip_model(
        num_layers=2, l_max=1, num_features=widths,
        type_names=["H"], avg_num_neighbors=2.0, do_derivatives=False,
    )
    first = model.model.func.layer0_convnet
    assert first.output_layout.channels == 1
    assert first.feature_irreps_out.get_mul(0, 1) == widths[0]
    assert first.feature_irreps_out.get_mul(1, -1) == widths[1]


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("reverse_source_blocks", [False, True])
def test_actual_model_independent_base_copies_and_channels(
    reverse_source_blocks, dtype, device
):
    specs = [
        ChanneledIrreps(Irreps("2x0e+1x1o"), 3),
        ChanneledIrreps(Irreps("1x0e+2x1e+1x1o"), 2),
        ChanneledIrreps(Irreps("2x0e"), 4),
    ]
    cfg = utils.default_cfg(
        type_names=["H", "O"], num_features=4, num_layers=3,
        num_bessels=3, radial_mlp_width=5,
    )
    cfg["feature_irreps_hidden"] = []
    for spec in specs:
        blocks = list(spec.irreps * spec.num_channels)
        if reverse_source_blocks:
            blocks.reverse()
        cfg["feature_irreps_hidden"].append(
            "+".join(f"{mul}x{ir}" for mul, ir in blocks)
        )
    with utils.default_dtype(dtype):
        source = utils.build_reference_model(cfg).to(device)
        target = utils.build_eqt_model(cfg, feature_irreps_hidden=specs).to(device)
    blocks = [getattr(target.model.func, f"layer{i}_convnet") for i in range(3)]
    assert [block.conv.tp_scatter.C for block in blocks] == [4, 3, 2]
    assert [block.output_layout.channels for block in blocks] == [3, 2, 4]
    assert blocks[1].input_layout.irreps.get_mul(0, 1) == 2
    assert blocks[2].input_layout.irreps.get_mul(1, 1) == 2
    conversion = convert_weights(source, target)
    assert conversion.complete
    frame = dict(
        pos=torch.tensor(
            [[0.0, 0.1, -0.2], [0.8, -0.2, 0.3], [-0.1, 0.9, 0.4]],
            dtype=dtype, device=device,
        ),
        atomic_numbers=torch.tensor([1, 8, 1], device=device),
    )
    data = utils.fixture_data(frame, cfg, dtype)

    def objective(module, positions):
        inputs = dict(data, pos=positions)
        inputs.pop("edge_vectors", None)
        inputs.pop("edge_lengths", None)
        energy = module.model.func(inputs)["total_energy"]
        return energy.sum().sin() + 0.03 * energy.square().sum()

    check = parameter_gradient_check(
        conversion, source, target, variable=data["pos"],
        reference_objective=objective, target_objective=objective,
        parameter_hvp_projections=3,
    )
    with utils.default_dtype(dtype):
        verified = verify_conversion(source, target, data, parameter_check=check)
    assert verified.fully_verified
