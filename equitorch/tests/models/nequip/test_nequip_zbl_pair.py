"""Actual NequIP pair energies use shared radial/graph operations.

Positions and Cartesian cell rows rotate as vectors, type ids and normalized
distances are invariant, energies are invariant scalars. Energy gradients and
HVPs carry dual Cartesian actions. Parameter/constants use full Frobenius.
Source classes and their scripted kernel remain unchanged.
"""

import copy
import importlib

import pytest
import torch

from equitorch.nn.models.nequip import ZBL
from equitorch.tests.utils import nequip as utils, symmetry
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.model
@pytest.mark.parity
def test_public_nequip_builder_includes_zbl_after_affine(dtype, device):
    """官方整网入口的 ZBL 在类型仿射后执行，并参与坐标导数。

    将两边独立构造的读出权重置零，此时能量为类型平移加 ZBL。坐标和力为
    极向量，能量为标量。位置梯度与 HVP 按笛卡尔向量比较。
    """
    from nequip.model import NequIPGNNModel
    from nequip.utils.global_state import set_global_state
    from equitorch.nn.models.nequip import build_simple_nequip_model

    set_global_state(allow_tf32=False)
    config = dict(
        type_names=["H", "C"], num_layers=2, l_max=1, num_features=4,
        radial_mlp_depth=1, radial_mlp_width=4, r_max=3.0,
        avg_num_neighbors=2.0,
        per_type_energy_scales={"H": 2.3, "C": 0.4},
        per_type_energy_shifts={"H": 0.7, "C": -0.4},
    )
    source = NequIPGNNModel(
        seed=712, model_dtype=str(dtype).split(".")[-1], **config,
        pair_potential=dict(
            _target_="nequip.nn.pair_potential.ZBL", chemical_species=["H", "C"], units="metal",
        ),
    ).to(device)
    with utils.default_dtype(dtype):
        native = build_simple_nequip_model(
            **config, pair_potential=ZBL(["H", "C"], ["H", "C"], "metal"),
        ).to(device)
    for model in [source, native]:
        order = list(model.model.func._modules)
        assert order.index("per_type_energy_scale_shift") < order.index("pair_potential")
        assert order.index("pair_potential") < order.index("total_energy_sum")
        with torch.no_grad():
            for parameter in model.model.func.per_atom_energy_readout.parameters():
                parameter.zero_()
    pos = torch.tensor(
        [[0.1, 0.2, 0.3], [0.8, 0.1, -0.1], [1.2, 0.5, 0.3]], dtype=dtype, device=device,
        requires_grad=True,
    )
    data = dict(
        pos=pos, atom_types=torch.tensor([0, 1, 0], device=device),
        edge_index=torch.tensor([[0, 1, 1, 2, 0, 2], [1, 0, 2, 1, 2, 0]], device=device),
        batch=torch.zeros(3, dtype=torch.long, device=device),
    )
    a = source({**data, "num_atoms": torch.tensor([3], device=device)})
    b = native({**data, "ptr": torch.tensor([0, 3], device=device)})
    _compare(a["total_energy"], b["total_energy"], "public NequIP ZBL energy",
             representation_axes=(), comparison_dtype=dtype)
    _compare(a["forces"], b["forces"], "public NequIP ZBL forces", representation_axes=(-1,))
    ga = torch.autograd.grad(a["total_energy"].sum(), pos, create_graph=True, retain_graph=True)[0]
    gb = torch.autograd.grad(b["total_energy"].sum(), pos, create_graph=True, retain_graph=True)[0]
    _compare(ga, gb, "public NequIP ZBL position gradient", representation_axes=(-1,))
    direction = torch.linspace(-0.3, 0.7, pos.numel(), device=device, dtype=dtype).reshape_as(pos)
    ha = torch.autograd.grad((ga * direction).sum(), pos, retain_graph=True)[0]
    hb = torch.autograd.grad((gb * direction).sum(), pos, retain_graph=True)[0]
    _compare(ha, hb, "public NequIP ZBL HVP", second=True, representation_axes=(-1,))


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("units", ["metal", "real"])
@pytest.mark.parametrize("power", [4.5, 6.0])
def test_original_zbl_forward_input_gradients_and_three_hvps(
    units, power, dtype, device
):
    module = importlib.import_module("nequip.nn.pair_potential")
    source_keys = importlib.import_module("nequip.data").AtomicDataDict
    with utils.default_dtype(dtype):
        source = module.ZBL(
            ["carbon", "hydrogen"],
            ["C", "H"],
            units,
            power,
            irreps_in={
                source_keys.NORM_LENGTH_KEY: "0e",
                source_keys.PER_ATOM_ENERGY_KEY: "2x0e",
            },
        ).to(device)
        native = ZBL(["carbon", "hydrogen"], ["C", "H"], units, power).to(device)
    edges = torch.tensor([[0, 1, 1, 2, 0, 2], [1, 0, 2, 1, 2, 0]], device=device)
    types = torch.tensor([0, 1, 0], device=device)
    x = torch.tensor(
        [[0.1, 0.2, 0.3], [0.8, 0.1, -0.1], [1.2, 0.5, 0.3]],
        dtype=dtype,
        device=device,
        requires_grad=True,
    )
    previous = torch.tensor(
        [[0.2, -0.3], [0.5, 0.1], [-0.2, 0.4]], dtype=dtype, device=device
    )

    def evaluate(model, value):
        vector = value[edges[1]] - value[edges[0]]
        data = dict(
            pos=value,
            edge_index=edges,
            atom_types=types,
            norm_length=vector.square().sum(-1, keepdim=True).sqrt() / 2,
            atomic_energy=previous,
        )
        data[source_keys.NORM_LENGTH_KEY] = data["norm_length"]
        data[source_keys.PER_ATOM_ENERGY_KEY] = previous
        key = source_keys.PER_ATOM_ENERGY_KEY if model is source else "atomic_energy"
        return model(data)[key]

    a, b = evaluate(source, x), evaluate(native, x)
    _compare(a, b, "original NequIP ZBL", representation_axes=())
    ga = torch.autograd.grad(a.square().sum(), x, create_graph=True)[0]
    gb = torch.autograd.grad(b.square().sum(), x, create_graph=True)[0]
    _compare(ga, gb, "ZBL Cartesian gradient", representation_axes=(-1,))
    for _ in range(3):
        direction = torch.randn_like(x)
        ha = torch.autograd.grad((ga * direction).sum(), x, retain_graph=True)[0]
        hb = torch.autograd.grad((gb * direction).sum(), x, retain_graph=True)[0]
        _compare(ha, hb, "ZBL three HVP", second=True, representation_axes=(-1,))
    clone = copy.deepcopy(native)
    clone.load_state_dict(native.state_dict())
    assert torch.equal(evaluate(clone, x), b)


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("units", ["metal", "real"])
def test_original_allegro_zbl_complete_model_conversion(units, dtype, device):
    from equitorch.tests.utils import allegro as ta

    cfg = ta.default_cfg(
        type_names=["H", "C"],
        l_max=1,
        num_layers=1,
        num_scalar_features=4,
        num_tensor_features=2,
        radial_chemical_embed_dim=4,
        scalar_embed_mlp_depth=1,
        scalar_embed_mlp_width=4,
        allegro_mlp_depth=1,
        allegro_mlp_width=4,
        readout_mlp_depth=1,
        readout_mlp_width=4,
    )
    cfg["pair_potential"] = {
        "_target_": "nequip.nn.pair_potential.ZBL",
        "chemical_species": ["H", "C"],
        "units": units,
        "polynomial_cutoff_p": 4.5,
    }
    with ta.default_dtype(dtype):
        source = ta.build_reference_model(cfg).to(device)
        native = ta.build_eqt_model(cfg).to(device)
    report = ta.convert_weights(source, native)
    assert report.complete
    assert any(
        item.target.endswith("pair_potential._qqr2exesquare")
        for item in report.transforms
    )
    pos = torch.tensor(
        [[0.1, 0.2, 0.3], [0.8, 0.1, -0.1], [1.2, 0.5, 0.3]], dtype=dtype, device=device
    )
    edges = torch.tensor([[0, 1, 1, 2, 0, 2], [1, 0, 2, 1, 2, 0]], device=device)
    data = dict(
        pos=pos,
        edge_index=edges,
        atom_types=torch.tensor([0, 1, 0], device=device),
        atomic_numbers=torch.tensor([1, 6, 1], device=device),
        cell=torch.eye(3, dtype=dtype, device=device).unsqueeze(0) * 4,
        unit_shifts=torch.zeros(6, 3, dtype=dtype, device=device),
        batch=torch.zeros(3, dtype=torch.long, device=device),
        ptr=torch.tensor([0, 3], device=device),
    )
    verification = ta.verify_conversion(
        source,
        native,
        data,
        conversion=report,
        outputs={
            "total_energy": (),
            "atomic_energy": (),
            "forces": (-1,),
            "stress": (-2, -1),
            "virial": (-2, -1),
        },
    )
    assert verification.passed


@pytest.mark.model
@pytest.mark.parity
def test_zbl_wrong_cutoff_rejected_before_state_commit():
    from equitorch.convert import ConversionError
    from equitorch.convert.base.session import ConversionSession

    module = importlib.import_module("nequip.nn.pair_potential")
    source_keys = importlib.import_module("nequip.data").AtomicDataDict
    source = module.ZBL(
        ["H"], ["H"], "metal", 6, irreps_in={source_keys.NORM_LENGTH_KEY: "0e"}
    )
    native = ZBL(["H"], ["H"], "real", 4)
    before = {key: value.clone() for key, value in native.state_dict().items()}
    session = ConversionSession(source, native)
    with pytest.raises(ConversionError, match="policies differ"):
        with session.planning():
            session.common()
    for key, value in native.state_dict().items():
        assert torch.equal(value, before[key])


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("empty", [False, True])
def test_zbl_local_ghost_rows_empty_edges_and_existing_cutoff(empty, dtype, device):
    from equitorch.nn.models.nequip import AddRadialCutoffToData

    source_module = importlib.import_module("nequip.nn.pair_potential")
    sk = importlib.import_module("nequip.data").AtomicDataDict
    with utils.default_dtype(dtype):
        source = source_module.ZBL(
            ["H", "C"],
            ["H", "C"],
            "metal",
            irreps_in={sk.NORM_LENGTH_KEY: "0e", sk.PER_ATOM_ENERGY_KEY: "2x0e"},
        ).to(device)
        native = ZBL(["H", "C"], ["H", "C"], "metal").to(device)
    pos = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.2, 0.0], [0.4, 0.5, 0.2], [0.8, 0.7, 0.6]],
        dtype=dtype,
        device=device,
    )
    edge = torch.tensor([[0, 1], [2, 3]], device=device)
    if empty:
        edge = edge[:, :0]
    norm = (pos[edge[1]] - pos[edge[0]]).norm(dim=-1, keepdim=True) / 2
    previous = torch.randn(2, 2, dtype=dtype, device=device)
    data = dict(
        pos=pos,
        edge_index=edge,
        atom_types=torch.tensor([[0], [1], [1], [0]], device=device),
        norm_length=norm,
        atomic_energy=previous,
    )
    source_data = dict(data)
    source_data[sk.NORM_LENGTH_KEY] = norm
    source_data[sk.PER_ATOM_ENERGY_KEY] = previous
    a = source(source_data)[sk.PER_ATOM_ENERGY_KEY]
    b = native(dict(data))["atomic_energy"]
    assert b.shape == (2, 2)
    _compare(a, b, "ZBL local ghost domain", representation_axes=())
    sentinel = torch.full_like(norm, 0.17)
    sample = dict(data, edge_cutoff=sentinel)
    assert AddRadialCutoffToData()(sample)["edge_cutoff"] is sentinel


@pytest.mark.model
@pytest.mark.parity
def test_allegro_pair_potential_requires_current_module_interface():
    from equitorch.nn.models.allegro import FullAllegroModel

    state = torch.random.get_rng_state().clone()
    with pytest.raises(TypeError, match="constructed graph module"):
        FullAllegroModel(
            3.0, ["H"], "0e+1o", "0e+1o", pair_potential={"_target_": "ZBL"}
        )
    assert torch.equal(state, torch.random.get_rng_state())


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("kind", ["SimpleLennardJones", "LennardJones"])
def test_original_lj_declared_scalar_output_has_extra_edge_axes(kind):
    module = importlib.import_module("nequip.nn.pair_potential")
    sk = importlib.import_module("nequip.data").AtomicDataDict
    arguments = dict(lj_sigma=0.8, lj_epsilon=0.1, irreps_in={sk.NORM_LENGTH_KEY: "0e"})
    if kind == "LennardJones":
        arguments["type_names"] = ["H"]
    source = getattr(module, kind)(**arguments)
    pos = torch.tensor([[0.0, 0.0, 0.0], [0.9, 0.2, 0.0], [0.3, 0.8, 0.1]])
    edge = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    normalized = (pos[edge[1]] - pos[edge[0]]).norm(dim=-1, keepdim=True) / 2
    result = source(
        {
            sk.POSITIONS_KEY: pos,
            sk.EDGE_INDEX_KEY: edge,
            sk.ATOM_TYPE_KEY: torch.zeros(3, dtype=torch.long),
            sk.NORM_LENGTH_KEY: normalized,
        }
    )[sk.PER_ATOM_ENERGY_KEY]
    assert source.irreps_out[sk.PER_ATOM_ENERGY_KEY].dim == 1
    expected = (3, 4, 1) if kind == "SimpleLennardJones" else (3, 4, 4)
    assert result.shape == expected
