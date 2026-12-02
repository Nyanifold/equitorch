"""固定原始eSEN的独立公共入口回归。

坐标、晶胞行为SO(3)向量，能量不变，力为向量，应力为二阶张量。
物理输出采用二范数/Frobenius比较，梯度目标为不变平方范数。
"""

import copy
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
# 同目录fairchem.py是既有测试工具，不能遮蔽来源的namespace package。
sys.path = [
    entry for entry in sys.path if Path(entry or ".").resolve() != Path(__file__).parent
]
sys.path.insert(0, str(ROOT / "references/fairchem1/src"))
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402
from fairchem.core.models.esen.esen import eSEN_Backbone  # noqa: E402, F401
from fairchem.core.models.esen.nn.rank2 import Rank2SymmetricTensorHead  # noqa: E402,F401
from torch_geometric.data import Data  # noqa: E402
from fairchem.core.models.base import HydraModel  # noqa: E402
from equitorch.convert.models.esen import (  # noqa: E402
    from_reference,
    convert_weights,
    convert_atomic_data,
    convert_output,
    verify_conversion,
)
from equitorch.convert.base.report import ConversionError  # noqa: E402
from equitorch.convert.base.verification import compare_tensor  # noqa: E402
from equitorch.nn.models.esen import ESENBackbone, ESENModel  # noqa: E402

torch.set_num_threads(1)
dtype, device = getattr(torch, sys.argv[1]), sys.argv[2]
execution = sys.argv[3] if len(sys.argv) > 3 else "spectral"
torch.set_default_dtype(dtype)


def source(norm="rms_norm_sh", mode="gradient", flat=False, head_overrides=None):
    torch.manual_seed(712)
    config = dict(
        model="esen_backbone",
        max_num_elements=10,
        sphere_channels=3,
        hidden_channels=4,
        lmax=2,
        mmax=1,
        edge_channels=3,
        num_distance_basis=4,
        num_layers=1,
        grid_resolution=12,
        norm_type=norm,
        act_type="s2" if execution == "grid" else "gate",
        mlp_type=execution,
        use_envelope=True,
        regress_stress=mode == "gradient",
        otf_graph=False,
    )
    heads = {"efs": {"module": "esen_mlp_efs_head"}}
    if mode != "gradient":
        heads = {"e": {"module": "esen_mlp_energy_head", "reduce": "mean"}}
        if mode == "direct":
            heads["f"] = {"module": "esen_linear_force_head"}
    if head_overrides is not None:
        heads = head_overrides
    return HydraModel(backbone=config, heads=heads, pass_through_head_outputs=flat).to(
        device=device, dtype=dtype
    )


def flatten(output):
    return {key: value for head in output.values() for key, value in head.items()}


def data():
    return dict(
        pos=torch.tensor(
            [[0.1, 0.2, 0.3], [0.8, -0.1, 0.4], [-0.2, 0.8, -0.3]],
            device=device,
            requires_grad=True,
        ),
        atomic_numbers=torch.tensor([1, 6, 8], device=device),
        atomic_numbers_full=torch.tensor([1, 6, 8], device=device),
        batch=torch.zeros(3, dtype=torch.long, device=device),
        batch_full=torch.zeros(3, dtype=torch.long, device=device),
        natoms=torch.tensor([3], device=device),
        nedges=torch.tensor([6], device=device),
        edge_index=torch.tensor(
            [[0, 1, 1, 2, 0, 2], [1, 0, 2, 1, 2, 0]], device=device
        ),
        cell=torch.eye(3, device=device).unsqueeze(0) * 2.8,
        cell_offsets=torch.tensor(
            [[1, 0, 0], [-1, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
            device=device,
        ),
    )


budget = (
    dict(atol=1e-9, rtol=1e-7) if dtype == torch.float64 else dict(atol=1e-4, rtol=1e-3)
)
for norm in ["layer_norm", "layer_norm_sh", "rms_norm_sh"]:
    for mode in ["energy", "direct", "gradient"]:
        original = source(norm, mode)
        original.backbone.sphere_embedding.weight.requires_grad_(False)
        target, report = from_reference(original)
        assert (
            report.complete
            and not target.backbone.sphere_embedding.weight.requires_grad
        )
        inputs = data()
        torch.manual_seed(172)
        a = flatten(original(dict(inputs)))
        torch.manual_seed(172)
        b = flatten(convert_output(target(convert_atomic_data(inputs)), target))
        assert a.keys() == b.keys()
        for key in a:
            compare_tensor(
                a[key],
                b[key],
                representation_axes=() if key == "energy" else (-1,),
                name=key,
                **budget,
            )
        restored = copy.deepcopy(target)
        restored.load_state_dict(target.state_dict())
        fresh = ESENModel(
            ESENBackbone(**target.backbone.config), target.mode, target.reduce
        ).to(device)
        fresh.load_state_dict(target.state_dict())
        torch.manual_seed(172)
        expected = target(convert_atomic_data(data()))
        torch.manual_seed(172)
        actual = fresh(convert_atomic_data(data()))
        for key in expected:
            compare_tensor(
                expected[key],
                actual[key],
                representation_axes=()
                if key == "total_energy"
                else (1,)
                if key == "node_embedding"
                else (-1,),
                name=f"checkpoint {key}",
                **budget,
            )
        if mode != "gradient":
            with torch.no_grad():
                assert not target(convert_atomic_data(inputs))[
                    "total_energy"
                ].requires_grad

for mutation in ["activation", "envelope", "angular", "embedding", "radial_norm"]:
    original = source()
    target, _ = from_reference(original)
    before = {name: value.clone() for name, value in target.state_dict().items()}
    if mutation == "activation":
        original.output_heads["efs"].energy_block[1] = torch.nn.Tanh()
    elif mutation == "envelope":
        original.backbone.blocks[0].edge_wise.envelope.a = -22.0
    elif mutation == "angular":
        original.backbone.Jd_2.mul_(0.9)
    elif mutation == "embedding":
        original.backbone.sphere_embedding.scale_grad_by_freq = True
    else:
        original.backbone.blocks[0].edge_wise.so2_conv_1.rad_func.net[1].eps = 0.01
    try:
        convert_weights(original, target)
    except ConversionError:
        assert all(
            torch.equal(value, target.state_dict()[name])
            for name, value in before.items()
        )
    else:
        raise AssertionError("Unsupported semantic mutation accepted")

original = source(mode="energy", flat=True)
target, report = from_reference(original)
checked = verify_conversion(original, target, data(), conversion=report)
assert checked.fully_verified
print(
    "public conversion, schema, frozen state, checkpoints, rejection atomicity and verifier passed"
)


for combination in ["force_only", "multi_energy", "gradient_rank"]:
    if combination == "force_only":
        heads = {"f": {"module": "esen_linear_force_head"}}
    elif combination == "multi_energy":
        heads = {
            "mean": {"module": "esen_mlp_energy_head", "reduce": "mean"},
            "sum": {"module": "esen_mlp_energy_head"},
        }
    else:
        heads = {
            "efs": {"module": "esen_mlp_efs_head"},
            "rank": {"module": "esen_rank2_head", "decompose": True},
        }
    original = source(
        mode="gradient" if combination == "gradient_rank" else "energy",
        head_overrides=heads,
    )
    target, report = from_reference(original)
    calls = []
    handle = target.backbone.register_forward_hook(lambda *args: calls.append(1))
    torch.manual_seed(172)
    expected = flatten(original(Data(**data())))
    torch.manual_seed(172)
    actual = flatten(target(convert_atomic_data(data())))
    handle.remove()
    assert len(calls) == 1
    assert expected.keys() == actual.keys()
    for key in expected:
        compare_tensor(
            expected[key],
            actual[key],
            representation_axes=() if key == "energy" else (-1,),
            name="independent head " + key,
            **budget,
        )
    checked = verify_conversion(original, target, data(), conversion=report)
    assert checked.fully_verified
print(
    "independent head conversion, one backbone evaluation and full derivatives passed"
)


original = source().eval()
original.output_heads["efs"].train()
target, report = from_reference(original)
assert not target.training and not target.backbone.training
assert target.output_heads["efs"].training
for module, native in [(original, False), (target, True)]:
    output = module(convert_atomic_data(data()) if native else Data(**data()))
    assert output["efs"]["forces"].requires_grad

original = source(
    mode="energy",
    flat=True,
    head_overrides={
        "a": {"module": "esen_mlp_energy_head"},
        "b": {"module": "esen_mlp_energy_head", "reduce": "mean"},
    },
)
original.output_heads = torch.nn.ModuleDict(
    reversed(list(original.output_heads.items()))
)
target, report = from_reference(original)
assert tuple(target.output_heads) == ("b", "a")
torch.manual_seed(172)
a = original(Data(**data()))
torch.manual_seed(172)
b = target(convert_atomic_data(data()))
compare_tensor(a["energy"], b["energy"], name="actual head overwrite order", **budget)
before = {name: value.clone() for name, value in target.state_dict().items()}
target.output_heads = torch.nn.ModuleDict(reversed(list(target.output_heads.items())))
try:
    convert_weights(original, target)
except ConversionError:
    assert all(
        torch.equal(value, target.state_dict()[name]) for name, value in before.items()
    )
else:
    raise AssertionError("Changed head execution order accepted")
print("independent train/eval state, actual head order and atomic rejection passed")
