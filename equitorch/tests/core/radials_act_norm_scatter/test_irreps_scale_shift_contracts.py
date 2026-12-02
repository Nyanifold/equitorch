"""Flat representation normalization has fixed copy/type broadcasting.

Features/feature gradients/HVPs carry O(3)/SO(3) components. Per-copy scales,
even scalar shifts and parameter coordinates are invariant. Type ids and row
permutations transport table selection. All parameter errors retain Frobenius
axes. Extra channel storage is invalid for this explicitly flat (N,D) entry.
"""

import copy

import pytest
import torch
from torch.func import functional_call

from equitorch import Irreps
from equitorch.nn import IrrepsScaleShift
from equitorch.nn.models.nequip.convnetlayer import ConvNetLayer
from equitorch.tests.utils.harness import _joint
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.contract
@pytest.mark.parametrize("per_type", [False, True])
@pytest.mark.parametrize("shared", [False, True])
def test_declared_flat_copy_tables_compiled_joint_three_hvps(
    per_type, shared, dtype, device
):
    irreps = Irreps("2x0e+1x0o+3x1o")
    model = IrrepsScaleShift(
        shift_irreps={"feat": irreps},
        scale_irreps={"feat": irreps},
        per_type=per_type,
        type_names=["H", "O"],
        scale_shared=shared,
        shifts_trainable=True,
        scales_trainable=True,
        out_dtype=dtype,
    ).to(device)
    shift = torch.randn(model.shift_shapes["feat"], dtype=dtype, device=device) * 0.1
    scale = torch.rand(model.scale_shapes["feat"], dtype=dtype, device=device) + 1
    x = torch.randn(4, irreps.dim, dtype=dtype, device=device)
    types = torch.tensor([0, 1, 1, 0], device=device)

    def actual(value, a, b):
        return functional_call(
            model,
            {"_shift_feat": a, "_scale_feat": b},
            ({"feat": value, "atom_types": types},),
        )["feat"]

    def table(value, width):
        return (
            value.reshape(2, width)[types]
            if per_type
            else value.reshape(1, width).expand(4, -1)
        )

    def definition(value, a, b):
        shifted = torch.cat((value[:, :2] - table(a, 2), value[:, 2:]), dim=-1)
        scales = table(b, 1 if shared else 6)
        if shared:
            return shifted / scales
        expanded = torch.cat((scales[:, :3], scales[:, 3:].repeat(1, 3)), dim=-1)
        return shifted / expanded

    before = x.clone()
    _joint(
        actual,
        definition,
        (x, shift, scale),
        (-1,),
        ((-1,), tuple(range(shift.ndim)), tuple(range(scale.ndim))),
        "flat irreps normalization",
    )
    assert model.input_layouts["feat"].channels == 1
    assert not model.input_layouts["feat"].channeled
    assert torch.equal(x, before)
    values = {"feat": x.clone(), "atom_types": types}
    for clone in (copy.deepcopy(model), copy.deepcopy(model).float().to(dtype=dtype)):
        clone.load_state_dict(model.state_dict())
        _compare(
            model(dict(values))["feat"],
            clone(dict(values))["feat"],
            "normalization copy/reload",
            representation_axes=(-1,),
        )


@pytest.mark.contract
@pytest.mark.parametrize("shared", [False, True])
def test_c1_and_empty_batch_preserve_declared_storage(shared, dtype, device):
    model = IrrepsScaleShift(
        shift_irreps={"x": "1x0e"},
        scale_irreps={"x": "1x0e"},
        per_type=True,
        type_names=["H", "O"],
        scale_shared=shared,
        out_dtype=dtype,
    ).to(device)
    for rows in (0, 1, 4):
        x = torch.randn(rows, 1, dtype=dtype, device=device)
        out = model(
            {
                "x": x,
                "atom_types": torch.zeros(rows, 1, dtype=torch.long, device=device),
            }
        )["x"]
        assert out.shape == x.shape and torch.equal(out, x)
    with pytest.raises(ValueError, match="storage"):
        model(
            {
                "x": torch.randn(2, 1, 1, device=device),
                "atom_types": torch.zeros(2, dtype=torch.long, device=device),
            }
        )


@pytest.mark.contract
def test_all_fields_validate_before_output_mutation():
    model = IrrepsScaleShift(
        scale_irreps={"a": "2x0e", "b": "1x1o"}, per_type=False, scale_prefix="new_"
    )
    a = torch.randn(2, 2)
    b = torch.randn(2, 4)
    data = {"a": a, "b": b}
    before = dict(data)
    with pytest.raises(ValueError):
        model(data)
    assert data.keys() == before.keys() and data["a"] is a and data["b"] is b


@pytest.mark.contract
@pytest.mark.parametrize(
    "options",
    [
        dict(per_type=True),
        dict(per_type=True, type_names=["H", "H"]),
        dict(per_type=1),
        dict(per_type=False, scale_shared=1),
        dict(per_type=False, out_dtype=torch.long),
    ],
)
def test_invalid_constructor_metadata_is_rejected(options):
    with pytest.raises(ValueError):
        IrrepsScaleShift(scale_irreps={"x": "1x0e"}, **options)


@pytest.mark.contract
def test_conflicting_or_empty_representation_metadata_is_rejected():
    with pytest.raises(ValueError, match="agree"):
        IrrepsScaleShift(
            shift_irreps={"x": "2x0e"}, scale_irreps={"x": "1x1o"}, per_type=False
        )
    with pytest.raises(ValueError, match="nonempty"):
        IrrepsScaleShift(scale_irreps={"x": Irreps([])}, per_type=False)


@pytest.mark.contract
@pytest.mark.parametrize("shape", [(), (1, 2), (2, 1, 1)])
def test_type_storage_rejects_undeclared_axes(shape):
    model = IrrepsScaleShift(
        scale_irreps={"x": "1x0e"}, type_names=["H", "O"]
    )
    with pytest.raises(ValueError, match="storage"):
        model({"x": torch.ones(2, 1), "atom_types": torch.zeros(shape, dtype=torch.long)})


@pytest.mark.contract
@pytest.mark.parametrize("key", ["irreps_in", "irreps_out"])
def test_convolution_reserved_representation_keys_reject_before_initialization(key):
    options = {key: {"node_features": "1x0e"}, "radial_mlp_depth": 1}
    before = torch.get_rng_state()
    with pytest.raises(ValueError, match="reserved keys"):
        ConvNetLayer({"node_features": "1x0e"}, "1x0e", convolution_kwargs=options)
    assert options[key] == {"node_features": "1x0e"}
    assert torch.equal(before, torch.get_rng_state())
