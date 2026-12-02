"""Actual MACE Gates use shared source ordering and invariant gate kernels.

Scalars and gates are O(3) even invariants. Vectors carry the polar l=1
representation, independently for each copy. Source mul_ir and native ir_mul
storage are related by literal copy/component transposes. Invariant losses
give covariant input gradients and HVPs. Empty representations and scalar-only
operators are explicit boundary cases.
"""

import copy

import pytest
import torch
from torch.nn import functional as F

from equitorch.nn.models.mace import GatedEquivariantBlock
from equitorch.core import Gate
from equitorch import Irreps
from equitorch.nn.readouts.scaling import ScalarScaleShift
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils.mace import RefGatedEquivariantBlock, default_dtype
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.model
@pytest.mark.parametrize(
    "profile",
    ["first_scalar_none", "first_gate_none", "repeated_vectors", "scalar_only"],
)
def test_actual_source_gate_order_activation_and_three_hvps(profile, dtype, device):
    scalar_blocks = "1x0e+2x0e" if profile == "first_scalar_none" else "3x0e"
    scalar_acts = [None, torch.tanh] if profile == "first_scalar_none" else [F.silu]
    gates = "1x0e+2x0e" if profile == "first_gate_none" else "3x0e"
    gate_acts = (
        [None, torch.sigmoid] if profile == "first_gate_none" else [torch.sigmoid]
    )
    vectors = "2x1o+1x1o" if profile == "repeated_vectors" else "3x1o"
    if profile == "scalar_only":
        gates, gate_acts, vectors = "", [], ""
    args = (scalar_blocks, scalar_acts, gates, gate_acts, vectors)
    with default_dtype(dtype):
        source = RefGatedEquivariantBlock(*args, layout="mul_ir").to(device)
        model = GatedEquivariantBlock(*args).to(device)
    assert all(isinstance(gate, Gate) for gate in model.gates)
    assert source.irreps_in.dim == model.irreps_in.dim
    torch.manual_seed(134)
    x = torch.randn(
        4, model.irreps_in.dim, dtype=dtype, device=device, requires_grad=True
    )

    def reference(value):
        if profile == "scalar_only":
            return source(value)
        gate, scalar, vector = value.split((3, 3, 9), dim=-1)
        raw = torch.cat(
            (scalar, gate, vector.unflatten(-1, (3, 3)).transpose(-2, -1).flatten(-2)),
            -1,
        )
        result = source(raw)
        return torch.cat(
            (
                result[..., :3],
                result[..., 3:].unflatten(-1, (3, 3)).transpose(-2, -1).flatten(-2),
            ),
            -1,
        )

    expected, actual = reference(x), model(x)
    _compare(expected, actual, "actual MACE shared gate", representation_axes=(-1,))
    gradients = [
        torch.autograd.grad(value.sin().sum(), x, create_graph=True)[0]
        for value in (expected, actual)
    ]
    _compare(*gradients, "actual MACE shared gate gradient", representation_axes=(-1,))
    for _ in range(3):
        direction = torch.randn_like(x)
        hvps = [
            torch.autograd.grad((g * direction).sum(), x, retain_graph=True)[0]
            for g in gradients
        ]
        _compare(
            *hvps, "actual MACE shared gate HVP", second=True, representation_axes=(-1,)
        )
    clone = copy.deepcopy(model)
    clone.load_state_dict(model.state_dict())
    assert torch.equal(clone(x), actual)
    assert not any("index" in name or "gates." in name for name in model.state_dict())
    assert model(x[:0]).shape == actual[:0].shape
    if profile != "scalar_only":
        for improper in (False, True):
            moved = symmetry.rotate_features(x, model.irreps_in, improper=improper)
            expected_action = symmetry.rotate_features(
                actual, model.irreps_out, improper=improper
            )
            _compare(
                model(moved),
                expected_action,
                "MACE shared gate O3",
                representation_axes=(-1,),
            )


@pytest.mark.model
def test_gate_requires_scalar_copy_count_and_even_gate_parity():
    with pytest.raises(ValueError, match="Gate count"):
        GatedEquivariantBlock("2x0e", [F.silu], "1x0e", [torch.sigmoid], "2x1o")
    with pytest.raises(ValueError, match="even O"):
        GatedEquivariantBlock("2x0e", [F.silu], "2x0o", [torch.sigmoid], "2x1o")


@pytest.mark.model
def test_framework_scalar_layouts_reject_extra_coefficients():
    from equitorch.nn.models.nequip.convnetlayer import _EquivariantGate, _NormActivation
    from equitorch.nn.models.ggnn import EquivariantGate

    spec, empty = Irreps("3x0e"), Irreps([])
    modules = [
        _EquivariantGate(spec, [F.silu], empty, [], empty),
        _NormActivation(spec, F.silu),
        EquivariantGate(
            spec, {"e": F.silu, "o": torch.tanh}, {"e": torch.sigmoid, "o": torch.tanh}
        ),
        GatedEquivariantBlock(spec, [F.silu], empty, [], empty),
    ]
    for module in modules:
        assert module(torch.randn(3, 3)).shape == (3, 3)
        with pytest.raises(ValueError, match="trailing shape"):
            module(torch.randn(3, 4))


@pytest.mark.model
def test_nequip_rejects_non_scalar_activation_and_mismatched_gate_count():
    from equitorch.nn.models.nequip.convnetlayer import _EquivariantGate

    with pytest.raises(ValueError, match="l=0"):
        _EquivariantGate("1x1o", [F.silu], Irreps([]), [], Irreps([]))
    with pytest.raises(ValueError, match="Gate count"):
        _EquivariantGate("1x0e", [F.silu], "1x0e", [torch.sigmoid], "2x1o")


@pytest.mark.model
def test_empty_gate_preserves_actual_source_empty_tensor():
    source = RefGatedEquivariantBlock("", [], "", [], "")
    model = GatedEquivariantBlock("", [], "", [], "")
    value = torch.empty(3, 0)
    assert torch.equal(source(value), model(value))
    assert model(value).shape == (3, 0)


@pytest.mark.model
def test_scalar_only_preserves_source_unused_gate_parameter(dtype, device):
    with default_dtype(dtype):
        source = RefGatedEquivariantBlock(
            "3x0e",
            [ScalarScaleShift(scale=0.25, scale_trainable=True)],
            "",
            [ScalarScaleShift(scale=0.25, scale_trainable=True)],
            "",
        ).to(device)
        model = GatedEquivariantBlock(
            "3x0e",
            [ScalarScaleShift(scale=0.25, scale_trainable=True)],
            "",
            [ScalarScaleShift(scale=0.25, scale_trainable=True)],
            "",
        ).to(device)
    x = torch.randn(4, 3, dtype=dtype, device=device, requires_grad=True)
    a, b = source(x), model(x)
    _compare(a, b, "parameterized scalar gate", representation_axes=(-1,))
    ga = torch.autograd.grad(
        a.square().sum(), (x, *source.parameters()), allow_unused=True
    )
    gb = torch.autograd.grad(
        b.square().sum(), (x, *model.parameters()), allow_unused=True
    )
    assert ga[-1] is gb[-1] is None
    for left, right in zip(ga[:-1], gb[:-1]):
        _compare(
            left.flatten(),
            right.flatten(),
            "parameterized gate gradient",
            representation_axes=(-1,),
        )


@pytest.mark.model
@pytest.mark.compile
def test_shared_gate_fullgraph_joint_input_hvp(dtype, device):
    torch._dynamo.reset()
    with default_dtype(dtype):
        model = GatedEquivariantBlock(
            "3x0e", [F.silu], "3x0e", [torch.sigmoid], "2x1o+1x1o"
        ).to(device)
    x = torch.randn(4, model.irreps_in.dim, dtype=dtype, device=device)
    direction = torch.randn_like(x)

    def bundle(value, tangent):
        return torch.func.jvp(
            torch.func.grad(lambda argument: model(argument).square().sum()),
            (value,),
            (tangent,),
        )

    eager = bundle(x, direction)
    compiled = torch.compile(bundle, fullgraph=True)(x, direction)
    for a, b in zip(eager, compiled):
        _compare(
            a,
            b,
            "compiled shared MACE gate HVP",
            second=True,
            representation_axes=(-1,),
        )


@pytest.mark.model
def test_actual_source_mixed_parity_scalar_declarations_conflict():
    with default_dtype(torch.float64):
        source = RefGatedEquivariantBlock(
            "1x0e+1x0o",
            [F.silu, torch.tanh],
            "1x0e",
            [torch.sigmoid],
            "1x1o",
            layout="mul_ir",
        )
    value = torch.linspace(0.1, 1.2, source.irreps_in.dim, dtype=torch.float64).repeat(
        3, 1
    )
    inversion = -torch.eye(3, dtype=torch.float64)
    input_action = source.irreps_in.D_from_matrix(inversion)
    output_action = source.irreps_out.D_from_matrix(inversion)
    actual = source(value @ input_action.T)
    declared = source(value) @ output_action.T
    assert torch.linalg.vector_norm(actual - declared, dim=-1).min() > 0.1
