"""Contracts for the first primitive-unification batch.

SO(3)/O(3) and SO(2) act on representation components only. Scalar gates,
linear weights and biases are invariant; base copies, channels, batch and
focus axes do not transform. Input gradients of invariant losses and HVPs
transform as input features; parameter gradients are invariant. Translation
acts trivially, and leading-axis permutations commute with shared maps.
"""

import pytest
import torch
from torch.func import functional_call

from equitorch import (
    ChanneledIrreps,
    Gate,
    Irreps,
    PerIrrepLinear,
    SO2Linear,
    SO2RealGate,
    SO2RealIrreps,
)
from equitorch.irreps import IrrepsLayout, TransposeIrrepsLayout
from equitorch.tests.utils.symmetry import assert_equivariant, rotate_so2
from equitorch.tests.utils import symmetry

dtype = symmetry.dtype
device = symmetry.device


@pytest.mark.parity
def test_public_layout_plan():
    plan = IrrepsLayout(ChanneledIrreps(Irreps("2x0e+3x1o"), 4))
    assert (plan.dim, plan.flat_dim, plan.num_copies, plan.channels) == (11, 44, 5, 4)
    assert [(b.start, b.stop, b.copy_start, b.copy_stop) for b in plan.blocks] == [
        (0, 2, 0, 2),
        (2, 11, 2, 5),
    ]
    assert plan.component_copies == (0, 1, 2, 3, 4, 2, 3, 4, 2, 3, 4)
    assert IrrepsLayout(plan.irreps).component_copies == plan.component_copies
    so2 = IrrepsLayout(SO2RealIrreps("2x0+3x1+1x2"), SO2RealIrreps)
    assert so2.component_copies == (0, 1, 2, 3, 4, 2, 3, 4, 5, 5)
    assert IrrepsLayout(Irreps([])).component_copies == ()
    for channels in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="positive integer"):
            IrrepsLayout(ChanneledIrreps(Irreps("1x0"), channels))
    with pytest.raises(TypeError):
        IrrepsLayout(SO2RealIrreps("1x0"))


@pytest.mark.parity
@pytest.mark.parametrize("so2", [False, True])
def test_gate_storage_is_declared_at_construction(so2, dtype, device):
    ir = SO2RealIrreps("4x0+2x1") if so2 else Irreps("4x0e+2x1o")
    cls = SO2RealGate if so2 else Gate
    # Two leading batch axes used to be misidentified as channeled storage.
    flat = cls(torch.sigmoid, ir).to(device=device, dtype=dtype)
    x = torch.randn(2, 5, ir.dim, device=device, dtype=dtype)
    g = torch.randn(2, 5, 6, device=device, dtype=dtype)
    expected = torch.stack([flat(a, b) for a, b in zip(x, g)])
    torch.testing.assert_close(flat(x, g), expected)
    explicit = cls(torch.sigmoid, ChanneledIrreps(ir, 2))
    with pytest.raises(ValueError, match="trailing shape"):
        explicit(torch.randn(2, ir.dim // 2, 2), torch.randn(2, 3, 2))
    with pytest.raises(ValueError, match="gates must have shape"):
        explicit(torch.randn(2, ir.dim, 2), torch.randn(2, 6, 1))
    with pytest.raises(ValueError, match="trailing shape"):
        explicit(torch.randn(2, ir.dim, 3), torch.randn(2, 6, 3))


@pytest.mark.parity
def test_composed_gate_rejects_odd_scalar_gates():
    from equitorch.nn.models.nequip.convnetlayer import _EquivariantGate

    with pytest.raises(ValueError, match="odd scalar gates"):
        _EquivariantGate(
            "1x0e", [torch.nn.functional.silu], "2x0o", [torch.tanh], "2x1o"
        )


@pytest.mark.parity
def test_ggnn_even_gate_with_odd_scalar_features():
    from equitorch.nn.models.ggnn.equivariant_gate import EquivariantGate

    acts = {"e": torch.nn.functional.silu, "o": torch.tanh}
    with pytest.raises(ValueError, match="odd scalar gates"):
        EquivariantGate(Irreps("2x0o+3x1o"), acts, acts)
    layer = EquivariantGate(Irreps("2x0e+2x0o+3x1o"), acts, acts)
    assert str(layer.irreps_gates) == "3x0e"
    x = torch.randn(4, layer.irreps_in.dim)
    # Sorted input: [0e features (2), 0e gates (3), 0o features (2), 1o (9)].
    expected = torch.cat(
        (
            layer.act_scalars[0](x[:, :2]),
            layer.act_scalars[1](x[:, 5:7]),
            layer.gate(x[:, 7:], layer.act_gates[0](x[:, 2:5])),
        ),
        dim=-1,
    )
    torch.testing.assert_close(layer(x), expected)
    inverted = torch.cat((x[:, :5], -x[:, 5:]), dim=-1)
    y = layer(x)
    assert_equivariant(layer(inverted), torch.cat((y[:, :2], -y[:, 2:]), dim=-1))


@pytest.mark.parity
def test_linear_independent_bias_matches_e3nn_derivatives(dtype, device):
    from e3nn import o3

    ir_in, ir_out = Irreps("3x0e+2x1o"), Irreps("2x0e+3x1o")
    ours = PerIrrepLinear(
        ir_in, ir_out, channel_normalize=True, internal_weights=False
    ).to(device=device, dtype=dtype)
    reference = o3.Linear(str(ir_in), str(ir_out), biases=True).to(
        device=device, dtype=dtype
    )
    to_ref, from_ref = TransposeIrrepsLayout(ir_in, device=device), TransposeIrrepsLayout(ir_out, device=device)
    x = torch.randn(4, ir_in.dim, device=device, dtype=dtype, requires_grad=True)
    weight = torch.randn(
        ours.weight_numel, device=device, dtype=dtype, requires_grad=True
    )
    bias = torch.tensor([0.3, -0.7], device=device, dtype=dtype, requires_grad=True)
    ref_chunks = []
    for _, ir in ir_out:
        first, last = ours.weight_offsets[str(ir)]
        ref_chunks.append(
            weight[first:last].reshape(ours.weight_shapes[str(ir)]).T.flatten()
        )
    ref_weight = torch.cat(ref_chunks)
    actual = ours(x, weight=weight, bias=bias)
    expected = from_ref.mul_ir_to_ir_mul(
        functional_call(
            reference,
            {"weight": ref_weight, "bias": bias},
            (to_ref.ir_mul_to_mul_ir(x),),
        )
    )
    assert_equivariant(actual, expected)
    direction = torch.randn_like(x)

    def derivatives(y):
        loss = y.sin().sum() + y.square().sum()
        grads = torch.autograd.grad(loss, (x, weight, bias), create_graph=True)
        second = torch.autograd.grad((grads[0] * direction).sum(), (x, weight, bias))
        return grads, second

    for actual_values, expected_values in zip(
        derivatives(actual), derivatives(expected)
    ):
        for a, b in zip(actual_values, expected_values):
            torch.testing.assert_close(
                a,
                b,
                atol=3e-5 if dtype == torch.float32 else 2e-12,
                rtol=3e-5 if dtype == torch.float32 else 2e-12,
            )


def _complex_oracle(layer, x, weights, bias):
    output, start = [], 0
    for mul_in, ir in layer.irreps_in:
        block = x[..., start : start + ir.dim * mul_in, :]
        start += ir.dim * mul_in
        mul_out = layer.irreps_out.get_mul(ir.m)
        if not mul_out:
            continue
        first, last = layer.weight_offsets[ir.m]
        matrix = weights[..., first:last].unflatten(-1, layer.weight_shapes[ir.m])
        if ir.m == 0:
            y = torch.einsum("...i,...oi->...o", block.flatten(-2), matrix) + bias
            output.append(y.unflatten(-1, (mul_out, layer.C_out)))
        else:
            z = torch.complex(
                block[..., :mul_in, :].flatten(-2), block[..., mul_in:, :].flatten(-2)
            )
            half = mul_out * layer.C_out
            real = matrix[..., :half, :]
            imag = (
                matrix[..., half:, :]
                if layer.mixing == "complex"
                else torch.zeros_like(real)
            )
            y = torch.einsum("...i,...oi->...o", z, torch.complex(real, imag))
            output.append(
                torch.cat(
                    (
                        y.real.unflatten(-1, (mul_out, layer.C_out)),
                        y.imag.unflatten(-1, (mul_out, layer.C_out)),
                    ),
                    dim=-2,
                )
            )
    return torch.cat(output, dim=-2)


@pytest.mark.parity
@pytest.mark.parametrize("mixing", ["real", "complex"])
@pytest.mark.parametrize("weight_batch", [(), (2, 1), (2, 3)])
def test_so2_rectangular_external_weights_and_focus(
    mixing, weight_batch, dtype, device
):
    ir_in, ir_out = SO2RealIrreps("2x0+3x1+1x3"), SO2RealIrreps("3x0+2x1+4x3")
    layer = SO2Linear(
        ChanneledIrreps(ir_in, 2),
        ChanneledIrreps(ir_out, 3),
        mixing=mixing,
        internal_weights=False,
    ).to(device=device, dtype=dtype)
    x = torch.randn(2, 3, ir_in.dim, 2, dtype=dtype, device=device, requires_grad=True)
    w = torch.randn(
        *weight_batch,
        layer.weight_numel,
        dtype=dtype,
        device=device,
        requires_grad=True,
    )
    b = torch.linspace(-0.8, 0.9, 9, dtype=dtype, device=device, requires_grad=True)
    actual = layer(x, weight=w, bias=b)
    expected = _complex_oracle(layer, x, w, b)
    assert_equivariant(actual.flatten(0, 1), expected.flatten(0, 1))

    def rotate(value, ir):
        return rotate_so2(value.flatten(0, 1), ir).reshape_as(value)

    assert_equivariant(
        layer(rotate(x, ir_in), weight=w, bias=b).flatten(0, 1),
        rotate(actual, ir_out).flatten(0, 1),
    )

    def derivatives(y):
        # Invariant norm loss; inputs/HVP transform covariantly.
        first = torch.autograd.grad(y.square().sum(), (x, w, b), create_graph=True)
        second = torch.autograd.grad((first[0] * tangent).sum(), (x, w, b))
        return first, second

    tangent = torch.randn_like(x)
    for a_values, b_values in zip(derivatives(actual), derivatives(expected)):
        for a, b_value in zip(a_values, b_values):
            torch.testing.assert_close(
                a,
                b_value,
                atol=4e-4 if dtype == torch.float32 else 3e-12,
                rtol=3e-5 if dtype == torch.float32 else 3e-12,
            )
    # Explicit focus weights never couple independent focus positions.
    changed = x.detach().clone()
    changed[:, 1] += 20
    torch.testing.assert_close(layer(changed, weight=w, bias=b)[:, 0], actual[:, 0])


@pytest.mark.parity
@pytest.mark.parametrize("mixing", ["real", "complex"])
def test_so2_flat_sparse_state_and_invalid_parameters(mixing):
    ir_in, ir_out = SO2RealIrreps("2x0+3x2"), SO2RealIrreps("4x0+1x2")
    layer = SO2Linear(ir_in, ir_out, mixing=mixing).double()
    x = torch.randn(2, 5, ir_in.dim, dtype=torch.float64)
    clone = SO2Linear(ir_in, ir_out, mixing=mixing).double()
    clone.load_state_dict(layer.state_dict(), strict=True)
    torch.testing.assert_close(layer(x), clone(x))
    assert layer.weight_shapes[2] == ((2 if mixing == "complex" else 1), 3)
    for kwargs in (
        {"weight": torch.zeros(layer.weight_numel - 1)},
        {"bias": torch.zeros(1)},
    ):
        with pytest.raises(ValueError, match="dimension"):
            layer(x, **kwargs)
    with pytest.raises(ValueError, match="absent"):
        SO2Linear(ir_in, SO2RealIrreps("2x1"))


@pytest.mark.parity
def test_so2_empty_output_keeps_channel_contract(dtype, device):
    layer = SO2Linear(
        ChanneledIrreps(SO2RealIrreps([]), 2),
        ChanneledIrreps(SO2RealIrreps([]), 3),
    ).to(dtype=dtype, device=device)
    x = torch.empty(4, 0, 2, dtype=dtype, device=device, requires_grad=True)
    y = layer(x)
    assert y.shape == (4, 0, 3)
    assert not list(layer.parameters())
    assert layer.weights.shape == (0,) and not layer.weights.requires_grad
    gx = torch.autograd.grad(y.sum(), x)[0]
    assert gx.shape == x.shape
    external = torch.empty(0,dtype=dtype,device=device,requires_grad=True)
    gx,gw = torch.autograd.grad(layer(x,weight=external).sum(),(x,external))
    assert gx.shape == x.shape and gw.shape == (0,)


@pytest.mark.parity
@pytest.mark.compile
@pytest.mark.parametrize(
    "kind", ["so3_gate", "so2_gate", "so3_linear", "so2_real", "so2_complex"]
)
def test_compile_latest_interfaces(kind, dtype, device):
    ir = SO2RealIrreps("2x0+3x1") if kind.startswith("so2") else Irreps("2x0e+2x1o")
    spec = ChanneledIrreps(ir, 2)
    if kind.endswith("gate"):
        layer = (SO2RealGate if kind.startswith("so2") else Gate)(torch.sigmoid, spec)
        args = (
            torch.randn(3, ir.dim, 2, requires_grad=True),
            torch.randn(3, layer.num_gates, 2, requires_grad=True),
        )
    elif kind == "so3_linear":
        layer = PerIrrepLinear(spec, spec)
        args = (torch.randn(3, ir.dim * 2, requires_grad=True),)
    else:
        layer = SO2Linear(spec, spec, mixing=kind.split("_")[1])
        args = (torch.randn(3, ir.dim, 2, requires_grad=True),)
    layer = layer.to(dtype=dtype, device=device)
    args = tuple(
        value.to(dtype=dtype, device=device).detach().requires_grad_(True)
        for value in args
    )
    compiled = torch.compile(layer, fullgraph=True)
    expected, actual = layer(*args), compiled(*args)
    torch.testing.assert_close(actual, expected)
    probe = torch.randn_like(actual)
    expected_grad = torch.autograd.grad((expected * probe).sum(), args)
    actual_grad = torch.autograd.grad((actual * probe).sum(), args)
    for a, b in zip(actual_grad, expected_grad):
        torch.testing.assert_close(a, b)
