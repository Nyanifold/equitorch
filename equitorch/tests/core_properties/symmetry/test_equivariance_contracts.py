"""Parameter-branch symmetry contracts, using nontrivial representations.

Unless explicitly named a boundary test, N>=4, C>=2 and l_max/m_max>=2.
Features transform on the representation axis; channels, species and gates
are invariant. External path weights are scalars and remain fixed under the
group. Normalization uses a common rotation for the whole batch. Tests of
gradients/Hessians use an invariant scalar loss, not sum of vector components.

Shape/roundtrip/reference tests elsewhere do not replace these two paths.
"""

from equitorch.irreps import ChanneledIrreps, SO2RealIrreps
from itertools import product

import pytest
import torch
from torch import nn

from equitorch.irreps import Irreps
from equitorch.core.activations import Gate
from equitorch.core.linears import PerIrrepLinear, PerIrrepsBilinear
from equitorch.core.normalization import EquivariantNorm
from equitorch.core.o2.gate import SO2RealGate
from equitorch.core.o2.linear import SO2Linear
from equitorch.core.o2.norm import SO2RealNorm
from equitorch.core.symmetric_contraction import SymmetricContraction
from equitorch.core.tensor_dot import TensorDot, TensorNorm
from equitorch.core.tensor_product import FullTensorProduct, TensorProduct
from equitorch.tests.utils.symmetry import (
    assert_equivariant,
    device as device,
    dtype as dtype,
    irreps as irreps,
    rotate_features,
    rotate_so2,
)


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(7129)


def _actions(irreps):
    return [
        (improper, element)
        for element in range(3)
        for improper in ((False, True) if irreps.has_parity else (False,))
    ]


def _activation(name):
    return {"identity": None, "sigmoid": torch.sigmoid, "module": nn.SiLU()}[name]


NORM_CASES = [
    (kind, center)
    for kind in ["layer_rms", "layer", "batch_rms", "batch"]
    for center in (False, True)
    if not (kind.endswith("_rms") and center)
]


@pytest.mark.equivariance
@pytest.mark.parametrize("kind,center", NORM_CASES)
@pytest.mark.parametrize("aggregation", ["per_irrep", "avg_blocks", "global"])
@pytest.mark.parametrize("affine_mode", ["none", "internal", "external"])
@pytest.mark.parametrize("layout", ["flat", "channeled"])
def test_normalization_parameters(
    irreps, dtype, device, kind, aggregation, center, affine_mode, layout
):
    """Every normalization branch must commute with rotations/reflections."""
    channels = 3
    spec = ChanneledIrreps(irreps, channels) if layout == "channeled" else irreps
    layer = EquivariantNorm(
        spec,
        kind=kind,
        aggregation=aggregation,
        center=center,
        affine=affine_mode == "internal",
    ).to(device=device, dtype=dtype)
    with torch.no_grad():
        for name, parameter in layer.named_parameters():
            parameter.uniform_(0.3, 1.3)  # Nonzero bias exposes parity errors.
    x = torch.randn(5, irreps.dim, channels, dtype=dtype, device=device)
    kwargs = {}
    if affine_mode == "external":
        kwargs = {
            "scale": torch.rand(
                len(irreps), layer.num_channels, dtype=dtype, device=device
            )
            + 0.3,
        }
        if center:
            kwargs["bias"] = torch.linspace(
                0.2, 0.6, layer.num_channels, dtype=dtype, device=device
            ).reshape(layer.bias_shape)
    # Flat storage folds channels into true multiplicities, not C=1 evidence.
    if layout == "flat":
        expanded = Irreps([(mul * channels, ir) for mul, ir in irreps])
        layer = EquivariantNorm(
            expanded,
            kind=kind,
            aggregation=aggregation,
            center=center,
            affine=affine_mode == "internal",
        ).to(device=device, dtype=dtype)
        with torch.no_grad():
            for parameter in layer.parameters():
                parameter.uniform_(0.3, 1.3)
        if affine_mode == "external":
            kwargs = {
                "scale": torch.rand(len(expanded), 1, dtype=dtype, device=device) + 0.3,
            }
            if center:
                kwargs["bias"] = torch.tensor([0.4], dtype=dtype, device=device).reshape(
                    layer.bias_shape
                )
        else:
            kwargs = {}

    def call(value):
        z = value.reshape(value.shape[0], -1) if layout == "flat" else value
        return layer(z, **kwargs).reshape_as(value)

    y = call(x)
    assert torch.linalg.vector_norm(y) > 0
    for improper, element in _actions(irreps):
        assert_equivariant(
            call(rotate_features(x, irreps, improper=improper, element=element)),
            rotate_features(y, irreps, improper=improper, element=element),
        )


@pytest.mark.equivariance
@pytest.mark.parametrize("kind,center", NORM_CASES)
@pytest.mark.parametrize("aggregation", ["per_irrep", "avg_blocks", "global"])
@pytest.mark.parametrize("affine_mode", ["none", "internal", "external"])
@pytest.mark.parametrize("layout", ["flat", "channeled"])
def test_so2_normalization_parameters(
    dtype, device, kind, aggregation, center, affine_mode, layout
):
    ir = SO2RealIrreps("4x0+2x1+4x2")
    spec = (
        ChanneledIrreps(ir, 3)
        if layout == "channeled"
        else SO2RealIrreps([(mul * 3, block) for mul, block in ir])
    )
    layer = SO2RealNorm(
        spec,
        kind=kind,
        aggregation=aggregation,
        center=center,
        affine=affine_mode == "internal",
    ).to(device=device, dtype=dtype)
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.uniform_(0.3, 1.3)
    if affine_mode == "external":
        kwargs = {
            "scale": torch.rand(len(ir), layer.num_channels, dtype=dtype, device=device)
            + 0.3,
        }
        if center:
            kwargs["bias"] = torch.linspace(
                0.2, 0.6, layer.num_channels, dtype=dtype, device=device
            ).reshape(layer.bias_shape)
    else:
        kwargs = {}
    x = torch.randn(5, ir.dim, 3, dtype=dtype, device=device)

    def call(value):
        return layer(
            value.flatten(1) if layout == "flat" else value, **kwargs
        ).reshape_as(value)

    y = call(x)
    assert_equivariant(call(rotate_so2(x, ir)), rotate_so2(y, ir))


@pytest.mark.equivariance
@pytest.mark.parametrize("mode", ["real", "complex"])
@pytest.mark.parametrize("activation", ["identity", "sigmoid", "module"])
@pytest.mark.parametrize("layout", ["flat", "channeled"])
def test_so2_gate_parameters(dtype, device, mode, activation, layout):
    """C=3 deliberately differs from gcd(4,2,4)=2."""
    ir, channels = SO2RealIrreps("4x0+2x1+4x2"), 3
    spec = (
        ChanneledIrreps(ir, channels)
        if layout == "channeled"
        else SO2RealIrreps([(mul * channels, block) for mul, block in ir])
    )
    layer = SO2RealGate(_activation(activation), spec, mode=mode).to(
        device=device, dtype=dtype
    )
    count = sum(mul for mul, _ in ir) if mode == "real" else ir.dim
    x = torch.randn(5, ir.dim, channels, dtype=dtype, device=device)
    gates = torch.randn(5, count, channels, dtype=dtype, device=device)

    def call(value):
        if layout == "flat":
            return layer(value.flatten(1), gates.flatten(1)).reshape_as(value)
        return layer(value, gates)

    y = call(x)
    assert y.shape == x.shape
    assert_equivariant(call(rotate_so2(x, ir)), rotate_so2(y, ir))


@pytest.mark.equivariance
@pytest.mark.parametrize("activation", ["identity", "sigmoid", "module"])
@pytest.mark.parametrize("layout", ["flat", "channeled"])
def test_gate_parameters(irreps, dtype, device, activation, layout):
    spec = (
        ChanneledIrreps(irreps, 3)
        if layout == "channeled"
        else Irreps([(mul * 3, block) for mul, block in irreps])
    )
    layer = Gate(_activation(activation), spec).to(device=device, dtype=dtype)
    x = torch.randn(5, irreps.dim, 3, dtype=dtype, device=device)
    gates = torch.randn(5, sum(mul for mul, _ in irreps), 3, dtype=dtype, device=device)

    def call(value):
        return (
            layer(value.flatten(1), gates.flatten(1)).reshape_as(value)
            if layout == "flat"
            else layer(value, gates)
        )

    y = call(x)
    for improper, element in _actions(irreps):
        assert_equivariant(
            call(rotate_features(x, irreps, improper=improper, element=element)),
            rotate_features(y, irreps, improper=improper, element=element),
        )


@pytest.mark.equivariance
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("channel_normalize", [False, True])
@pytest.mark.parametrize("weight_mode", ["internal", "shared", "per_sample"])
def test_linear_parameters(irreps, dtype, device, bias, channel_normalize, weight_mode):
    output_ir = Irreps([(2, ir) for _, ir in irreps if ir.l < 2])
    layer = PerIrrepLinear(
        ChanneledIrreps(irreps, 2),
        ChanneledIrreps(output_ir, 3),
        bias=bias,
        channel_normalize=channel_normalize,
        internal_weights=weight_mode == "internal",
    ).to(device=device, dtype=dtype)
    if layer.bias is not None:
        with torch.no_grad():
            layer.bias.uniform_(0.2, 0.7)
    weight = (
        None
        if weight_mode == "internal"
        else torch.randn(
            *((5,) if weight_mode == "per_sample" else ()),
            layer.weight_numel,
            dtype=dtype,
            device=device,
        )
    )
    x = torch.randn(5, irreps.dim, 2, dtype=dtype, device=device)

    def call(value):
        return layer(value.flatten(1), weight=weight).reshape(5, output_ir.dim, 3)

    y = call(x)
    for improper, element in _actions(irreps):
        assert_equivariant(
            call(rotate_features(x, irreps, improper=improper, element=element)),
            rotate_features(y, output_ir, improper=improper, element=element),
        )


@pytest.mark.equivariance
@pytest.mark.parametrize(
    "bias,channel_normalize", list(product([False, True], repeat=2))
)
@pytest.mark.parametrize("weight_mode", ["internal", "shared", "per_sample"])
def test_bilinear_parameters(
    irreps, dtype, device, bias, channel_normalize, weight_mode
):
    attr_ir = Irreps("3x0e" if irreps.has_parity else "3x0")
    out_ir = Irreps([(2, ir) for _, ir in irreps])
    layer = PerIrrepsBilinear(
        irreps,
        attr_ir,
        out_ir,
        bias=bias,
        channel_normalize=channel_normalize,
        internal_weights=weight_mode == "internal",
    ).to(device=device, dtype=dtype)
    if layer.bias is not None:
        with torch.no_grad():
            layer.bias.fill_(0.47)
    x = torch.randn(5, irreps.dim, dtype=dtype, device=device)
    attrs = torch.randn(5, attr_ir.dim, dtype=dtype, device=device)
    weight = (
        None
        if weight_mode == "internal"
        else torch.randn(
            *((5,) if weight_mode == "per_sample" else ()),
            layer.weight_numel,
            dtype=dtype,
            device=device,
        )
    )
    y = layer(x, attrs, weight=weight)
    for improper, element in _actions(irreps):
        assert_equivariant(
            layer(
                rotate_features(x, irreps, improper=improper, element=element),
                attrs,
                weight=weight,
            ),
            rotate_features(y, out_ir, improper=improper, element=element),
        )


@pytest.mark.equivariance
@pytest.mark.parametrize("mode", ["uuu", "u1u", "uu1"])
@pytest.mark.parametrize("weight_mode", ["internal", "shared", "per_sample"])
@pytest.mark.parametrize("subset", [False, True])
def test_tensor_product_parameters(irreps, dtype, device, mode, weight_mode, subset):
    channels = 3
    second = Irreps([(1, ir) for _, ir in irreps]) if mode == "u1u" else irreps
    output = Irreps([(1, ir) for _, ir in irreps]) if mode == "uu1" else irreps
    paths = None
    if subset:
        paths = [
            (i, j, k)
            for i, (_, a) in enumerate(irreps)
            for j, (_, b) in enumerate(second)
            for k, (_, c) in enumerate(output)
            if abs(a.l - b.l) <= c.l <= a.l + b.l
            and (not irreps.has_parity or c.p == a.p * b.p)
            and a.l > 0
            and b.l > 0
            and c.l > 0
        ]
        assert paths
    layer = TensorProduct(
        ChanneledIrreps(irreps, channels),
        ChanneledIrreps(second,1 if mode=="u1u" else channels),
        output if mode == "uu1" else ChanneledIrreps(output, channels),
        mode=mode,
        paths=paths,
        internal_weights=weight_mode == "internal",
    ).to(device=device, dtype=dtype)
    x = torch.randn(4, irreps.dim, channels, dtype=dtype, device=device)
    z = torch.randn(
        4, second.dim, 1 if mode == "u1u" else channels, dtype=dtype, device=device
    )
    weight = (
        None
        if weight_mode == "internal"
        else torch.randn(
            *((4,) if weight_mode == "per_sample" else ()),
            channels,
            len(layer._expand_paths),
            dtype=dtype,
            device=device,
        )
    )
    y = layer(x, z, weight=weight)
    assert torch.linalg.vector_norm(y) > 1e-5
    # e3nn/cuet CG constants have an fp32 construction precision floor.
    tol = 4e-5 if dtype == torch.float32 else 2e-6
    for improper, element in _actions(irreps):
        assert_equivariant(
            layer(
                rotate_features(x, irreps, improper=improper, element=element),
                rotate_features(z, second, improper=improper, element=element),
                weight=weight,
            ),
            rotate_features(y, output, improper=improper, element=element),
            atol=tol,
            rtol=tol,
        )


@pytest.mark.equivariance
@pytest.mark.parametrize("mode", ["uuu", "u1u"])
@pytest.mark.parametrize("filtered", [False, True])
def test_full_tensor_product_parameters(irreps, dtype, device, mode, filtered):
    channels = 3
    first = ChanneledIrreps(irreps,channels)
    second = Irreps([(1, ir) for _, ir in irreps]) if mode == "u1u" else irreps
    second_spec = ChanneledIrreps(second,1 if mode=="u1u" else channels)
    keep = {ir for _, ir in irreps if ir.l <= 1} if filtered else None
    layer = FullTensorProduct(first, second_spec, mode=mode, irreps_out_filter=keep).to(
        device=device, dtype=dtype
    )
    assert layer.C == channels
    x = torch.randn(4, irreps.dim, channels, dtype=dtype, device=device)
    z = torch.randn(
        4, second.dim, 1 if mode == "u1u" else channels, dtype=dtype, device=device
    )
    y = layer(x, z)
    tol = 4e-5 if dtype == torch.float32 else 2e-6
    for improper, element in _actions(irreps):
        assert_equivariant(
            layer(
                rotate_features(x, irreps, improper=improper, element=element),
                rotate_features(z, second, improper=improper, element=element),
            ),
            rotate_features(y, layer.irreps_out, improper=improper, element=element),
            atol=tol,
            rtol=tol,
        )


@pytest.mark.equivariance
@pytest.mark.parametrize("cls", [TensorDot, TensorNorm])
def test_square_contraction_parameters(irreps, dtype, device, cls):
    x = torch.randn(5, irreps.dim, 3, dtype=dtype, device=device)
    layer = cls(ChanneledIrreps(irreps, 3)).to(device=device, dtype=dtype)
    y = layer(x, x) if cls is TensorDot else layer(x)
    for improper, element in _actions(irreps):
        rotated = rotate_features(x, irreps, improper=improper, element=element)
        result = layer(rotated, rotated) if cls is TensorDot else layer(rotated)
        assert_equivariant(result, y)


@pytest.mark.equivariance
@pytest.mark.parametrize("correlation", [2, 3, "per_irrep"])
@pytest.mark.parametrize("weight_mode", ["internal", "per_atom"])
@pytest.mark.parametrize("reordered", [False, True])
def test_symmetric_contraction_parameters(
    irreps, dtype, device, correlation, weight_mode, reordered
):
    ir = Irreps("1x0e+1x1o+1x2e" if irreps.has_parity else "1x0+1x1+1x2")
    corr = (
        {block: 2 + (block.l % 2) for _, block in ir}
        if correlation == "per_irrep"
        else correlation
    )
    order = (
        list(reversed([(block.l, block.p) for _, block in ir])) if reordered else None
    )
    layer = SymmetricContraction(
        ChanneledIrreps(ir, 3),
        ChanneledIrreps(ir, 3),
        corr,
        internal_weights=weight_mode == "internal",
        basis_order=order,
    ).to(device=device, dtype=dtype)
    x = torch.randn(4, ir.dim, 3, dtype=dtype, device=device)
    weight = (
        torch.randn(4, layer.weight_numel, dtype=dtype, device=device)
        if weight_mode == "per_atom"
        else None
    )
    y = layer(x, weight)
    tol = 8e-5 if dtype == torch.float32 else 4e-6
    for improper, element in _actions(ir):
        assert_equivariant(
            layer(rotate_features(x, ir, improper=improper, element=element), weight),
            rotate_features(y, ir, improper=improper, element=element),
            atol=tol,
            rtol=tol,
        )


@pytest.mark.equivariance
def test_symmetric_contraction_per_output_degree_contract(irreps):
    """A lower-order output block must not allocate the higher-degree paths."""
    ir = Irreps("1x0e+1x1o+1x2e" if irreps.has_parity else "1x0+1x1+1x2")
    corr = {block: (2 if block.l == 0 else 3) for _, block in ir}
    mixed = SymmetricContraction(ChanneledIrreps(ir, 3), ChanneledIrreps(ir, 3), corr)
    expected = sum(
        SymmetricContraction(
            ChanneledIrreps(ir, 3), ChanneledIrreps(Irreps([(1, block)]), 3), degree
        ).weight_numel
        for block, degree in corr.items()
    )
    assert mixed.weight_numel == expected


@pytest.mark.equivariance
@pytest.mark.parametrize("reordered", [False, True])
def test_symmetric_contraction_nonuniform_copies(irreps, dtype, device, reordered):
    """Nonuniform base multiplicities must not be silently discarded."""
    order = (
        list(reversed([(block.l, block.p) for _, block in irreps]))
        if reordered
        else None
    )
    layer = SymmetricContraction(
        ChanneledIrreps(irreps, 3),
        ChanneledIrreps(irreps, 3),
        2,
        internal_weights=False,
        basis_order=order,
    ).to(device=device, dtype=dtype)
    x = torch.randn(4, irreps.dim, 3, dtype=dtype, device=device)
    weight = torch.randn(4, layer.weight_numel, dtype=dtype, device=device)
    output = layer(x, weight)
    assert output.shape == x.shape
    for improper, element in _actions(irreps):
        assert_equivariant(
            layer(
                rotate_features(x, irreps, improper=improper, element=element), weight
            ),
            rotate_features(output, irreps, improper=improper, element=element),
            atol=8e-5,
            rtol=8e-5,
        )


@pytest.mark.equivariance
@pytest.mark.parametrize("weight_mode", ["internal", "shared", "per_sample"])
@pytest.mark.parametrize("m0_bias", [False, True])
@pytest.mark.parametrize("mul0", [0, 3])
def test_so2_linear_parameters(dtype, device, weight_mode, m0_bias, mul0):
    ir = SO2RealIrreps([(mul0, 0), (4, 1), (2, 2), (3, 3)])
    layer = SO2Linear(
        ChanneledIrreps(
            SO2RealIrreps(
                [(mu, m) for m, mu in enumerate((mul0, *(4, 2, 3))) if mu > 0]
            ),
            2,
        ),
        ChanneledIrreps(
            SO2RealIrreps(
                [(mu, m) for m, mu in enumerate((mul0, *(4, 2, 3))) if mu > 0]
            ),
            3,
        ),
        bias=m0_bias,
        internal_weights=weight_mode == "internal",
    ).to(device=device, dtype=dtype)
    weight = (
        None
        if weight_mode == "internal"
        else torch.randn(
            *((5,) if weight_mode == "per_sample" else ()),
            layer.weight_numel,
            dtype=dtype,
            device=device,
        )
    )
    x = torch.randn(5, ir.dim, 2, dtype=dtype, device=device)
    y = layer(x, weight=weight)
    assert y.shape == (5, ir.dim, 3)
    assert_equivariant(layer(rotate_so2(x, ir), weight=weight), rotate_so2(y, ir))


@pytest.mark.equivariance
def test_symmetry_assertion_rejects_sample_cancellation():
    expected = torch.zeros(4, 5, 3)
    actual = torch.ones_like(expected)
    actual[::2] *= -1
    with pytest.raises(AssertionError):
        assert_equivariant(actual, expected)


@pytest.mark.equivariance
@pytest.mark.parametrize("kind", ["layer_rms", "batch_rms"])
@pytest.mark.parametrize("so2", [False, True])
def test_rms_center_is_an_invalid_combination(kind, so2):
    """The declared RMS family never subtracts a mean, including high orders."""
    ir = SO2RealIrreps("2x0+3x1+2x2") if so2 else Irreps("2x0+3x1+2x2")
    cls = SO2RealNorm if so2 else EquivariantNorm
    with pytest.raises(ValueError, match="RMS"):
        cls(ChanneledIrreps(ir, 3), kind=kind, center=True)


@pytest.mark.equivariance
@pytest.mark.parametrize("kind", ["layer", "batch"])
@pytest.mark.parametrize("so2", [False, True])
def test_center_without_affine_has_no_parameters(kind, so2):
    ir = SO2RealIrreps("4x0+2x1+4x2") if so2 else Irreps("2x0e+2x0o+3x1o+2x2e")
    cls = SO2RealNorm if so2 else EquivariantNorm
    layer = cls(ChanneledIrreps(ir, 3), kind=kind, center=True, affine=False)
    assert tuple(layer.parameters()) == ()
    assert torch.linalg.vector_norm(layer(torch.randn(4, ir.dim, 3))) > 0


@pytest.mark.equivariance
@pytest.mark.parametrize("mode", ["real", "complex"])
def test_explicit_so2_channels_reject_mismatched_input(mode):
    ir = SO2RealIrreps("4x0+2x1+4x2")
    layer = SO2RealGate(None, ChanneledIrreps(ir, 3), mode=mode)
    gates = sum(mul for mul, _ in ir) if mode == "real" else ir.dim
    with pytest.raises(ValueError, match="trailing shape"):
        layer(torch.randn(4, ir.dim, 2), torch.randn(4, gates, 3))
    with pytest.raises(ValueError, match="gates must have shape"):
        layer(torch.randn(4, ir.dim, 3), torch.randn(4, gates, 2))
