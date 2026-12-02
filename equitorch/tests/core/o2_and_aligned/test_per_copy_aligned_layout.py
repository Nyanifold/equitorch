"""Aligned rotations respect independent retained orders of resolution copies.

Full coefficients carry SO(3), retained local coefficients carry SO(2) only.
Copies/channels and leading focus axes are independent. Forward projection and
inverse zero embedding preserve the selected matrix's exact Jacobian. Matrix
covectors/HVPs use all Frobenius coordinates. Compact matrices share irrep
blocks, while full matrices retain arbitrary cross-copy entries.
"""

import copy

import pytest
import torch

from equitorch import (
    ChanneledIrreps,
    Irreps,
    SO3ToSO2Aligned,
    SO2AlignedToSO3,
    SO3ToSO2,
    SO2ToSO3,
    SO2RealIrreps,
    ToEuc,
    FromEuc,
)
from equitorch.irreps import SphericalLayout
from equitorch.tests.utils.harness import _joint
from equitorch.tests.utils.metrics import _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


_PROFILES = [
    ("m_block", None, "dense"),
    ("m_block", 1, "packed"),
    ("m_negative", 3, "dense"),
    ("l_major", 2, "packed"),
    ("m_block", 2, "full"),
    ("m_negative", None, "full"),
]


@pytest.mark.contract
@pytest.mark.parametrize("order,channels,format", _PROFILES)
def test_per_copy_projection_inverse_compiled_joint_hvps(
    order, channels, format, dtype, device
):
    layout = SphericalLayout.from_resolutions([3, 1], [2, 0], order=order)
    irreps = layout.source_irreps
    spec = irreps if channels is None else ChanneledIrreps(irreps, channels)
    forward = SO3ToSO2Aligned(
        spec, 2, order=order, matrix_format=format, coefficient_layout=layout
    ).to(device)
    inverse = SO2AlignedToSO3(
        spec, 2, order=order, matrix_format=format, coefficient_layout=layout
    ).to(device)
    c = 1 if channels is None else channels
    x = (
        torch.randn(2, 3, layout.full_dim, c, dtype=dtype, device=device).transpose(
            0, 1
        )
        * 0.1
    )
    if channels is None:
        x = x.squeeze(-1)
    shape_forward = (
        (layout.full_dim, layout.full_dim)
        if format == "full"
        else (forward.dim_red_irrep, forward.dim_full_irrep)
        if format == "dense"
        else (forward.flat_numel_fwd,)
    )
    shape_inverse = (
        shape_forward[::-1]
        if format in ("full", "dense")
        else (inverse.flat_numel_inv,)
    )
    matrix = (
        torch.randn(2, 3, *shape_forward, dtype=dtype, device=device).transpose(0, 1)
        * 0.1
    )
    backward = (
        torch.randn(2, 3, *shape_inverse, dtype=dtype, device=device).transpose(0, 1)
        * 0.1
    )
    index = torch.tensor(layout.full_indices, device=device)
    full_labels = [
        (ir.l, copy, m)
        for mu, ir in irreps
        for m in range(-ir.l, ir.l + 1)
        for copy in range(mu)
    ]
    uniform = torch.tensor(
        [position for position, label in enumerate(full_labels) if abs(label[2]) <= 2],
        device=device,
    )
    retained_in_uniform = torch.tensor(
        [uniform.tolist().index(position) for position in layout.full_indices],
        device=device,
    )

    def block_action(value, operator, reverse):
        parts = []
        feature_start = matrix_full = matrix_red = packed = 0
        for mu, ir in irreps:
            count = 2 * min(2, ir.l) + 1
            rows = slice(matrix_red, matrix_red + count)
            columns = slice(matrix_full, matrix_full + ir.dim)
            if format == "packed":
                block = operator[..., packed : packed + count * ir.dim].unflatten(
                    -1, (ir.dim, count) if reverse else (count, ir.dim)
                )
            else:
                block = (
                    operator[..., columns, rows]
                    if reverse
                    else operator[..., rows, columns]
                )
            dimension = count if reverse else ir.dim
            width = mu * dimension
            features = value[..., feature_start : feature_start + width, :].unflatten(
                -2, (dimension, mu)
            )
            result = torch.einsum("...ij,...jkc->...ikc", block, features).flatten(
                -3, -2
            )
            parts.append(result)
            feature_start += width
            matrix_full += ir.dim
            matrix_red += count
            packed += count * ir.dim
        return torch.cat(parts, -2)

    def definition(values, first, last):
        values = values.unsqueeze(-1) if channels is None else values
        if format == "full":
            local = (first @ values).index_select(-2, index)
            embedded = local.new_zeros(
                *local.shape[:-2], layout.full_dim, c
            ).index_copy(-2, index, local)
            restored = last @ embedded
        else:
            expanded = block_action(values, first, False)
            local = expanded.index_select(-2, retained_in_uniform)
            embedded = expanded.new_zeros(expanded.shape).index_copy(
                -2, retained_in_uniform, local
            )
            restored = block_action(embedded, last, True)
        output = torch.cat((local, restored), -2)
        return output.squeeze(-1) if channels is None else output

    def actual(values, first, last):
        local = forward(values, first)
        return torch.cat((local, inverse(local, last)), -1 if channels is None else -2)

    axis = (-1,) if channels is None else (-2,)
    matrix_axes = (-1,) if format == "packed" else (-2, -1)
    _joint(
        actual,
        definition,
        (x, matrix, backward),
        axis,
        (axis, matrix_axes, matrix_axes),
        "per-copy aligned matrix domain",
    )
    expected_shape = (
        (*x.shape[:-1], layout.dim)
        if channels is None
        else (*x.shape[:-2], layout.dim, c)
    )
    assert forward(x, matrix).shape == expected_shape
    assert actual(x[:0], matrix[:0], backward[:0]).shape[0] == 0
    for model, values, operator in (
        (forward, x, matrix),
        (inverse, forward(x, matrix), backward),
    ):
        clone = copy.deepcopy(model).float().to(dtype=dtype)
        clone.load_state_dict(model.state_dict())
        assert torch.equal(clone(values, operator), model(values, operator))


@pytest.mark.contract
@pytest.mark.compile
@pytest.mark.parametrize("format", ["dense", "packed", "full"])
def test_empty_aligned_representations_have_transformable_zero_spaces(
    format, dtype, device
):
    torch._dynamo.reset()
    spec = ChanneledIrreps(Irreps([]), 2)
    forward = SO3ToSO2Aligned(spec, 0, matrix_format=format).to(device)
    inverse = SO2AlignedToSO3(spec, 0, matrix_format=format).to(device)
    x = torch.empty(3, 0, 2, dtype=dtype, device=device)
    matrix = torch.empty(
        (3, 0) if format == "packed" else (3, 0, 0), dtype=dtype, device=device
    )

    def bundle(values, operator):
        output = inverse(forward(values, operator), operator)
        gradient = torch.func.grad(
            lambda a, b: inverse(forward(a, b), b).square().sum(), argnums=(0, 1)
        )
        first, second = torch.func.jvp(gradient, (values, operator), (values, operator))
        return output, first, second

    result = torch.compile(bundle, fullgraph=True)(x, matrix)
    assert result[0].shape == x.shape
    for gradients in result[1:]:
        assert gradients[0].shape == x.shape and gradients[1].shape == matrix.shape


@pytest.mark.contract
def test_incompatible_per_copy_plan_rejects_at_construction():
    layout = SphericalLayout.from_resolutions([3, 1], [2, 0])
    for kwargs in (
        dict(so3_irreps="1x0+1x1+1x2+1x3", mmax=2),
        dict(so3_irreps=layout.source_irreps, mmax=1),
        dict(so3_irreps=layout.source_irreps, mmax=2, order="l_major"),
    ):
        with pytest.raises(ValueError, match="Coefficient layout"):
            SO3ToSO2Aligned(**kwargs, coefficient_layout=layout)


@pytest.mark.contract
@pytest.mark.compile
@pytest.mark.parametrize("channels", [None, 1, 3])
def test_empty_pure_remaps_preserve_declared_axes_and_compiled_hvps(
    channels, dtype, device
):
    torch._dynamo.reset()
    spec = Irreps([]) if channels is None else ChanneledIrreps(Irreps([]), channels)
    local = (
        SO2RealIrreps([])
        if channels is None
        else ChanneledIrreps(SO2RealIrreps([]), channels)
    )
    operators = (
        SO3ToSO2(spec, local),
        SO3ToSO2(spec, mmax=0),
        SO2ToSO3(local, spec),
        ToEuc(spec),
        FromEuc(spec),
    )
    shape = (2, 3, 0) if channels is None else (2, 3, 0, channels)
    value = torch.empty(shape, dtype=dtype, device=device)
    for operator in operators:
        operator = operator.to(device)

        def bundle(x):
            return operator(x), torch.func.jvp(
                torch.func.grad(lambda a: operator(a).square().sum()), (x,), (x,)
            )

        result = torch.compile(bundle, fullgraph=True)(value)
        assert result[0].shape == shape
        assert result[1][0].shape == result[1][1].shape == shape
