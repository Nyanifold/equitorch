"""Shared Wigner restriction plans with construction-declared matrix formats.

Packed square/rectangular matrices carry two representation indices per block;
their errors/gradients/HVPs use full block-coordinate Frobenius norms. Base
multiplicities and independent channels do not duplicate matrices. Quaternion
coordinates carry four chart coordinates, never Cartesian vector semantics.
The local slicing definition below is a mathematical oracle for arbitrary
operator entries, not a substitute for a reference network. Actual reference
rotation/gauge/AD comparisons remain in test_geometry_unification and SeZM tests.
"""

import copy
import inspect
from unittest.mock import patch

import pytest
import torch

from equitorch import Irreps, RepresentationMatrix, RotationBlockPlan
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry

from equitorch.tests.utils.rotation_plan_formats_helpers import (
    _definition as _definition,
)

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.contract
@pytest.mark.parametrize("spec", ["2x0e+1x0o+2x1o+1x2e", "2x1+3x3", pytest.param(Irreps([]), id="empty")])
@pytest.mark.parametrize("M", [0, 1, 3])
def test_all_matrix_formats_and_full_coordinate_three_hvps(spec, M, dtype, device):
    torch.manual_seed(188)
    irreps = Irreps(spec)
    plan = RotationBlockPlan(irreps, M).to(dtype=dtype, device=device)
    packed = (
        torch.randn(2, 3, plan.packed_dim, dtype=dtype, device=device) * 0.1
    ).requires_grad_()
    for inverse in (False, True):
        for flat in (False, True):
            expected = _definition(irreps, packed, M, inverse, flat)
            actual = plan.matrix(packed, inverse=inverse, flat=flat)
            assert expected.shape == actual.shape
            if not packed.numel():
                g = torch.autograd.grad(
                    actual.square().sum(), packed, create_graph=True
                )[0]
                assert g.shape == packed.shape and g.numel() == 0
                continue
            axes = (-1,) if flat else (-2, -1)
            _compare(
                expected, actual, "planned rectangular format", representation_axes=axes
            )
            probe = torch.randn_like(expected)
            losses = [
                ((v * probe).sum() * 0.1).sin() + v.square().sum() * 0.03
                for v in (expected, actual)
            ]
            gradients = [
                torch.autograd.grad(v, packed, create_graph=True)[0] for v in losses
            ]
            _compare(
                *gradients,
                "rectangular all-coordinate gradient",
                representation_axes=(-1,),
            )
            for _ in range(3):
                tangent = torch.randn_like(packed)
                values = [
                    torch.autograd.grad((g * tangent).sum(), packed, retain_graph=True)[
                        0
                    ]
                    for g in gradients
                ]
                _compare(
                    *values,
                    "rectangular all-coordinate 3HVP",
                    second=True,
                    representation_axes=(-1,),
                )
            moved = copy.deepcopy(plan).float().to(dtype=dtype)
            _compare(
                actual,
                moved.matrix(packed, inverse=inverse, flat=flat),
                "format dtype roundtrip",
                representation_axes=axes,
            )
    assert (
        plan.rectangular_dim
        == plan.source_index.numel()
        == plan.inverse_source_index.numel()
    )
    assert not plan.state_dict()


@pytest.mark.contract
def test_builder_all_input_methods_share_prebuilt_format(dtype, device):
    irreps = Irreps("2x0e+2x1o+1x2e")
    square = RepresentationMatrix(irreps).to(device)
    q = torch.randn(4, 4, dtype=dtype, device=device)
    q = q / q.norm(dim=-1, keepdim=True)
    matrix = symmetry.rotation_matrix(dtype, device).expand(4, 3, 3)
    vectors = torch.randn(4, 3, dtype=dtype, device=device)
    angles = torch.randn(3, 4, dtype=dtype, device=device)
    inputs = [
        ("from_quaternion", (q,)),
        ("from_matrix", (matrix,)),
        ("from_vector", (vectors,)),
        ("from_eulers", tuple(angles)),
    ]
    for inverse in (False, True):
        for flat in (False, True):
            model = RepresentationMatrix(irreps, mmax=1, inverse=inverse, flat=flat).to(
                device
            )
            restored = copy.deepcopy(model)
            restored.load_state_dict(model.state_dict())
            identities = tuple(id(b) for b in model.buffers())
            with patch.object(
                RotationBlockPlan,
                "__init__",
                side_effect=AssertionError("runtime plan construction"),
            ):
                for name, args in inputs:
                    expected = _definition(
                        irreps, getattr(square, name)(*args), 1, inverse, flat
                    )
                    actual = getattr(model, name)(*args)
                    axes = (-1,) if flat else (-2, -1)
                    _compare(
                        expected,
                        actual,
                        "builder fixed format",
                        representation_axes=axes,
                    )
                    _compare(
                        actual,
                        getattr(restored, name)(*args),
                        "builder reload format",
                        representation_axes=axes,
                    )
            assert identities == tuple(id(b) for b in model.buffers())


@pytest.mark.contract
def test_matrix_format_schema_and_current_api_rejection():
    for kwargs in (
        dict(mmax=True),
        dict(mmax=-1),
        dict(mmax=1.5),
        dict(inverse=1),
        dict(flat=1),
        dict(inverse=True),
        dict(flat=True),
    ):
        with pytest.raises(ValueError):
            RepresentationMatrix("1x0+1x1", **kwargs)
    for name in ("forward", "from_matrix", "from_vector"):
        with pytest.raises(TypeError):
            inspect.signature(getattr(RepresentationMatrix, name)).bind(
                None, torch.eye(3), mmax=1
            )
    plan = RotationBlockPlan("1x0+1x1", 1)
    for packed in (torch.ones(9), torch.ones(10, dtype=torch.long), torch.tensor(1.0)):
        with pytest.raises(ValueError, match="Packed Wigner"):
            plan(packed)
    for kwargs in (dict(inverse=1), dict(flat=1)):
        with pytest.raises(ValueError, match="bool"):
            plan.matrix(torch.ones(10), **kwargs)


@pytest.mark.contract
@pytest.mark.compile
@pytest.mark.cuda
def test_cuda_fixed_builder_and_all_format_compiled_three_hvps(dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    irreps = Irreps("2x0e+2x1o+1x2e")
    model = RepresentationMatrix(irreps, mmax=1, inverse=True, flat=True).cuda()
    matrix = (
        symmetry.rotation_matrix(dtype, "cuda").expand(4, 3, 3).clone().requires_grad_()
    )
    compiled = torch.compile(model, fullgraph=True, dynamic=False)
    compiled(matrix)
    expected, actual = model(matrix), compiled(matrix)
    _compare(
        expected, actual, "compiled fixed matrix layout", representation_axes=(-1,)
    )
    gs = [torch.autograd.grad(v.square().sum(), matrix)[0] for v in (expected, actual)]
    _compare(*gs, "compiled fixed matrix gradient", representation_axes=(-2, -1))
    exported = torch.export.export(model, (matrix.detach(),))
    _compare(
        expected,
        exported.module()(matrix),
        "exported fixed matrix layout",
        representation_axes=(-1,),
    )
    plan = model.plan

    def loss(packed):
        terms = [
            plan.matrix(packed, inverse=i, flat=f).square().sum()
            for i in (False, True)
            for f in (False, True)
        ]
        return (sum(terms) * 0.1).sin()

    gradient = torch.func.grad(loss)

    def bundle(packed, direction):
        second = torch.func.grad(lambda p: (gradient(p) * direction).sum())
        return gradient(packed), second(packed)

    materialized = torch.compile(bundle, fullgraph=True, dynamic=False)
    packed = torch.randn(4, plan.packed_dim, device="cuda", dtype=dtype) * 0.1
    for _ in range(3):
        args = (packed, torch.randn_like(packed))
        for a, b in zip(bundle(*args), materialized(*args)):
            _compare(
                a, b, "compiled all-format 3HVP", second=True, representation_axes=(-1,)
            )
