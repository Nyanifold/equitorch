"""Core layout selections retain joint compiled forward and reverse AD.

Features carry the declared SO(3)/SO(2) component axis; scalar gates, copies,
channels and leading focus axes are invariant. Rotation matrices carry both
coefficient axes. Contraction weight coordinates are invariant. Joint VJPs,
JVPs and three HVPs preserve all matrix/parameter Frobenius coordinates.
Eager mathematical definitions are compilation oracles; actual framework
equivalence remains independently checked in the gate/geometry/SC suites.
"""

import pytest
import torch
from torch.func import functional_call

from equitorch import (
    Irreps,
    ChanneledIrreps,
    SO2RealIrreps,
    Gate,
    SO2RealGate,
    RotationBlockPlan,
    SO3ToSO2,
    ToEuc,
    FromEuc,
    SO3ToSO2Aligned,
    SO2AlignedToSO3,
    SymmetricContraction,
)
from equitorch.core import configure_execution
from equitorch.tests.utils.rotation_plan_formats_helpers import _definition
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry

from equitorch.tests.utils.harness import (
    _joint as _joint,
)

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.backend
@pytest.mark.parametrize("so2", [False, True])
@pytest.mark.parametrize("channels", [None, 1, 3])
def test_shared_gate_group_joint_compiled_three_hvps(so2, channels, dtype, device):
    base = SO2RealIrreps("2x0+3x1+2x2") if so2 else Irreps("2x0e+3x1o+2x2e")
    spec = base if channels is None else ChanneledIrreps(base, channels)
    model = (SO2RealGate if so2 else Gate)(
        torch.nn.SiLU(), spec, gate_groups=(0, 0, 1, 1, 1, 0, 0)
    ).to(device)
    shape = (2, 3, base.dim) if channels is None else (2, 3, base.dim, channels)
    gate_shape = (2, 3, 2) if channels is None else (2, 3, 2, channels)
    x, gates = (
        torch.randn(shape, dtype=dtype, device=device),
        torch.randn(gate_shape, dtype=dtype, device=device),
    )
    axis = -1 if channels is None else -2

    def definition(a, b):
        return a * torch.nn.functional.silu(b).index_select(axis, model.gate_indices)

    _joint(
        model,
        definition,
        (x, gates),
        (axis,),
        ((axis,), tuple(range(gates.ndim))),
        "shared core gate",
    )


@pytest.mark.backend
@pytest.mark.parametrize("M", [0, 1, 3])
def test_rotation_restriction_all_formats_compiled_three_hvps(M, dtype, device):
    irreps = Irreps("2x0e+1x0o+2x1o+1x2e")
    plan = RotationBlockPlan(irreps, M).to(dtype=dtype, device=device)
    packed = torch.randn(2, 3, plan.packed_dim, dtype=dtype, device=device)
    for inverse in (False, True):
        for flat in (False, True):
            _joint(
                lambda x: plan.matrix(x, inverse=inverse, flat=flat),
                lambda x: _definition(irreps, x, M, inverse, flat),
                (packed,),
                (-1,) if flat else (-2, -1),
                ((-1,),),
                "rotation restriction",
            )


@pytest.mark.backend
@pytest.mark.parametrize("channels", [None, 1, 3])
def test_pure_component_remaps_compiled_three_hvps(channels, dtype, device):
    irreps = Irreps("2x0e+1x0o+2x1e+3x1o+2x2e")
    spec = irreps if channels is None else ChanneledIrreps(irreps, channels)
    shape = (2, 3, irreps.dim) if channels is None else (2, 3, irreps.dim, channels)
    x = torch.randn(shape, dtype=dtype, device=device)
    axis = -1 if channels is None else -2
    for model in (SO3ToSO2(spec, mmax=1), ToEuc(spec), FromEuc(spec)):
        model = model.to(device)
        _joint(
            model,
            lambda value: value.index_select(axis, model.perm),
            (x,),
            (axis,),
            ((axis,),),
            "pure core remap",
        )


@pytest.mark.backend
@pytest.mark.parametrize("matrix_format", ["dense", "packed", "full"])
@pytest.mark.parametrize("inverse", [False, True])
def test_aligned_joint_feature_matrix_compiled_three_hvps(
    matrix_format, inverse, dtype, device
):
    irreps = Irreps("2x0e+2x1o+1x2e")
    spec = ChanneledIrreps(irreps, 3)
    model = (SO2AlignedToSO3 if inverse else SO3ToSO2Aligned)(
        spec, 1, matrix_format=matrix_format
    ).to(device)
    dimension = model.dim_red if inverse else model.dim_full
    x = torch.randn(2, 3, dimension, 3, dtype=dtype, device=device) * 0.1
    matrix_shape = (
        (model.flat_numel_inv if inverse else model.flat_numel_fwd,)
        if matrix_format == "packed"
        else (model.dim_full, model.dim_full)
        if matrix_format == "full"
        else (model.dim_full_irrep, model.dim_red_irrep)
        if inverse
        else (model.dim_red_irrep, model.dim_full_irrep)
    )
    matrix = torch.randn(2, 3, *matrix_shape, dtype=dtype, device=device) * 0.1
    _joint(
        model,
        model,
        (x, matrix),
        (-2,),
        ((-2,), tuple(range(matrix.ndim))),
        "aligned joint action",
    )


@pytest.mark.backend
@pytest.mark.parametrize("internal", [False, True])
def test_contraction_input_output_and_owned_weight_routes_compiled_three_hvps(
    internal, dtype, device
):
    core = SymmetricContraction(
        ChanneledIrreps(Irreps("2x0e+2x1o"), 2),
        Irreps("2x0e+1x0o+2x1o"),
        2,
        internal_weights=internal,
        basis_order=((1, -1), (0, 1)),
    ).to(device=device, dtype=dtype)
    configure_execution(core, policy="autograd")
    x = torch.randn(2, 3, core.irreps_in.dim, 2, dtype=dtype, device=device) * 0.1
    weights = (
        core.weights.detach().clone()
        if internal
        else torch.randn(2, 1, core.weight_numel, dtype=dtype, device=device) * 0.1
    )

    def run(a, b):
        return functional_call(core, {"weights": b}, (a,)) if internal else core(a, b)

    _joint(
        run,
        run,
        (x, weights),
        (-2,),
        ((-2,), tuple(range(weights.ndim))),
        "contraction routed coordinates",
    )
