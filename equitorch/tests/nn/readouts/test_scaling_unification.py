"""Actual affine/normalization coordinates and independent scalar derivatives.

All affine inputs, outputs, type/head ids and coefficient parameters are invariant
scalars. Representation normalization shifts only trivial blocks and scales each
whole irrep copy. Comparisons retain scalar worst errors and parameter Frobenius
norms; inverse-coordinate substitutions are not used for affine references.
"""

import importlib
from functools import partial
import pytest
import torch
from equitorch.nn.readouts.scaling import AtomwiseAffine
from equitorch.nn.models.ggnn.scale import SpeciesWiseRescale
from equitorch.nn.models.mace.blocks import ScaleShiftBlock
from equitorch.convert.modules.scaling import convert_scaling
from equitorch.tests.utils.metrics import (
    _compare,
    _check as _module_check,
    _record_metrics,  # noqa: F401 - autouse evidence fixture
)  # noqa: F401
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device
_check = partial(
    _module_check,
    input_hvp_projections=3,
    input_representation_axes=(),
    objective=lambda y: y.square().sum() / 4,
)


def _nequip_source():
    import equitorch.tests.utils.nequip  # noqa: F401 - actual source setup

    return importlib.import_module("nequip.nn.atomwise").PerTypeScaleShift


@pytest.mark.parity
@pytest.mark.parametrize(
    "scales,shifts,train_scale,train_shift",
    [
        (None, None, False, False),
        (0.0, 0.3, False, False),
        ({"H": 0.0, "C": -1.5}, {"H": 0.2, "C": -0.1}, True, False),
        (1.7, {"H": 0.2, "C": -0.1}, False, True),
        ({"H": 1.2, "C": -0.7}, 0.3, True, True),
        (None, {"H": 0.2, "C": -0.1}, False, True),
        (1.5, None, True, False),
    ],
)
def test_actual_nequip_affine_all_coefficient_modes(
    scales, shifts, train_scale, train_shift, dtype, device
):
    cls = _nequip_source()
    args = dict(
        type_names=["H", "C"],
        field="atomic_energy",
        scales=scales,
        shifts=shifts,
        scales_trainable=train_scale,
        shifts_trainable=train_shift,
    )
    source = cls(**args, irreps_in={"atomic_energy": "0e"}).to(
        device=device, dtype=dtype
    )
    target = AtomwiseAffine(
        "atomic_energy",
        type_names=args["type_names"],
        scales=scales,
        shifts=shifts,
        scales_trainable=train_scale,
        shifts_trainable=train_shift,
    ).to(device=device, dtype=dtype)
    report = convert_scaling(source, target)
    ids = torch.tensor([0, 1, 1, 0, 1, 0], device=device)

    # Extra ghost type rows are real source behavior; the scalar field is local.
    def rc(m, x):
        return m({"atomic_energy": x, "atom_types": ids})["atomic_energy"].to(dtype)[
            :, None, None
        ]

    def tc(m, x):
        return m({"atomic_energy": x, "atom_types": ids})["atomic_energy"].to(dtype)[
            :, None, None
        ]

    x = torch.randn(4, 1, dtype=dtype, device=device)
    assert (
        source({"atomic_energy": x, "atom_types": ids})["atomic_energy"].dtype
        == torch.float64
    )
    assert (
        target({"atomic_energy": x, "atom_types": ids})["atomic_energy"].dtype
        == torch.float64
    )
    _check(source, target, report, x, reference_call=rc, target_call=tc)
    assert report.complete
    for item in report.transforms:
        assert len(item.sources) == 1


@pytest.mark.parity
@pytest.mark.parametrize(
    "train_scale,train_shift",
    [(False, False), (True, False), (False, True), (True, True)],
)
@pytest.mark.parametrize("version", ["EquFlash", "EquFlashV2"])
def test_actual_ggnn_species_tables_and_frozen_coordinates(
    version, train_scale, train_shift, dtype, device
):
    from equitorch.tests.utils.ggnn import import_reference_equflash

    import_reference_equflash()
    cls = importlib.import_module(
        "GGNN.model." + version + ".nn.scale"
    ).SpeciesWiseRescale
    args = dict(
        shift=[0.0, 0.3, 0.0, 0.0, 0.0, 0.0, -0.2],
        scale=[1.0, 0.0, 1.0, 1.0, 1.0, 1.0, -1.5],
        type_map={6: 0, 1: 1},
        train_scale=train_scale,
        train_shift=train_shift,
    )
    source = cls(**args).to(device=device, dtype=dtype)
    target = SpeciesWiseRescale(**args).to(device=device, dtype=dtype)
    report = convert_scaling(source, target)
    ids = torch.tensor([0, 1, 0, 1], device=device)
    _check(
        source,
        target,
        report,
        torch.randn(4, 1, dtype=dtype, device=device),
        reference_call=lambda m, x: m(x, ids)[:, None, None],
        target_call=lambda m, x: m(x, ids)[:, None, None],
    )
    assert (
        target.scale.requires_grad == train_scale
        and target.shift.requires_grad == train_shift
    )
    assert len(list(target.parameters())) == 2


@pytest.mark.parity
@pytest.mark.parametrize("scale,shift", [(0.0, 0.7), ([1.5, -0.2], [0.3, -0.8])])
def test_actual_mace_head_affine_buffers(scale, shift, dtype, device):
    import equitorch.tests.utils.mace  # noqa: F401

    cls = importlib.import_module("mace.modules.blocks").ScaleShiftBlock
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        source = cls(scale, shift).to(device)
        target = ScaleShiftBlock(scale, shift).to(device)
    finally:
        torch.set_default_dtype(previous)
    report = convert_scaling(source, target)
    heads = (
        torch.tensor([0, 1, 1, 0], device=device)
        if isinstance(scale, list)
        else torch.zeros(4, dtype=torch.long, device=device)
    )
    _check(
        source,
        target,
        report,
        torch.randn(4, dtype=dtype, device=device),
        reference_call=lambda m, x: m(x, heads)[:, None, None, None],
        target_call=lambda m, x: m(x, heads)[:, None, None, None],
    )
    assert not list(target.parameters())


@pytest.mark.parity
@pytest.mark.compile
@pytest.mark.cuda
def test_scalar_affine_cuda_inductor(dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from equitorch.nn.readouts.scaling import ScalarScaleShift

    target = ScalarScaleShift(
        torch.tensor([0.0, -1.7], dtype=dtype, device="cuda"),
        torch.tensor([0.2, 0.8], dtype=dtype, device="cuda"),
        scale_mode="indexed",
        shift_mode="indexed",
        scale_trainable=True,
        shift_trainable=True,
        compute_dtype=dtype,
        fused=True,
    )
    ids = torch.tensor([0, 1, 1, 0], device="cuda")
    x = torch.randn(4, 1, dtype=dtype, device="cuda", requires_grad=True)
    torch._dynamo.reset()
    from torch._dynamo.utils import counters

    before = counters["stats"]["unique_graphs"]
    a = target(x, ids)
    b = torch.compile(target, fullgraph=True)(x, ids)
    assert counters["stats"]["unique_graphs"] > before
    _compare(a, b, "compiled scalar affine", representation_axes=())
    variables = (x, *target.parameters())
    ga = torch.autograd.grad(a.square().sum(), variables)
    gb = torch.autograd.grad(b.square().sum(), variables)
    for left, right in zip(ga, gb):
        _compare(
            left,
            right,
            "compiled scalar affine derivative",
            representation_axes=tuple(range(left.ndim)),
        )
