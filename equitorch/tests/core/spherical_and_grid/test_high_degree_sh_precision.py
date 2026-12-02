"""Every generated SH degree uses double-precision construction coefficients.

Cartesian inputs and gradients carry polar-vector indices. Harmonic outputs
carry the declared real O(3) irreps, with fixed phase conjugation when selected.
Hessians act on both Cartesian coordinates, and HVP directions transform as
vectors. Normalization and phase constants are invariant. Full degree blocks
use L2 errors across magnetic components, retaining every supported degree.
"""

import pytest
import torch
from e3nn import o3

from equitorch import SphericalHarmonics
from equitorch.tests.utils.harness import _joint
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


def _inputs(dtype, device):
    torch.manual_seed(106)
    vectors = torch.randn(12, 3, dtype=dtype, device=device) * 0.4
    vectors[:4] = vectors.new_tensor(
        [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [1e-8, 0.0, 1.0], [1.0, 0.0, 0.0]]
    )
    return vectors


@pytest.mark.unit
@pytest.mark.parametrize("normalization", ["component", "norm", "integral"])
@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("phase", ["real", "condon_shortley"])
def test_all_generated_degrees_actual_source_derivatives_and_group_action(
    normalization, normalize, phase, dtype, device
):
    # e3nn's SO(3) generators use the ambient construction dtype. The shared
    # autouse fixture restores it after this case, including failures.
    torch.set_default_dtype(dtype)
    vectors = _inputs(dtype, device).requires_grad_()
    model = SphericalHarmonics(
        l_max=8, normalization=normalization, normalize_input=normalize, phase=phase
    ).to(device=device, dtype=dtype)
    signs = vectors.new_tensor(
        [
            (-1) ** abs(m) if phase == "condon_shortley" else 1
            for degree in range(9)
            for m in range(-degree, degree + 1)
        ]
    )
    expected = (
        o3.spherical_harmonics(
            list(range(9)),
            vectors[:, [1, 2, 0]],
            normalize=normalize,
            normalization=normalization,
        )
        * signs
    )
    observed = model(vectors)
    for degree in range(9):
        block = slice(degree**2, (degree + 1) ** 2)
        _compare(
            expected[:, block],
            observed[:, block],
            f"SH degree {degree}",
            representation_axes=(-1,),
        )
    probe = torch.randn_like(expected)
    gradients = [
        torch.autograd.grad((y * probe).sum(), vectors, create_graph=True)[0]
        for y in (expected, observed)
    ]
    _compare(*gradients, "high degree SH input gradient", representation_axes=(-1,))
    for _ in range(3):
        direction = torch.randn_like(vectors)
        hvps = [
            torch.autograd.grad((g * direction).sum(), vectors, retain_graph=True)[0]
            for g in gradients
        ]
        _compare(
            *hvps, "high degree SH three HVP", second=True, representation_axes=(-1,)
        )

    basis = vectors.new_tensor([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    for improper in (False, True):
        rotation = symmetry.rotation_matrix(dtype=dtype, device=device)
        if improper:
            rotation = -rotation
        matrix = o3.Irreps.spherical_harmonics(8).D_from_matrix(
            (basis @ rotation @ basis.T).cpu()
        ).to(device)
        action = ((observed / signs) @ matrix.T) * signs
        _compare(
            action,
            model(vectors @ rotation.T),
            "all degree O(3) phase action",
            representation_axes=(-1,),
        )


@pytest.mark.unit
def test_high_degree_compiled_joint_jvp_and_three_hvps(dtype, device):
    vectors = _inputs(dtype, device)
    model = SphericalHarmonics(l_max=8).to(device=device, dtype=dtype)

    def source(value):
        return o3.spherical_harmonics(
            list(range(9)),
            value[:, [1, 2, 0]],
            normalize=True,
            normalization="component",
        )

    _joint(model, source, (vectors,), (-1,), ((-1,),), "all degree compiled SH")
