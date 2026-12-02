"""Zero-dimensional representation spaces and angular constructor limits.

An empty representation has no transforming components. Features and packed
matrix coordinates are empty dual spaces; their gradients/HVPs keep the exact
declared empty shapes. Quaternion/Euler/vector coordinates retain their normal
geometric meaning, but the empty representation has structural zero responses.
Nonempty L=0 values are compared with actual e3nn scalar harmonics. Empty spaces
use the unique zero-dimensional linear map, not a fabricated source forward.
"""

import copy

import pytest
import torch
from e3nn import o3

from equitorch import (
    Irreps,
    ChanneledIrreps,
    RepresentationAction,
    RepresentationMatrix,
    SphericalHarmonics,
)
from equitorch.core.wigner_d import WignerD
from equitorch.core.rotation import (
    representation_from_eulers,
    representation_from_quaternion,
    representation_from_matrix,
    representation_from_vector,
)
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.contract
@pytest.mark.parametrize("channels", [None, 1, 3])
@pytest.mark.parametrize("global_matrix", [False, True])
def test_empty_action_preserves_axes_and_joint_three_hvps(
    channels, global_matrix, dtype, device
):
    spec = Irreps([]) if channels is None else ChanneledIrreps(Irreps([]), channels)
    module = RepresentationAction(spec)
    shape = (2, 3, 0) if channels is None else (2, 3, 0, channels)
    x = torch.empty(shape, dtype=dtype, device=device, requires_grad=True)
    matrix = torch.empty(
        (0,) if global_matrix else (3, 0),
        dtype=dtype,
        device=device,
        requires_grad=True,
    )
    output = module(x, matrix)
    assert (
        output.shape == x.shape and output.dtype == dtype and output.device == x.device
    )
    assert output.numel() == 0
    gradients = torch.autograd.grad(
        output.square().sum(), (x, matrix), create_graph=True
    )
    assert [g.shape for g in gradients] == [x.shape, matrix.shape]
    for _ in range(3):
        hvp = torch.autograd.grad(
            sum(g.sum() for g in gradients), (x, matrix), retain_graph=True
        )
        assert [value.shape for value in hvp] == [x.shape, matrix.shape]
        assert all(value.numel() == 0 for value in hvp)
    with pytest.raises(ValueError, match="trailing shape"):
        module(
            torch.empty(2, 3, 1)
            if channels is None
            else torch.empty(2, 3, 1, channels),
            matrix,
        )
    with pytest.raises(ValueError, match="trailing shape"):
        module(x, torch.empty(1, device=device))


@pytest.mark.contract
def test_empty_matrix_builders_all_current_input_formats(dtype, device):
    empty = Irreps("0x1o+0x2e")
    builder = RepresentationMatrix(empty).to(device)
    q = torch.tensor(
        [[1.0, 0, 0, 0], [0.0, 1, 0, 0]], dtype=dtype, device=device, requires_grad=True
    )
    matrix = torch.eye(3, dtype=dtype, device=device).repeat(2, 1, 1).requires_grad_()
    vector = torch.tensor(
        [[0.0, 0, 1.0], [0.0, 1.0, 0.0]], dtype=dtype, device=device, requires_grad=True
    )
    angles = torch.randn(2, 3, dtype=dtype, device=device, requires_grad=True)
    calls = [
        (lambda: builder.from_quaternion(q), q),
        (lambda: WignerD(0, empty).to(device)(q), q),
        (lambda: representation_from_quaternion(empty, q), q),
        (lambda: builder(matrix), matrix),
        (lambda: representation_from_matrix(empty, matrix), matrix),
        (lambda: builder.from_vector(vector), vector),
        (lambda: representation_from_vector(empty, vector), vector),
        (lambda: builder.from_eulers(*angles.unbind(-1)), angles),
        (lambda: representation_from_eulers(empty, *angles.unbind(-1)), angles),
    ]
    for call, variable in calls:
        output = call()
        assert (
            output.shape == (2, 0)
            and output.dtype == dtype
            and output.device == variable.device
        )
        gradient = torch.autograd.grad(output.square().sum(), variable)[0]
        assert gradient.shape == variable.shape and gradient.norm() == 0
    for inverse in (False, True):
        for flat in (False, True):
            result = RepresentationMatrix(
                empty, mmax=0, inverse=inverse, flat=flat
            ).to(device)(matrix)
            assert result.shape == ((2, 0) if flat else (2, 0, 0))


@pytest.mark.contract
@pytest.mark.parametrize("value", [True, False, -1, 1.0, 1.5])
def test_angular_limit_rejection_is_uniform(value):
    for create in (
        lambda: WignerD(value),
        lambda: SphericalHarmonics(value),
        lambda: SphericalHarmonics(value, evaluation="legendre"),
    ):
        with pytest.raises(ValueError, match="nonnegative integer"):
            create()
    for spec in (Irreps([]), Irreps("1x0e+1x1o")):
        with pytest.raises(ValueError, match="nonnegative integer"):
            RepresentationMatrix(spec, mmax=value)


@pytest.mark.contract
def test_wigner_declared_degree_must_cover_output_blocks():
    with pytest.raises(ValueError, match="exceeds"):
        WignerD(1, Irreps("1x2e"))
    assert WignerD(3, Irreps("1x1o")).dim_flat == 9


@pytest.mark.contract
@pytest.mark.parametrize("normalization", ["component", "norm", "integral"])
def test_zero_degree_nonempty_harmonics_still_match_actual_source(
    normalization, dtype, device
):
    x = torch.randn(4, 3, dtype=dtype, device=device)
    expected = o3.spherical_harmonics(
        0, x[:, [1, 2, 0]], normalize=True, normalization=normalization
    )
    _compare(
        expected,
        SphericalHarmonics(0, normalization)(x),
        "actual L0 harmonics",
        representation_axes=(-1,),
    )


@pytest.mark.contract
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.parametrize("channels", [None, 1, 3])
def test_empty_action_cuda_fullgraph_reload_and_gradients(channels, dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    spec = Irreps([]) if channels is None else ChanneledIrreps(Irreps([]), channels)
    module = RepresentationAction(spec)
    restored = copy.deepcopy(module)
    restored.load_state_dict(module.state_dict())
    compiled = torch.compile(restored, fullgraph=True)
    shape = (2, 3, 0) if channels is None else (2, 3, 0, channels)
    x = torch.empty(shape, dtype=dtype, device="cuda", requires_grad=True)
    matrix = torch.empty(3, 0, dtype=dtype, device="cuda", requires_grad=True)
    output = compiled(x, matrix)
    assert output.shape == x.shape and output.numel() == 0
    gradients = torch.autograd.grad(output.square().sum(), (x, matrix))
    assert [g.shape for g in gradients] == [x.shape, matrix.shape]
