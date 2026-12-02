"""Radial unification contracts and reference comparisons.

Distances, basis values, parameters and all radial derivatives are invariant
SO(3)/O(3) scalars. Batch/edge permutations permute outputs and input
partials; parameter gradients are invariant. For vector-derived distances,
input gradients and Hessian-vector products transform as vectors. No graph
translation/ordering behavior is assigned to scalar kernels themselves.
"""

import ast
import math
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from equitorch.data.species import SpeciesTable

from equitorch import (
    RadialBasis,
    PolynomialCutoff,
    C3Cutoff,
    XPLORCutoff,
    InnerClamp,
    BridgingSwitch,
)
from equitorch.core.radial_functions import sinc
from equitorch.irreps import TransposeIrrepsLayout
from equitorch.tests.utils import symmetry


dtype = symmetry.dtype
device = symmetry.device
ROOT = Path(__file__).resolve().parents[4]


@lru_cache(None)
def reference_class(path, name):
    """Execute the actual standalone reference class, without backend package imports.

    Class bodies are unmodified. Only class decorators are omitted; env.DEVICE
    selects construction on CPU, followed by ordinary Module.to in each test.
    """
    filename = ROOT / path
    tree = ast.parse(filename.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    cls.decorator_list = []
    helpers = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "gaussian"
    ]
    for helper in helpers:
        helper.decorator_list = []
    module = ast.Module(body=[*helpers, cls], type_ignores=[])
    namespace = {
        "torch": torch,
        "nn": torch.nn,
        "env": SimpleNamespace(DEVICE="cpu"),
        "pi": math.pi,
        "_GLOBAL_DTYPE": torch.float64,
    }
    exec(compile(module, str(filename), "exec"), namespace)
    return namespace[name]


def derivatives(y, inputs, tangent):
    loss = y.square().sum() + y.sin().sum()
    first = torch.autograd.grad(loss, inputs, create_graph=True)
    second = torch.autograd.grad((first[0] * tangent).sum(), inputs)
    return first, second


def compare_derivatives(actual, expected, inputs, dtype):
    tol = (
        dict(atol=6e-4, rtol=8e-5)
        if dtype == torch.float32
        else dict(atol=2e-10, rtol=3e-10)
    )
    torch.testing.assert_close(actual, expected, **tol)
    tangent = torch.randn_like(inputs[0])
    for left, right in zip(
        derivatives(actual, inputs, tangent), derivatives(expected, inputs, tangent)
    ):
        for a, b in zip(left, right):
            torch.testing.assert_close(a, b, **tol)


@pytest.mark.parity
@pytest.mark.parametrize("kind", ["bessel_sin", "bessel_sinc"])
def test_bessel_zero_limits_and_mixed_derivatives(kind, dtype, device):
    layer = RadialBasis(4, 5.0, kind, trainable=True).to(dtype=dtype, device=device)
    r = torch.tensor(
        [0.0, 1e-9, 0.07, 0.3, 1.7], dtype=dtype, device=device, requires_grad=True
    )
    y = layer(r)
    torch.testing.assert_close(y[0], layer.amplitude * layer.frequencies)
    g = torch.autograd.grad(y.sum(), r, create_graph=True)[0]
    h = torch.autograd.grad(g.sum(), r, retain_graph=True)[0]
    torch.testing.assert_close(g[0], g.new_zeros(()))
    torch.testing.assert_close(
        h[0], -layer.amplitude * (layer.frequencies**3).sum() / 3
    )
    mixed = torch.autograd.grad(g.sum(), layer.frequencies)[0]
    assert torch.isfinite(mixed).all()
    r_zero = torch.zeros((), dtype=dtype, device=device, requires_grad=True)
    frequency_grad = torch.autograd.grad(layer(r_zero).sum(), layer.frequencies)[0]
    torch.testing.assert_close(
        frequency_grad, torch.full_like(frequency_grad, layer.amplitude)
    )
    raw = RadialBasis(4, 5.0, kind, zero_policy="undefined").to(
        dtype=dtype, device=device
    )
    assert torch.isnan(raw(r_zero)).all()


@pytest.mark.parity
def test_sinc_large_arguments_have_finite_gradients():
    x = torch.tensor([0.0, 1e-4, 0.1, 100.0, 1e7], requires_grad=True)
    y = sinc(x)
    g = torch.autograd.grad(y.sum(), x, create_graph=True)[0]
    h = torch.autograd.grad(g.sum(), x)[0]
    assert (
        torch.isfinite(y).all() and torch.isfinite(g).all() and torch.isfinite(h).all()
    )


@pytest.mark.parity
@pytest.mark.parametrize("start", [0, 1, 3])
def test_chebyshev_affine_scale_and_parameter_gradient(start, dtype, device):
    layer = RadialBasis(
        5, 5.0, "chebyshev", True, input_scale=0.7, input_shift=0.2, order_start=start
    ).to(dtype=dtype, device=device)
    r = torch.tensor([-0.3, 0.25, 0.9], dtype=dtype, device=device, requires_grad=True)
    # cos(n acos(x)) is an independent oracle within [-1,1].
    expected = torch.cos(
        (r * layer.scale + 0.2).acos().unsqueeze(-1)
        * torch.arange(start, start + 5, dtype=dtype, device=device)
    )
    compare_derivatives(layer(r), expected, (r, layer.scale), dtype)
    assert torch.autograd.grad(layer(r).sum(), layer.scale)[0].square() > 0


@pytest.mark.parity
@pytest.mark.parametrize("kind", ["bessel_sin", "gaussian", "chebyshev"])
def test_radial_vector_gradient_and_hessian(kind, dtype, device):
    layer = RadialBasis(4, 5.0, kind).to(dtype=dtype, device=device)
    vectors = torch.randn(5, 3, dtype=dtype, device=device)
    tangent = torch.randn_like(vectors)
    rotation = symmetry.rotation_matrix(dtype=dtype, device=device)

    def calculate(x, v):
        x = x.detach().requires_grad_(True)
        y = layer(x.norm(dim=-1))
        g = torch.autograd.grad(y.square().sum(), x, create_graph=True)[0]
        h = torch.autograd.grad((g * v).sum(), x)[0]
        return y, g, h

    first = calculate(vectors, tangent)
    second = calculate(vectors @ rotation.T, tangent @ rotation.T)
    symmetry.assert_equivariant(first[0], second[0])
    for a, b in zip(first[1:], second[1:]):
        symmetry.assert_equivariant(a @ rotation.T, b)


SEZM = "references/deepmd-kit/deepmd/pt/model/descriptor/sezm_nn/radial.py"


@pytest.mark.parity
@pytest.mark.parametrize("exponent", [1, 5, 7, 9])
def test_c3_reference_exponents_and_third_derivatives(exponent, dtype, device):
    original = reference_class(SEZM, "C3CutoffEnvelope")(5.0, exponent, dtype=dtype).to(
        device
    )
    ours = C3Cutoff(5.0, p=exponent).to(dtype=dtype, device=device)
    r = torch.tensor(
        [-0.2, 0.0, 0.25, 2.0, 4.9, 5.0, 5.2],
        dtype=dtype,
        device=device,
        requires_grad=True,
    )
    a, b = ours(r), original(r)
    tol = (
        dict(atol=2e-4, rtol=4e-4)
        if dtype == torch.float32
        else dict(atol=1e-11, rtol=1e-10)
    )
    for order in range(4):
        torch.testing.assert_close(a, b, **tol)
        if order < 3:
            a = torch.autograd.grad(a.sum(), r, create_graph=True)[0]
            b = torch.autograd.grad(b.sum(), r, create_graph=True)[0]
    assert ours(r)[-2:].count_nonzero() == 0


@pytest.mark.parity
@pytest.mark.parametrize("name", ["InnerClamp", "BridgingSwitch"])
def test_sezm_scalar_switch_reference(name, dtype, device):
    cls = InnerClamp if name == "InnerClamp" else BridgingSwitch
    ours, original = cls(1.0, 3.0), reference_class(SEZM, name)(1.0, 3.0)
    r = torch.tensor(
        [-0.2, 0.0, 1.0, 1.1, 2.0, 2.9, 3.0, 4.0],
        dtype=dtype,
        device=device,
        requires_grad=True,
    )
    a, b = ours(r), original(r)
    for order in range(4):
        torch.testing.assert_close(
            a,
            b,
            atol=3e-4 if dtype == torch.float32 else 2e-11,
            rtol=1e-4 if dtype == torch.float32 else 2e-11,
        )
        if order < 3:
            a = torch.autograd.grad(a.sum(), r, create_graph=True)[0]
            b = torch.autograd.grad(b.sum(), r, create_graph=True)[0]


@pytest.mark.parity
def test_cutoff_raw_polynomials_and_xplor_support():
    from equitorch.nn.models.ggnn.edge_embedding import (
        PolynomialCutoff as GGPolynomial,
        XPLORCutoff as GGXPLOR,
    )

    r = torch.tensor([0.0, 3.0, 4.5, 5.0, 6.0], dtype=torch.float64)
    torch.testing.assert_close(
        PolynomialCutoff(5.0, truncate=False)(r), GGPolynomial(5.0)(r)
    )
    torch.testing.assert_close(
        XPLORCutoff(3.0, 5.0, truncate=False)(r), GGXPLOR(5.0, 3.0)(r)
    )
    assert PolynomialCutoff(5.0)(r)[-1] == 0 and XPLORCutoff(3.0, 5.0)(r)[-1] == 0
    assert GGPolynomial(5.0)(r)[-1] != 0 and GGXPLOR(5.0, 3.0)(r)[-1] != 0


@pytest.mark.parity
@pytest.mark.parametrize("family", ["ev2", "ev3", "uma"])
def test_shared_gaussian_reference_and_all_gradients(family, dtype, device):
    paths = {
        "ev2": "references/equiformer_v2/nets/equiformer_v2/gaussian_rbf.py",
        "ev3": "references/equiformer_v3/experimental/models/equiformer_v3/radial_function.py",
        "uma": "references/fairchem/src/fairchem/core/models/uma/nn/radial.py",
    }
    if family == "ev2":
        from equitorch.nn.models.equiformer_v2.gaussian_rbf import (
            GaussianRadialBasisLayer as Gaussian,
        )

        original = reference_class(paths[family], "GaussianRadialBasisLayer")
        args = (5, 5.0)
    else:
        if family == "ev3":
            from equitorch.nn.models.equiformer_v3.radial_function import (
                GaussianSmearing as Gaussian,
            )
        else:
            from equitorch.nn.models.fairchem.radial import GaussianSmearing as Gaussian
        original = reference_class(paths[family], "GaussianSmearing")
        args = (-1.0, 5.0, 5, 1.7)
    ours, ref = (
        Gaussian(*args).to(dtype=dtype, device=device),
        original(*args).to(dtype=dtype, device=device),
    )
    if family == "ev2":
        ref.load_state_dict(ours.state_dict())
    r = torch.tensor(
        [0.0, 0.3, 1.7, 4.8], dtype=dtype, device=device, requires_grad=True
    )
    if family == "ev2":
        # Use reference parameter aliases for both graphs to compare chain derivatives.
        from torch.func import functional_call

        params = dict(ours.named_parameters())
        expected = functional_call(ref, params, (r,))
        compare_derivatives(ours(r), expected, (r, *params.values()), dtype)
    else:
        compare_derivatives(ours(r), ref(r), (r,), dtype)
        assert ("offset" in ours.state_dict()) == (family == "ev3")


@pytest.mark.parity
@pytest.mark.parametrize("name", ["AgnesiTransform", "SoftTransform", "ZBLBasis"])
def test_mace_physical_scalar_compositions(name, dtype, device):
    from equitorch.tests.utils import mace as tm
    from mace.modules import radial as ref_radial
    from equitorch.nn.models.mace import radial as eqt_radial

    with tm.default_dtype(dtype):
        ours = getattr(eqt_radial, name)(trainable=True).to(device)
        ref = getattr(ref_radial, name)(trainable=True).to(device)
    torch.testing.assert_close(ours.covalent_radii, ref.covalent_radii)
    ours.load_state_dict(ref.state_dict())
    r = torch.tensor(
        [[0.7], [1.2], [1.7], [2.2]], dtype=dtype, device=device, requires_grad=True
    )
    attrs = torch.eye(3, dtype=dtype, device=device)
    edges = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], device=device)
    numbers = torch.tensor([1, 6, 8], device=device)
    from torch.func import functional_call

    params = dict(ours.named_parameters())
    expected = functional_call(ref, params, (r, attrs, edges, numbers))
    compare_derivatives(
        ours(r, attrs, edges, numbers), expected, (r, *params.values()), dtype
    )


@pytest.mark.parity
@pytest.mark.parametrize("kind", ["bessel", "gaussian", "chebyshev"])
@pytest.mark.parametrize("transform", ["None", "Agnesi", "Soft"])
def test_mace_radial_embedding_reference(kind, transform, dtype, device):
    from equitorch.tests.utils import mace as tm

    with tm.default_dtype(dtype):
        ours = tm.EqtRadialEmbeddingBlock(
            5.0, 5, 6, radial_type=kind, distance_transform=transform
        ).to(device)
        ref = tm.RefRadialEmbeddingBlock(
            5.0, 5, 6, radial_type=kind, distance_transform=transform
        ).to(device)
    r = torch.tensor(
        [[0.3], [1.0], [2.0], [4.0]], dtype=dtype, device=device, requires_grad=True
    )
    attrs = torch.eye(3, dtype=dtype, device=device)
    edges = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], device=device)
    numbers = torch.tensor([1, 6, 8], device=device)
    a, _ = ours(r, attrs, edges, numbers)
    b, _ = ref(r, attrs, edges, numbers)
    compare_derivatives(a, b, (r,), dtype)


@pytest.mark.parity
@pytest.mark.compile
@pytest.mark.parametrize("kind", ["bessel_sin", "gaussian", "chebyshev"])
def test_radial_compile_and_state(kind, dtype, device):
    layer = RadialBasis(5, 5.0, kind, True).to(dtype=dtype, device=device)
    other = RadialBasis(5, 5.0, kind, True).to(dtype=dtype, device=device)
    other.load_state_dict(layer.state_dict(), strict=True)
    r = torch.tensor(
        [0.0, 0.1, 1.0, 4.0], dtype=dtype, device=device, requires_grad=True
    )
    torch.testing.assert_close(layer(r), other(r))
    # Each dtype/device/basis is an independent compilation contract.
    torch._dynamo.reset()
    compiled = torch.compile(layer, fullgraph=True)
    a, b = layer(r), compiled(r)
    torch.testing.assert_close(a, b)
    for x, y in zip(
        torch.autograd.grad(a.square().sum(), (r, *layer.parameters())),
        torch.autograd.grad(b.square().sum(), (r, *layer.parameters())),
    ):
        torch.testing.assert_close(
            x,
            y,
            atol=1e-4 if dtype == torch.float32 else 1e-10,
            rtol=1e-4 if dtype == torch.float32 else 1e-10,
        )


@pytest.mark.parity
@pytest.mark.parametrize(
    "kind,transform,pair",
    [
        ("bessel", "None", True),
        ("bessel", "Agnesi", False),
        ("bessel", "Soft", True),
        ("gaussian", "None", False),
        ("gaussian", "Agnesi", True),
        ("gaussian", "Soft", False),
        ("chebyshev", "None", False),
        ("chebyshev", "Agnesi", True),
        ("chebyshev", "Soft", True),
    ],
)
def test_mace_radial_variants_converted_network(kind, transform, pair, dtype, device):
    from equitorch.tests.utils import mace as tm
    from equitorch.convert.models.mace import (
        convert_atomic_data,
        model_input,
        reference_input,
        convert_output,
    )

    cfg = tm.default_cfg(
        num_elements=3,
        num_layers=1,
        l_max=1,
        num_features=3,
        num_bessel=4,
        correlation=2,
        radial_MLP=[5],
    )
    cfg.update(
        radial_type=kind,
        distance_transform=transform,
        pair_repulsion=pair,
        atomic_numbers=[1, 6, 8],
    )
    with tm.default_dtype(dtype):
        ref = tm.build_reference_model(cfg).to(device)
        ours = tm.build_eqt_model(cfg).to(device)
    _, missing, unexpected = tm.convert_and_load(ref, ours)
    assert not unexpected
    assert not any(
        "pair_repulsion_fn" in key
        or "distance_transform" in key
        or ".bessel_fn." in key
        for key in missing
    )
    frame = {
        "pos": torch.tensor(
            [[0.0, 0.0, 0.0], [0.7, 0.1, 0.2], [0.1, 0.8, 0.3]], dtype=dtype
        ),
        "atomic_numbers": torch.tensor([1, 6, 8]),
    }
    data = model_input(
        convert_atomic_data(frame, r_max=5.0, species=SpeciesTable((1,6,8)), dtype=dtype)
    )
    data = {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in data.items()
    }
    data["pos"] = data["pos"].detach().requires_grad_(True)
    ref_data = reference_input(data)
    out_ref = ref(
        ref_data,
        training=True,
        compute_force=True,
        compute_virials=False,
        compute_stress=False,
    )
    out = convert_output(
        ours(dict(data)), node_feats_layout=TransposeIrrepsLayout.from_segments(
            ours.force_out.func.node_feats_segments, device=data["pos"].device
        )
    )
    tol = (
        dict(atol=3e-4, rtol=3e-4)
        if dtype == torch.float32
        else dict(atol=2e-9, rtol=2e-9)
    )
    torch.testing.assert_close(out["energy"], out_ref["energy"], **tol)
    symmetry.assert_equivariant(out["forces"], out_ref["forces"], **tol)
    torch.testing.assert_close(out["contributions"], out_ref["contributions"], **tol)
    tangent = torch.randn_like(data["pos"])

    def grad_hvp(energy):
        grad = torch.autograd.grad(energy.sum(), data["pos"], create_graph=True)[0]
        return grad, torch.autograd.grad((grad * tangent).sum(), data["pos"])[0]

    a, b = grad_hvp(out["energy"]), grad_hvp(out_ref["energy"])
    for actual, expected in zip(a, b):
        symmetry.assert_equivariant(
            actual,
            expected,
            atol=8e-3 if dtype == torch.float32 else 2e-8,
            rtol=8e-4 if dtype == torch.float32 else 2e-8,
        )


@pytest.mark.parity
@pytest.mark.parametrize("family", ["ev2", "ev3", "uma"])
def test_shared_radial_mlp_reference(family, dtype, device):
    if family == "ev2":
        from equitorch.nn.models.equiformer_v2.radial_function import RadialFunction as MLP

        ref = reference_class(
            "references/equiformer_v2/nets/equiformer_v2/radial_function.py",
            "RadialFunction",
        )
    elif family == "ev3":
        from equitorch.nn.models.equiformer_v3.radial_function import RadialFunction as MLP

        ref = reference_class(
            "references/equiformer_v3/experimental/models/equiformer_v3/radial_function.py",
            "RadialFunction",
        )
    else:
        from equitorch.nn.models.fairchem.radial import RadialMLP as MLP

        ref = reference_class(
            "references/fairchem/src/fairchem/core/models/uma/nn/radial.py", "RadialMLP"
        )
    kwargs = {"use_expand": False} if family == "ev3" else {}
    ours, original = (
        MLP([3, 5, 7, 4], **kwargs).to(dtype=dtype, device=device),
        ref([3, 5, 7, 4], **kwargs).to(dtype=dtype, device=device),
    )
    from torch.func import functional_call

    inputs = torch.randn(5, 3, dtype=dtype, device=device, requires_grad=True)
    params = dict(ours.named_parameters())
    expected = functional_call(original, params, (inputs,))
    compare_derivatives(ours(inputs), expected, (inputs, *params.values()), dtype)


@pytest.mark.parity
@pytest.mark.parametrize("span", [0, 3, 6])
def test_allegro_spline_shared_kernel(span, dtype, device):
    from equitorch.nn.models.allegro.spline import PerClassSpline

    original = reference_class(
        "references/allegro/allegro/nn/spline.py", "PerClassSpline"
    )
    ours = PerClassSpline(3, 4, 6, span, dtype=dtype).to(device)
    ref = original(3, 4, 6, span, dtype=dtype).to(device)
    from torch.func import functional_call

    x = torch.tensor(
        [[-0.2], [0.0], [0.17], [0.49], [1.0], [1.2]],
        dtype=dtype,
        device=device,
        requires_grad=True,
    )
    classes = torch.tensor([0, 1, 2, 2, 1, 0], device=device)
    params = dict(ours.named_parameters())
    expected = functional_call(ref, params, (x, classes))
    compare_derivatives(ours(x, classes), expected, (x, *params.values()), dtype)


@pytest.mark.parity
def test_radial_invalid_configuration_and_current_signature():
    for kwargs in (
        {"num_basis": 0},
        {"num_basis": True},
        {"num_basis": 3, "r_cut": 0.0},
        {"num_basis": 3, "r_cut": float("nan")},
        {"num_basis": 3, "order_start": -1},
        {"num_basis": 3, "kind": "gaussian", "gaussian_width": [-1.0, 1.0, 2.0]},
        {"num_basis": 3, "kind": "gaussian", "gaussian_width": torch.ones(2)},
        {"num_basis": 3, "zero_policy": "clamp"},
    ):
        with pytest.raises(ValueError):
            RadialBasis(**kwargs)
    for kwargs in ({"basis_type": "bessel_sin"}, {"r_shift": 0.5}):
        with pytest.raises(TypeError):
            RadialBasis(3, **kwargs)
    for cls in (PolynomialCutoff, C3Cutoff):
        for p in (0, -1, 1.5, True):
            with pytest.raises(ValueError):
                cls(5.0, p=p)
    for cls in (InnerClamp, BridgingSwitch):
        with pytest.raises(ValueError):
            cls(3.0, 1.0)
    with pytest.raises(ValueError):
        XPLORCutoff(5.0, 3.0)
