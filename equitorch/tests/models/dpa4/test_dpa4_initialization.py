"""Actual SeZM initialization, radial arithmetic and geometry contracts.

Radial/environment/charge-spin values are invariant scalars. Zonal coefficients
and geometric seeds transform as SO(3) irreps; C and categorical types are fixed.
Edge/node permutations transport graph indices and outputs, translations cancel
in position differences. For scalar losses gradients are covariant, Hessians
transform on both input indices, and weight coordinates remain invariant.
Quaternions use an edge-dependent gauge: compare full source matrices/derivatives
in that gauge, not quaternion components as Cartesian vectors.
"""

import copy
from functools import partial
from types import SimpleNamespace

import pytest
import torch

from equitorch.convert.models.dpa4 import from_reference, convert_weights
from equitorch.data import prepare_conditions
from equitorch.convert.base.report import ConversionError
from equitorch.irreps import Irreps
from equitorch.core.radials import RadialBasis
from equitorch.core.rotation import build_edge_quaternion, _rectangular_from_flat
from equitorch.core.wigner_d import WignerD
from equitorch.tests.utils.metrics import (
    _source,
    _check as _module_check,
    _compare,
    _record_metrics,  # noqa: F401 - autouse metrics fixture
)
from equitorch.tests.utils import symmetry

from equitorch.tests.utils.initialization import (
    _initialization_rng as _initialization_rng,
)

dtype, device = symmetry.dtype, symmetry.device
_check = partial(_module_check, input_hvp_projections=3)


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("kind", ["bessel", "gaussian"])
@pytest.mark.parametrize("promoted", [False, True])
def test_original_radial_basis(kind, promoted, dtype, device):
    construction = torch.float32 if promoted else dtype
    source = (
        _source("radial")
        .RadialBasis(4.237, basis_type=kind, n_radial=4, exponent=7, dtype=construction)
        .to(device=device, dtype=dtype)
    )
    source.adam_freqs.requires_grad_(True)
    target, report = from_reference(source)
    assert report.complete
    assert len(list(source.parameters())) == len(list(target.parameters())) == 1
    distances = torch.tensor(
        [0.07, 0.47, 1.28, 3.91, 4.237, 4.6], dtype=dtype, device=device
    )
    _check(
        source,
        target,
        report,
        distances[:, None, None, None],
        reference_call=lambda m, x: m(x[:, 0, 0])[:, None, None, :],
        target_call=lambda m, x: m(x[:, 0, 0, 0])[:, None, None, :],
    )
    assert dict(target.basis.named_parameters()).keys() == {
        "frequencies" if kind == "bessel" else "centers"
    }
    fresh, _ = from_reference(source)
    fresh.load_state_dict(target.state_dict())
    _compare(
        target(distances)[:, None, None], fresh(distances)[:, None, None], "checkpoint"
    )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "bias,residual,timestep", [(False, False, False), (True, True, True)]
)
def test_original_scalar_layer(bias, residual, timestep, dtype, device):
    # The actual DeepMD class is imported by the source radial module.
    source = (
        _source("radial")
        .MLPLayer(
            3,
            6,
            bias=bias,
            resnet=residual,
            use_timestep=timestep,
            activation_function="silu",
            precision="float64" if dtype == torch.float64 else "float32",
        )
        .to(device)
    )
    if source.bias is not None:
        source.bias.requires_grad_(False)
    target, report = from_reference(source)
    _check(source, target, report, torch.randn(4, 2, 1, 3, dtype=dtype, device=device))


@pytest.mark.model
@pytest.mark.parity
def test_original_radial_mlp(dtype, device):
    source = (
        _source("radial")
        .RadialMLP([4, 6, 9], dtype=dtype, activation_function="gelu")
        .to(device)
    )
    source.net[1].adam_scale.requires_grad_(False)
    target, report = from_reference(source)
    _check(source, target, report, torch.randn(5, 1, 1, 4, dtype=dtype, device=device))
    assert not target[1].weight.requires_grad


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("padding", [False, True])
def test_original_type_embedding_preserves_padding_gradient(padding, dtype, device):
    source = (
        _source("embedding")
        .SeZMTypeEmbedding(
            ntypes=3, embed_dim=4, dtype=dtype, trainable=True, padding=padding
        )
        .to(device)
    )
    target, report = from_reference(source)
    indices = torch.tensor([0, 2, 3 if padding else 1, 0], device=device)
    a, b = source(indices), target(indices)
    _compare(a[:, None, None], b[:, None, None], "type_lookup")
    ga = torch.autograd.grad(a.sum(), source.adam_type_embedding)[0]
    gb = torch.autograd.grad(b.sum(), target.weight)[0]
    _compare(ga[:, None, None], gb[:, None, None], "table_gradient")
    if padding:
        assert torch.count_nonzero(gb[-1]) == 4  # source padding row is learned
    assert report.complete and target.padding_idx is None


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("degree", [0, 2, 3])
@pytest.mark.parametrize("weighted", [False, True])
def test_original_geometric_seed(degree, weighted, dtype, device):
    source = (
        _source("embedding")
        .GeometricInitialEmbedding(lmax=degree, channels=3, dtype=dtype)
        .to(device)
    )
    target, report = from_reference(source)
    E, N, D = 6, 4, (degree + 1) ** 2
    edges = torch.tensor([[0, 1, 2, 3, 0, 2], [1, 2, 1, 0, 3, 3]], device=device)
    inv = torch.rand(N, 1, 1, dtype=dtype, device=device) + 0.5
    weight = torch.rand(E, 1, dtype=dtype, device=device) if weighted else None

    def rc(m, x):
        zonal, radial = x[:, : D - 1, 0, 0], x[:, D - 1 :, 0]
        cache = SimpleNamespace(
            edge_vec=x.new_zeros(E, 3),
            dst=edges[1],
            inv_sqrt_deg=inv,
            edge_src_gate=weight,
        )
        return m(
            n_nodes=N, edge_cache=cache, radial_feat=radial, zonal_coupling=zonal
        ).unsqueeze(2)

    def tc(m, x):
        return m(
            x[:, : D - 1, 0, 0], x[:, D - 1 :, 0], edges, inv, source_weight=weight
        ).unsqueeze(2)

    x = torch.randn(E, D - 1 + degree, 1, 3, dtype=dtype, device=device)
    if degree:
        _check(source, target, report, x, reference_call=rc, target_call=tc)
    else:
        _compare(rc(source, x), tc(target, x), "scalar_only_seed")
    assert report.complete


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("weighted,bias", [(False, False), (True, True)])
def test_original_environment_seed(weighted, bias, dtype, device):
    source = (
        _source("embedding")
        .EnvironmentInitialEmbedding(
            ntypes=3,
            n_radial=4,
            channels=3,
            embed_dim=6,
            axis_dim=2,
            type_dim=2,
            hidden_dim=5,
            mlp_bias=bias,
            activation_function="silu",
            dtype=dtype,
            trainable=True,
        )
        .to(device)
    )
    with torch.no_grad():
        source.output_proj.matrix.normal_(
            std=0.2
        )  # avoid zero-init hiding the whole path
    source.g_layer1.matrix.requires_grad_(False)
    target, report = from_reference(source)
    N, E = 4, 6
    edges = torch.tensor([[0, 1, 2, 3, 0, 2], [1, 2, 1, 0, 3, 3]], device=device)
    types = torch.tensor([0, 1, 2, 3], device=device)
    inv = torch.rand(N, 1, 1, dtype=dtype, device=device) + 0.5
    weight = torch.rand(E, 1, dtype=dtype, device=device) if weighted else None

    def rc(m, x):
        cache = SimpleNamespace(
            src=edges[0],
            dst=edges[1],
            edge_vec=x[:, 0, 0, :3],
            edge_rbf=x[:, 0, 0, 3:7],
            edge_env=x[:, 0, 0, 7:],
            inv_sqrt_deg=inv,
            edge_src_gate=weight,
        )
        return m(edge_cache=cache, atype_flat=types, n_nodes=N)[:, None, None]

    def tc(m, x):
        return m(
            x[:, 0, 0, :3],
            x[:, 0, 0, 3:7],
            x[:, 0, 0, 7:],
            types,
            edges,
            inv,
            source_weight=weight,
        )[:, None, None]

    x = torch.randn(E, 1, 1, 8, dtype=dtype, device=device)
    x[..., :3] += 1
    _check(source, target, report, x, reference_call=rc, target_call=tc)
    rotation = symmetry.rotation_matrix(dtype=dtype, device=device)
    rotated = x.clone()
    rotated[..., :3] = x[..., :3] @ rotation.T
    _compare(tc(target, x), tc(target, rotated), "environment_rotation")
    permutation = torch.tensor([4, 1, 5, 0, 3, 2], device=device)
    permuted = target(
        x[permutation, 0, 0, :3],
        x[permutation, 0, 0, 3:7],
        x[permutation, 0, 0, 7:],
        types,
        edges[:, permutation],
        inv,
        source_weight=None if weight is None else weight[permutation],
    )
    _compare(tc(target, x), permuted[:, None, None], "environment_edge_permutation")


@pytest.mark.model
@pytest.mark.parity
def test_original_charge_spin(dtype, device):
    source = (
        _source("embedding")
        .ChargeSpinEmbedding(
            embed_dim=3, activation_function="gelu", dtype=dtype, trainable=True
        )
        .to(device)
    )
    target, report = from_reference(source)
    conditions = torch.tensor([[-2, 0], [3, 1], [0, 2]], device=device)
    canonical = prepare_conditions(
        {"charge": conditions[:, 0], "spin": conditions[:, 1]}, target.condition_specs,
        num_nodes=0, num_graphs=conditions.shape[0], device=device, dtype=dtype,
    )
    # The variable is a continuous multiplier of categorical output, allowing
    # source-coordinate parameter HVP/mixed checks without categorical gradients.
    _check(
        source,
        target,
        report,
        torch.randn(3, 1, 1, 3, dtype=dtype, device=device),
        reference_call=lambda m, x: m(conditions)[:, None, None] * x,
        target_call=lambda m, x: m(canonical)[:, None, None] * x,
    )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("degree", [1, 2, 3, 4])
def test_original_smoothed_quaternion_wigner(degree, dtype, device):
    source = _source("wignerd")
    eps = 0.03  # expose normalization differences which tiny default eps conceals
    reference = source.WignerDCalculator(lmax=degree, eps=eps, dtype=dtype).to(device)
    # Source pairs (3,4), (5,6), ... and lifts the odd block by ||q||².
    powers = tuple(
        int(d >= 3 and d % 2 == 1 and d < degree and d < 10) for d in range(degree + 1)
    )
    target = WignerD(
        degree, normalization="epsilon", epsilon=eps, norm_powers=powers
    ).to(device)
    irreps = Irreps([(1, (d, None)) for d in range(degree + 1)])
    vectors = torch.tensor(
        [[0.3, 0.4, 1.0], [1.0, -0.2, -0.7], [0.02, 0.01, 2.0]],
        dtype=dtype,
        device=device,
        requires_grad=True,
    )
    distances = (vectors.square().sum(-1, keepdim=True) + eps**2).sqrt()
    a = source.build_edge_quaternion(vectors, edge_len=distances, eps=eps)
    b = build_edge_quaternion(vectors, edge_len=distances, eps=eps)
    _compare(a[:, None, None], b[:, None, None], "quaternion")
    expected = reference(a)[0]
    actual = _rectangular_from_flat(
        irreps, target(b * b.new_tensor([1, 1, -1, -1])), degree, False
    )
    _compare(
        expected[:, :, None],
        actual[:, :, None],
        "smoothed_Wigner",
        representation_axes=(-3, -1),
    )
    probe = torch.randn_like(actual)
    ga = torch.autograd.grad((expected * probe).sum(), vectors, create_graph=True)[0]
    gb = torch.autograd.grad((actual * probe).sum(), vectors, create_graph=True)[0]
    _compare(ga[:, :, None, None], gb[:, :, None, None], "geometry_gradient")
    for _ in range(3):
        direction = torch.randn_like(vectors)
        ha = torch.autograd.grad((ga * direction).sum(), vectors, retain_graph=True)[0]
        hb = torch.autograd.grad((gb * direction).sum(), vectors, retain_graph=True)[0]
        _compare(
            ha[:, :, None, None], hb[:, :, None, None], "geometry_HVP", second=True
        )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("degree", [2, 4])
def test_smoothed_wigner_axis_and_zero_derivatives(degree, dtype, device):
    source = (
        _source("wignerd")
        .WignerDCalculator(lmax=degree, eps=0.03, dtype=dtype)
        .to(device)
    )
    powers = tuple(int(d == 3 and degree >= 4) for d in range(degree + 1))
    target = WignerD(
        degree, normalization="epsilon", epsilon=0.03, norm_powers=powers
    ).to(device)
    spec = Irreps([(1, (d, None)) for d in range(degree + 1)])
    q = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.7, 1e-14, 0.0, 0.5],
        ],
        dtype=dtype,
        device=device,
        requires_grad=True,
    )
    a = source(q)[0]
    b = _rectangular_from_flat(
        spec, target(q * q.new_tensor([1, 1, -1, -1])), degree, False
    )
    _compare(a[:, :, None], b[:, :, None], "axis_Wigner", representation_axes=(-3, -1))
    probe = torch.randn_like(a)
    ga = torch.autograd.grad((a * probe).sum(), q, create_graph=True)[0]
    gb = torch.autograd.grad((b * probe).sum(), q, create_graph=True)[0]
    _compare(ga[:, None, None], gb[:, None, None], "axis_quaternion_gradient")
    for _ in range(3):
        direction = torch.randn_like(q)
        ha = torch.autograd.grad((ga * direction).sum(), q, retain_graph=True)[0]
        hb = torch.autograd.grad((gb * direction).sum(), q, retain_graph=True)[0]
        _compare(
            ha[:, None, None], hb[:, None, None], "axis_quaternion_HVP", second=True
        )


@pytest.mark.model
@pytest.mark.parity
def test_initial_seeds_empty_edges(dtype, device):
    embedding = _source("embedding")
    source = embedding.EnvironmentInitialEmbedding(
        ntypes=3,
        n_radial=4,
        channels=3,
        embed_dim=6,
        axis_dim=2,
        type_dim=2,
        hidden_dim=5,
        mlp_bias=True,
        dtype=dtype,
        trainable=True,
    ).to(device)
    target, _ = from_reference(source)
    edges = torch.empty(2, 0, dtype=torch.long, device=device)
    vectors = torch.empty(0, 3, dtype=dtype, device=device, requires_grad=True)
    radial = torch.empty(0, 4, dtype=dtype, device=device)
    env = torch.empty(0, 1, dtype=dtype, device=device)
    inv = torch.ones(4, 1, 1, dtype=dtype, device=device)
    types = torch.tensor([0, 1, 2, 0], device=device)
    cache = SimpleNamespace(
        src=edges[0],
        dst=edges[1],
        edge_vec=vectors,
        edge_rbf=radial,
        edge_env=env,
        inv_sqrt_deg=inv,
        edge_src_gate=None,
    )
    a = source(edge_cache=cache, atype_flat=types, n_nodes=4)
    b = target(vectors, radial, env, types, edges, inv)
    _compare(a[:, None, None], b[:, None, None], "empty_environment")
    assert torch.autograd.grad(b.sum(), vectors)[0].shape == (0, 3)
    geometric = embedding.GeometricInitialEmbedding(lmax=2, channels=3, dtype=dtype).to(
        device
    )
    native, _ = from_reference(geometric)
    zonal = vectors.new_empty(0, 8)
    radial = vectors.new_empty(0, 2, 3)
    a = geometric(n_nodes=4, edge_cache=cache, radial_feat=radial, zonal_coupling=zonal)
    b = native(zonal, radial, edges, inv)
    _compare(a[:, :, None], b[:, :, None], "empty_geometric")


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.parametrize(
    "kind", ["radial", "radial_mlp", "environment", "geometric", "wigner"]
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_native_initialization_cuda_compile(kind, dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    torch.compiler.reset()
    if kind == "radial":
        source = _source("radial").RadialBasis(4.237, n_radial=4, dtype=dtype).cuda()
        target, _ = from_reference(source)
        x = torch.rand(5, 1, 1, 1, dtype=dtype, device="cuda", requires_grad=True) + 0.3

        def call(value):
            return target(value[:, 0, 0, 0])[:, None, None]
    elif kind == "radial_mlp":
        source = _source("radial").RadialMLP([4, 6, 9], dtype=dtype).cuda()
        target, _ = from_reference(source)
        x = torch.randn(5, 1, 1, 4, dtype=dtype, device="cuda", requires_grad=True)

        def call(value):
            return target(value)
    elif kind == "environment":
        source = (
            _source("embedding")
            .EnvironmentInitialEmbedding(
                ntypes=3,
                n_radial=4,
                channels=3,
                embed_dim=6,
                axis_dim=2,
                type_dim=2,
                hidden_dim=5,
                dtype=dtype,
                trainable=True,
            )
            .cuda()
        )
        with torch.no_grad():
            source.output_proj.matrix.normal_(std=0.2)
        target, _ = from_reference(source)
        edges = torch.tensor([[0, 1, 2, 3, 0], [1, 2, 1, 0, 3]], device="cuda")
        types = torch.tensor([0, 1, 2, 0], device="cuda")
        inv = torch.ones(4, 1, 1, dtype=dtype, device="cuda")
        x = torch.rand(5, 1, 1, 8, dtype=dtype, device="cuda", requires_grad=True) + 0.3

        def call(value):
            return target(
                value[:, 0, 0, :3],
                value[:, 0, 0, 3:7],
                value[:, 0, 0, 7:],
                types,
                edges,
                inv,
            )[:, None, None]
    elif kind == "geometric":
        source = (
            _source("embedding")
            .GeometricInitialEmbedding(lmax=2, channels=3, dtype=dtype)
            .cuda()
        )
        target, _ = from_reference(source)
        edges = torch.tensor([[0, 1, 2, 3, 0], [1, 2, 1, 0, 3]], device="cuda")
        inv = torch.ones(4, 1, 1, dtype=dtype, device="cuda")
        x = torch.randn(5, 10, 1, 3, dtype=dtype, device="cuda", requires_grad=True)

        def call(value):
            return target(value[:, :8, 0, 0], value[:, 8:, 0], edges, inv).unsqueeze(2)
    else:
        target = WignerD(
            4, normalization="epsilon", epsilon=0.03, norm_powers=(0, 0, 0, 1, 0)
        ).cuda()
        x = torch.randn(5, 1, 1, 4, dtype=dtype, device="cuda", requires_grad=True)

        def call(value):
            return target(value[:, 0, 0])[:, None, None]

    compiled = torch.compile(call, fullgraph=True, dynamic=False)
    compiled(x)
    actual, expected = compiled(x), call(x)
    _compare(
        expected,
        actual,
        "compiled_initialization",
        representation_axes=(-1,) if kind == "wigner" else (-3,),
    )
    parameters = tuple(p for p in target.parameters() if p.requires_grad)
    # A rotation matrix's squared Frobenius norm is constant: a nonsymmetric
    # probe exercises the full Jacobian rather than cancellation roundoff.
    probe = torch.randn_like(expected)
    ga = torch.autograd.grad((actual * probe).sum(), (x, *parameters))
    gb = torch.autograd.grad((expected * probe).sum(), (x, *parameters))
    _compare(gb[0], ga[0], "compiled_initialization_input_gradient")
    for a, b in zip(ga[1:], gb[1:]):
        _compare(
            b.reshape(1, 1, 1, -1),
            a.reshape(1, 1, 1, -1),
            "compiled_initialization_parameter_gradient",
        )


@pytest.mark.model
@pytest.mark.parity
def test_geometric_seed_position_actions_and_derivatives(dtype, device):
    degree, C, N = 2, 3, 5
    embedding = (
        _source("embedding")
        .GeometricInitialEmbedding(lmax=degree, channels=C, dtype=dtype)
        .to(device)
    )
    target, _ = from_reference(embedding)
    wigner = WignerD(degree, normalization="epsilon").to(device)
    spec = Irreps([(1, (d, None)) for d in range(degree + 1)])
    rows = torch.arange(1, 9, device=device)
    columns = torch.tensor([2] * 3 + [6] * 5, device=device)
    edges = torch.tensor([[0, 1, 2, 3, 4, 1], [1, 2, 1, 0, 3, 4]], device=device)
    inv = torch.rand(N, 1, 1, dtype=dtype, device=device) + 0.5
    positions = torch.randn(N, 3, dtype=dtype, device=device)
    rotation = symmetry.rotation_matrix(dtype=dtype, device=device)
    # The source's physical basis is D'(R)=D_eqt(Rx(pi) R Rx(pi)).
    axis = positions.new_tensor([2.0, -3.0, 5.0])
    axis = axis / axis.norm()
    angle = positions.new_tensor(0.731)
    qrot = torch.cat((torch.cos(angle / 2)[None], torch.sin(angle / 2) * axis))
    action = _rectangular_from_flat(
        spec, wigner(qrot * qrot.new_tensor([1, 1, -1, -1])), degree, False
    )

    def evaluate(pos, index=edges, inverse=inv):
        vectors = pos[index[0]] - pos[index[1]]
        length = (vectors.square().sum(-1, keepdim=True) + 1e-14).sqrt()
        quaternion = build_edge_quaternion(vectors, edge_len=length)
        matrix = _rectangular_from_flat(
            spec,
            wigner(quaternion * quaternion.new_tensor([1, 1, -1, -1])),
            degree,
            False,
        )
        zonal = matrix.transpose(-1, -2)[:, rows, columns]
        radial = torch.exp(
            -length.square()
            * torch.arange(1, degree * C + 1, device=device, dtype=dtype)
        ).reshape(-1, degree, C)
        return target(zonal, radial, index, inverse)

    x = positions.detach().requires_grad_(True)
    xr = (positions @ rotation.T).detach().requires_grad_(True)
    a, b = evaluate(x), evaluate(xr)
    _compare(
        torch.einsum("ij,njc->nic", action, a).unsqueeze(2),
        b.unsqueeze(2),
        "geometric_rotation",
    )
    _compare(
        a.unsqueeze(2),
        evaluate(x + positions.new_tensor([0.3, -0.7, 0.9])).unsqueeze(2),
        "geometric_translation",
    )
    order = torch.tensor([2, 4, 1, 0, 3], device=device)
    inverse_order = torch.argsort(order)
    permuted = evaluate(x[order], inverse_order[edges], inv[order])
    _compare(a[order].unsqueeze(2), permuted.unsqueeze(2), "geometric_node_permutation")
    ga = torch.autograd.grad(a.square().sum(), x, create_graph=True)[0]
    gb = torch.autograd.grad(b.square().sum(), xr, create_graph=True)[0]
    _compare(
        (ga @ rotation.T)[:, :, None, None],
        gb[:, :, None, None],
        "position_gradient_action",
    )
    for _ in range(3):
        direction = torch.randn_like(x)
        ha = torch.autograd.grad((ga * direction).sum(), x, retain_graph=True)[0]
        hb = torch.autograd.grad(
            (gb * (direction @ rotation.T)).sum(), xr, retain_graph=True
        )[0]
        _compare(
            (ha @ rotation.T)[:, :, None, None],
            hb[:, :, None, None],
            "position_HVP_action",
            second=True,
        )


@pytest.mark.model
@pytest.mark.parity
def test_conversion_rejects_bad_seed_routing_and_unknown_parameters():
    source = (
        _source("embedding")
        .GeometricInitialEmbedding(lmax=2, channels=3, dtype=torch.float64)
        .cpu()
    )
    target, _ = from_reference(source)
    source.radial_slot_index_for_row[0] = 1
    with pytest.raises(ConversionError, match="routing"):
        convert_weights(source, target)
    source = _source("radial").RadialBasis(4.237, n_radial=4, dtype=torch.float64).cpu()
    target, _ = from_reference(source)
    saved = copy.deepcopy(target.state_dict())
    source.register_parameter(
        "unknown", torch.nn.Parameter(torch.ones(2), requires_grad=False)
    )
    with pytest.raises(ConversionError):
        convert_weights(source, target)
    for key, value in target.state_dict().items():
        torch.testing.assert_close(value, saved[key])


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "kwargs",
    [
        dict(kind="gaussian", trainable=True, gaussian_coefficient=torch.tensor(-1.0)),
        dict(kind="bessel_sin", trainable_width=False),
        dict(
            kind="gaussian",
            trainable_width=False,
            gaussian_coefficient=torch.tensor(1.0),
        ),
        dict(kind="bessel_sin", bessel_pi=torch.tensor(3.0)),
        dict(kind="gaussian", trainable_width="false"),
        dict(kind="gaussian", trainable_width=False, gaussian_coefficient=-1.0),
        dict(kind="bessel_sin", zero_policy="torch_sinc", bessel_pi=3.14),
    ],
)
def test_invalid_radial_parameterization(kwargs):
    with pytest.raises(ValueError):
        RadialBasis(3, **kwargs)
