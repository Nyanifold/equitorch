"""Broadcast sharing and actual GLU views preserve low-precision higher AD.

Gates are invariant scalars, feature coefficient axes carry their irreps, and
focus/head/channel axes are independent. Parameter derivatives use full axes.
Source GLU modules remain untouched. BF16 CUDA eager is supported on this host;
compiled checks use fp32/fp64 according to the existing hardware matrix.
"""

import pytest
import torch

from equitorch import Gate, Irreps, ChanneledIrreps
from equitorch.convert.models.dpa4 import from_reference, convert_inputs
from equitorch.tests.utils.metrics import _source, _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils.dpa4_descriptor_helpers import _reference, _check
from equitorch.tests.utils import symmetry

device = symmetry.device
dtype = symmetry.dtype


@pytest.fixture
def _compile_scope():
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


@pytest.fixture
def _deterministic_reductions(monkeypatch):
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


@pytest.mark.higher_ad
@pytest.mark.parametrize(
    "feature_dtype,gate_dtype",
    [
        (torch.float32, torch.bfloat16),
        (torch.bfloat16, torch.bfloat16),
        (torch.float64, torch.float32),
    ],
)
def test_channel_shared_gate_matches_one_broadcast_reverse_sum(
    feature_dtype, gate_dtype, device
):
    irreps = Irreps("2x0e+1x0o+2x1o+1x2e")
    gate = Gate(
        None,
        ChanneledIrreps(irreps, 3),
        gate_groups=(0,) * sum(mul for mul, _ in irreps),
        channel_shared=True,
    ).to(device)
    x = torch.randn(
        3, 2, 2, irreps.dim, 3, dtype=feature_dtype, device=device, requires_grad=True
    )
    scalar = torch.randn(
        3, 2, 2, 1, 1, dtype=gate_dtype, device=device, requires_grad=True
    )
    expected = x * scalar
    actual = gate(x, scalar)
    assert torch.equal(expected, actual)
    covector = torch.randn_like(expected)
    ga = torch.autograd.grad(
        (expected * covector).sum(), (x, scalar), create_graph=True
    )
    gb = torch.autograd.grad((actual * covector).sum(), (x, scalar), create_graph=True)
    assert all(torch.equal(a, b) for a, b in zip(ga, gb))
    for _ in range(3):
        directions = [torch.randn_like(v) for v in ga]
        ha = torch.autograd.grad(
            sum((g * d).sum() for g, d in zip(ga, directions)),
            (x, scalar),
            retain_graph=True,
        )
        hb = torch.autograd.grad(
            sum((g * d).sum() for g, d in zip(gb, directions)),
            (x, scalar),
            retain_graph=True,
        )
        assert all(torch.equal(a, b) for a, b in zip(ha, hb))


@pytest.mark.higher_ad
@pytest.mark.compile
def test_channel_shared_gate_compile_and_empty_spaces(dtype, device, _compile_scope):
    irreps = Irreps("1x0e+1x1o+1x2e")
    gate = Gate(
        None, ChanneledIrreps(irreps, 3), gate_groups=(0, 0, 0), channel_shared=True
    ).to(device)
    x = torch.randn(4, 9, 3, dtype=dtype, device=device)
    scalar = torch.randn(4, 1, 1, dtype=dtype, device=device)

    def objective(a, b):
        return gate(a, b).square().sum()

    def bundle(a, b, da, db):
        return torch.func.jvp(
            torch.func.grad(objective, argnums=(0, 1)), (a, b), (da, db)
        )

    args = (x, scalar, torch.randn_like(x), torch.randn_like(scalar))
    expected = bundle(*args)
    actual = torch.compile(bundle, fullgraph=True)(*args)
    for a, b in zip(
        torch.utils._pytree.tree_leaves(expected),
        torch.utils._pytree.tree_leaves(actual),
    ):
        _compare(
            a,
            b,
            "channel sharing compiled AD",
            representation_axes=tuple(range(a.ndim)),
            second=True,
        )
    empty = Gate(None, ChanneledIrreps(Irreps([]), 3), channel_shared=True).to(device)
    assert empty(x[:, :0], scalar[:, :0]).shape == (4, 0, 3)
    with pytest.raises(ValueError, match="explicit channel storage"):
        Gate(None, irreps, channel_shared=True)


@pytest.mark.higher_ad
@pytest.mark.parametrize("reduced", [False, True])
def test_actual_bf16_glu_full_gate_views(reduced, device):
    source = (
        _source("activation")
        .GatedActivation(
            lmax=2,
            mmax=1 if reduced else None,
            channels=4,
            n_focus=2,
            dtype=torch.float32,
            mlp_bias=False,
            layout="ndfc",
            trainable=True,
        )
        .to(device)
    )
    native, _ = from_reference(source)
    D = 7 if reduced else 9
    x = torch.randn(5, D, 2, 8, dtype=torch.bfloat16, device=device, requires_grad=True)
    values, gates = x.chunk(2, -1)
    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        expected = source(values, gate=gates)
        actual = native(values, gate=gates)
    assert torch.equal(expected, actual)
    cotangent = torch.randn_like(expected)
    ga = torch.autograd.grad(expected, x, cotangent, create_graph=True)[0]
    gb = torch.autograd.grad(actual, x, cotangent, create_graph=True)[0]
    assert torch.equal(ga, gb)
    for _ in range(3):
        direction = torch.randn_like(x)
        ha = torch.autograd.grad((ga * direction).sum(), x, retain_graph=True)[0]
        hb = torch.autograd.grad((gb * direction).sum(), x, retain_graph=True)[0]
        assert torch.equal(ha, hb)


@pytest.mark.higher_ad
@pytest.mark.cuda
@pytest.mark.parametrize("seed", [20261105, 20261106])
def test_full_amp_descriptor_three_neighbor_source_budget(seed, _deterministic_reductions):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(seed)
    source = _reference(
        torch.float32,
        "cuda",
        use_amp=True,
        n_focus=2,
        focus_dim=4,
        n_atten_head=2,
        so2_layers=2,
        so2_norm=True,
        layer_scale=True,
    )
    native, report = from_reference(source)
    types = torch.tensor([[0, 1, 0, 1], [1, 0, 1, 0]], device="cuda")
    pairs = torch.tensor(
        [(i, j) for i in range(4) for j in range(4) if i != j], device="cuda"
    ).T
    edges = torch.cat((pairs, pairs + 4), 1)
    mask = torch.ones(edges.shape[1], dtype=torch.bool, device="cuda")
    x = torch.randn(8, 1, 1, 3, device="cuda") * 0.4
    x[:, 0, 0, 0] += torch.arange(8, device="cuda") % 4

    def rc(m, value):
        pos = value[:, 0, 0]
        desc, latent = m.forward_with_edges(
            extended_coord=pos.reshape(2, 4, 3),
            extended_atype=types,
            edge_index=edges,
            edge_vec=pos[edges[0]] - pos[edges[1]],
            edge_mask=mask,
        )
        return torch.cat((desc.reshape(8, 1, 1, 3).float(), latent.float()), 1)

    def tc(m, value):
        pos = value[:, 0, 0]
        data = convert_inputs(
            source,
            extended_coord=pos.reshape(2, 4, 3),
            extended_atype=types,
            edge_index=edges,
            edge_vec=pos[edges[0]] - pos[edges[1]],
            edge_mask=mask,
        )
        result = m(data)
        return torch.cat(
            (
                result["descriptor"][:, None, None].float(),
                result["node_features"].float(),
            ),
            1,
        )

    _check(source, native, report, x, reference_call=rc, target_call=tc)
