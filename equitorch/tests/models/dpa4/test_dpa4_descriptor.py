"""Actual current SeZM descriptor, full geometry and source-coordinate derivatives.

Positions/edge vectors are Cartesian polar vectors; model types/charge-spin are
invariant categorical values. Descriptor scalars are invariant, latent m axes
transform in the fixed SeZM real basis, and channels/focus do not transform.
Translations cancel in edge differences; permutations transport graph indices.
For invariant scalar objectives position gradients and HVPs are covariant,
parameter gradients invariant; mixed derivatives use the same parameter map.
Source output dtype promotion does not change its underlying computation budget.
"""

import copy
import pytest
import torch

from equitorch.convert.models.dpa4 import (
    from_reference,
    convert_inputs,
    convert_neighbor_inputs,
    convert_weights,
)
from equitorch.convert.base.report import ConversionError
from equitorch.tests.utils.metrics import (
    _source,
    _compare,
    _record_metrics,  # noqa: F401 - autouse metrics fixture
)
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils import symmetry

from equitorch.tests.utils.dpa4_descriptor_helpers import (
    _check as _check,
    _reference as _reference,
    _graph as _graph,
)

dtype, device = symmetry.dtype, symmetry.device


_PROFILES = [
    {},
    {"lmax": 0, "mmax": 0, "kmax": 0},
    {"lmax": 4},
    {"use_env_seed": False},
    {"basis_type": "gaussian"},
    {
        "n_focus": 2,
        "focus_dim": 4,
        "n_atten_head": 2,
        "atten_f_mix": True,
        "atten_v_proj": True,
        "atten_o_proj": True,
    },
    {"n_blocks": 2, "full_attn_res": "dependent"},
    {"n_blocks": 2, "block_attn_res": "independent"},
    {"n_blocks": 2, "l_schedule": [2, 1], "m_schedule": [1, 0], "extra_node_l": 1},
    {"inner_clamp_r_inner": 0.4, "inner_clamp_r_outer": 0.8, "exclude_types": [(0, 1)]},
    {"add_chg_spin_ebd": True},
    {"so3_readout": "glu", "ffn_so3_grid": True},
]


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("profile", _PROFILES)
def test_current_sparse_descriptor_complete(profile, dtype, device):
    reference = _reference(dtype, device, **profile)
    target, report = from_reference(reference)
    x, types, edges, mask = _graph(dtype, device)
    charge = torch.tensor([[-1.0, 0.0], [2.0, 1.0]], dtype=dtype, device=device)

    def rc(m, value):
        pos = value[:, 0, 0]
        desc, latent = m.forward_with_edges(
            extended_coord=pos.reshape(2, 3, 3),
            extended_atype=types,
            edge_index=edges,
            edge_vec=pos[edges[0]] - pos[edges[1]],
            edge_mask=mask,
            charge_spin=charge,
        )
        return torch.cat((desc.reshape(6, 1, 1, 3).to(dtype), latent.to(dtype)), dim=1)

    def tc(m, value):
        pos = value[:, 0, 0]
        data = convert_inputs(
            reference,
            extended_coord=pos.reshape(2, 3, 3),
            extended_atype=types,
            edge_index=edges,
            edge_vec=pos[edges[0]] - pos[edges[1]],
            edge_mask=mask,
            charge_spin=charge,
        )
        result = m(data)
        assert result["descriptor"].dtype == reference._empty_tensor.dtype
        return torch.cat(
            (
                result["descriptor"][:, None, None].to(dtype),
                result["node_features"].to(dtype),
            ),
            dim=1,
        )

    _check(reference, target, report, x, reference_call=rc, target_call=tc)
    assert report.complete
    assert {name: p.requires_grad for name, p in target.named_parameters()}[
        "radial_embedding.0.linear.weight"
    ] is False


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("empty", [False, True])
def test_neighbor_descriptor_periodic_and_empty(empty, dtype, device):
    reference = _reference(
        dtype,
        device,
        n_blocks=2,
        l_schedule=[2, 1],
        m_schedule=[1, 0],
        so3_readout="glu",
    )
    target, report = from_reference(reference, input_mode="neighbors")
    x, types, _, _ = _graph(dtype, device)
    nlist = torch.tensor([[[1, 3, -1], [0, 2, -1], [1, 3, -1]]] * 2, device=device)
    if empty:
        nlist.fill_(-1)
    mapping = torch.tensor([[0, 1, 2, 0]] * 2, device=device)
    extended_types = torch.cat((types, types[:, :1]), dim=1)

    def extended(value):
        pos = value[:, 0, 0].reshape(2, 3, 3)
        image = pos[:, :1] + pos.new_tensor([3.7, 0.2, -0.1])
        return torch.cat((pos, image), dim=1)

    def rc(m, value):
        return (
            m(extended(value), extended_types, nlist, mapping=mapping)[0]
            .reshape(6, 1, 1, 3)
            .to(dtype)
        )

    def tc(m, value):
        data = convert_neighbor_inputs(
            reference,
            extended_coord=extended(value),
            extended_atype=extended_types,
            nlist=nlist,
            mapping=mapping,
        )
        return m(data)["descriptor"][:, None, None].to(dtype)

    if empty:
        _compare(rc(reference, x), tc(target, x), "empty_neighbor_descriptor")
    else:
        _check(reference, target, report, x, reference_call=rc, target_call=tc)


@pytest.mark.model
@pytest.mark.parity
def test_sparse_descriptor_fresh_checkpoint_and_atomic_rejection(dtype, device):
    reference = _reference(dtype, device, exclude_types=[(0, 1)])
    target, report = from_reference(reference)
    x, types, edges, mask = _graph(dtype, device)
    pos = x[:, 0, 0]
    data = convert_inputs(
        reference,
        extended_coord=pos.reshape(2, 3, 3),
        extended_atype=types,
        edge_index=edges,
        edge_vec=pos[edges[0]] - pos[edges[1]],
        edge_mask=mask,
    )
    fresh = copy.deepcopy(target)
    with torch.no_grad():
        for value in fresh.state_dict().values():
            value.zero_()
    fresh.load_state_dict(target.state_dict())
    _compare(
        target(data)["node_features"],
        fresh(data)["node_features"],
        "descriptor_checkpoint",
    )
    saved = copy.deepcopy(target.state_dict())
    reference.register_parameter(
        "unknown_frozen",
        torch.nn.Parameter(torch.ones(2, device=device), requires_grad=False),
    )
    with pytest.raises(ConversionError):
        convert_weights(reference, target)
    for name, value in target.state_dict().items():
        torch.testing.assert_close(value, saved[name])
    assert report.complete


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("degree", [0, 1, 4, 6, 11])
def test_actual_wigner_tables_and_input_hvp(degree, dtype, device):
    from equitorch.irreps import Irreps
    from equitorch.core.rotation import _rectangular_from_flat

    source = (
        _source("wignerd")
        .WignerDCalculator(lmax=degree, eps=0.03, dtype=dtype)
        .to(device)
    )
    target, report = from_reference(source)
    spec = Irreps([(1, (d, None)) for d in range(degree + 1)])
    q = torch.randn(4, 4, dtype=dtype, device=device, requires_grad=True)
    a = source(q)[0]
    b = _rectangular_from_flat(
        spec, target(q * q.new_tensor([1, 1, -1, -1])), degree, False
    )
    _compare(
        a[:, :, None],
        b[:, :, None],
        "actual_Wigner_tables",
        representation_axes=(-3, -1),
    )
    if degree == 0:
        assert not a.requires_grad and not b.requires_grad
        assert report.complete
        return
    probe = torch.randn_like(a)
    ga = torch.autograd.grad((a * probe).sum(), q, create_graph=True)[0]
    gb = torch.autograd.grad((b * probe).sum(), q, create_graph=True)[0]
    _compare(
        ga[:, None, None],
        gb[:, None, None],
        "actual_Wigner_gradient",
        representation_axes=(-1,),
    )
    for _ in range(3):
        direction = torch.randn_like(q)
        ha = torch.autograd.grad((ga * direction).sum(), q, retain_graph=True)[0]
        hb = torch.autograd.grad((gb * direction).sum(), q, retain_graph=True)[0]
        _compare(
            ha[:, None, None],
            hb[:, None, None],
            "actual_Wigner_HVP",
            second=True,
            representation_axes=(-1,),
        )
    assert report.complete


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("training", [False, True])
def test_random_gamma_actual_rng_and_node_seed(training, dtype, device):
    reference = _reference(
        dtype,
        device,
        random_gamma=True,
        n_focus=2,
        focus_dim=4,
        n_atten_head=2,
        so2_layers=2,
        so2_norm=True,
    )
    reference.train(training)
    target, _ = from_reference(reference)
    x, types, edges, mask = _graph(dtype, device)
    pos = x[:, 0, 0].detach().requires_grad_(True)
    seed = torch.randn(6, 9, 1, 3, dtype=dtype, device=device, requires_grad=True) * 0.1
    torch.manual_seed(4242)
    a, latent = reference.forward_with_edges(
        extended_coord=pos.reshape(2, 3, 3),
        extended_atype=types,
        edge_index=edges,
        edge_vec=pos[edges[0]] - pos[edges[1]],
        edge_mask=mask,
        force_embedding=seed,
    )
    after_source = torch.rand(5, device=device, dtype=dtype)
    data = convert_inputs(
        reference,
        extended_coord=pos.reshape(2, 3, 3),
        extended_atype=types,
        edge_index=edges,
        edge_vec=pos[edges[0]] - pos[edges[1]],
        edge_mask=mask,
        force_embedding=seed,
    )
    torch.manual_seed(4242)
    result = target(data)
    after_native = torch.rand(5, device=device, dtype=dtype)
    torch.testing.assert_close(after_source, after_native, rtol=0, atol=0)
    _compare(
        a.reshape(6, 1, 1, 3).to(dtype),
        result["descriptor"][:, None, None].to(dtype),
        "random_gamma_descriptor",
    )
    _compare(latent, result["node_features"], "random_gamma_latent")
    ga = torch.autograd.grad(a.square().sum(), (pos, seed), retain_graph=True)
    gb = torch.autograd.grad(result["descriptor"].square().sum(), (pos, seed))
    _compare(
        ga[0][:, :, None, None], gb[0][:, :, None, None], "gamma_position_gradient"
    )
    _compare(ga[1], gb[1], "external_seed_gradient")


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.parametrize("amp", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_complete_descriptor_cuda_compile(amp, dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    reference = _reference(
        dtype,
        "cuda",
        use_amp=amp,
        n_focus=2,
        focus_dim=4,
        n_atten_head=2,
        so2_layers=2,
        so2_norm=True,
        layer_scale=True,
    )
    target, _ = from_reference(reference)
    x, types, edges, mask = _graph(dtype, "cuda")
    # Prepare fixed graph metadata outside compilation; geometry stays inside.
    data = convert_inputs(
        reference,
        extended_coord=x[:, 0, 0].reshape(2, 3, 3),
        extended_atype=types,
        edge_index=edges,
        edge_vec=x[edges[0], 0, 0] - x[edges[1], 0, 0],
        edge_mask=mask,
    )

    def call(value):
        graph = dict(data)
        graph["pos"] = value[:, 0, 0]
        graph["edge_vectors"] = value[edges[1], 0, 0] - value[edges[0], 0, 0]
        result = target(graph)
        return torch.cat(
            (
                result["descriptor"][:, None, None].to(dtype),
                result["node_features"].to(dtype),
            ),
            dim=1,
        )

    x = x.requires_grad_(True)
    pos = x[:, 0, 0]
    a, latent = reference.forward_with_edges(
        extended_coord=pos.reshape(2, 3, 3),
        extended_atype=types,
        edge_index=edges,
        edge_vec=pos[edges[0]] - pos[edges[1]],
        edge_mask=mask,
    )
    expected_source = torch.cat(
        (a.reshape(6, 1, 1, 3).to(dtype), latent.to(dtype)), dim=1
    )
    _compare(expected_source, call(x), "AMP_source_descriptor")
    if (
        amp
        and dtype == torch.float32
        and not torch.cuda.is_bf16_supported(including_emulation=False)
    ):
        pytest.skip(
            "This GPU has no native BF16 support; Inductor rejects the BF16 graph (eager AMP is tested separately)"
        )
    torch.compiler.reset()
    compiled = torch.compile(call, fullgraph=True, dynamic=False)
    compiled(x)
    expected, actual = call(x), compiled(x)
    _compare(expected, actual, "compiled_descriptor")
    probe = torch.randn_like(expected)
    params = tuple(p for p in target.parameters() if p.requires_grad)
    ga = torch.autograd.grad((expected * probe).sum(), (x, *params))
    gb = torch.autograd.grad((actual * probe).sum(), (x, *params))
    _compare(ga[0], gb[0], "compiled_descriptor_input_gradient")
    for a, b in zip(ga[1:], gb[1:]):
        _compare(
            a.reshape(1, 1, 1, -1),
            b.reshape(1, 1, 1, -1),
            "compiled_descriptor_parameter_gradient",
        )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.cuda
def test_amp_higher_order_fp32_budget():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    reference = _reference(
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
    target, report = from_reference(reference)
    x, types, edges, mask = _graph(torch.float32, "cuda")

    def rc(m, value):
        pos = value[:, 0, 0]
        desc, latent = m.forward_with_edges(
            extended_coord=pos.reshape(2, 3, 3),
            extended_atype=types,
            edge_index=edges,
            edge_vec=pos[edges[0]] - pos[edges[1]],
            edge_mask=mask,
        )
        return torch.cat((desc.reshape(6, 1, 1, 3).float(), latent.float()), dim=1)

    def tc(m, value):
        pos = value[:, 0, 0]
        data = convert_inputs(
            reference,
            extended_coord=pos.reshape(2, 3, 3),
            extended_atype=types,
            edge_index=edges,
            edge_vec=pos[edges[0]] - pos[edges[1]],
            edge_mask=mask,
        )
        output = m(data)
        return torch.cat(
            (
                output["descriptor"][:, None, None].float(),
                output["node_features"].float(),
            ),
            dim=1,
        )

    _check(reference, target, report, x, reference_call=rc, target_call=tc)


@pytest.mark.model
@pytest.mark.parity
def test_complete_descriptor_group_actions(dtype, device):
    from equitorch.core.rotation import _rectangular_from_flat
    from equitorch.irreps import Irreps

    reference = _reference(
        dtype,
        device,
        n_blocks=2,
        full_attn_res="dependent",
        n_focus=2,
        focus_dim=4,
        n_atten_head=2,
        extra_node_l=1,
    )
    target, _ = from_reference(reference)
    target.eval()
    x, types, edges, mask = _graph(dtype, device)
    x = x[:, 0, 0].detach().requires_grad_(True)

    def run(pos, index=edges, atom_types=types, keep=mask):
        data = convert_inputs(
            reference,
            extended_coord=pos.reshape(2, 3, 3),
            extended_atype=atom_types,
            edge_index=index,
            edge_vec=pos[index[0]] - pos[index[1]],
            edge_mask=keep,
        )
        return target(data)

    rotation = symmetry.rotation_matrix(dtype=dtype, device=device)
    xr = (x.detach() @ rotation.T).requires_grad_(True)
    a, b = run(x), run(xr)
    _compare(
        a["descriptor"][:, None, None].to(dtype),
        b["descriptor"][:, None, None].to(dtype),
        "descriptor_rotation",
    )
    calculator = target.extra_rotation or target.rotation
    degree = calculator.lmax
    axis = x.new_tensor([2.0, -3.0, 5.0])
    axis = axis / axis.norm()
    angle = x.new_tensor(0.731)
    q = torch.cat((torch.cos(angle / 2)[None], torch.sin(angle / 2) * axis))
    action = _rectangular_from_flat(
        Irreps([(1, (d, None)) for d in range(degree + 1)]),
        calculator(q * q.new_tensor([1, 1, -1, -1])),
        degree,
        False,
    )
    _compare(
        torch.einsum("ij,njfc->nifc", action, a["node_features"]),
        b["node_features"],
        "latent_rotation",
    )
    translated = run(x + x.new_tensor([0.3, -0.7, 0.9]))
    _compare(a["node_features"], translated["node_features"], "descriptor_translation")
    order = torch.tensor([2, 0, 1, 5, 3, 4], device=device)
    inv = torch.argsort(order)
    edge_order = torch.arange(edges.shape[1] - 1, -1, -1, device=device)
    permuted = run(
        x[order],
        inv[edges[:, edge_order]],
        types.flatten()[order].reshape(2, 3),
        mask[edge_order],
    )
    _compare(
        a["node_features"][order],
        permuted["node_features"],
        "descriptor_node_edge_permutation",
    )
    ga = torch.autograd.grad(a["descriptor"].square().sum() / 6, x, create_graph=True)[
        0
    ]
    gb = torch.autograd.grad(b["descriptor"].square().sum() / 6, xr, create_graph=True)[
        0
    ]
    _compare(
        (ga @ rotation.T)[:, :, None, None],
        gb[:, :, None, None],
        "descriptor_gradient_rotation",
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
            "descriptor_HVP_rotation",
            second=True,
        )


@pytest.mark.model
@pytest.mark.parity
def test_sparse_empty_edges_are_not_neighbor_skip(dtype, device):
    reference = _reference(
        dtype, device, n_blocks=2, l_schedule=[2, 1], m_schedule=[1, 0]
    )
    target, _ = from_reference(reference)
    x, types, _, _ = _graph(dtype, device)
    pos = x[:, 0, 0]
    edges = torch.empty(2, 0, dtype=torch.long, device=device)
    vectors = pos[:0]
    mask = torch.empty(0, dtype=torch.bool, device=device)
    a, latent = reference.forward_with_edges(
        extended_coord=pos.reshape(2, 3, 3),
        extended_atype=types,
        edge_index=edges,
        edge_vec=vectors,
        edge_mask=mask,
    )
    b = target(
        convert_inputs(
            reference,
            extended_coord=pos.reshape(2, 3, 3),
            extended_atype=types,
            edge_index=edges,
            edge_vec=vectors,
            edge_mask=mask,
        )
    )
    _compare(
        a.reshape(6, 1, 1, 3).to(dtype),
        b["descriptor"][:, None, None].to(dtype),
        "empty_sparse_descriptor",
    )
    _compare(latent, b["node_features"], "empty_sparse_latent")
    assert latent.shape[1] == 4  # sparse executes the scheduled blocks
