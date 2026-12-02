"""Invariant endpoint labels and scalars with explicit node/edge permutations.

Labels have no continuous derivatives. Radial features, their gradients and
HVPs are invariant scalar channels. Node permutations transport endpoint ids,
edge permutations transport output rows. Table errors use full Frobenius axes.
Actual reference forwards are read through hooks and remain unmodified.
"""

import copy

import pytest
import torch
from torch import nn

from equitorch.nn import atomic_edge_features
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils import equiformer_v2 as utils, symmetry

dtype, device = symmetry.dtype, symmetry.device


class _EdgeFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        self.source = nn.Embedding(10, 3)
        self.target = nn.Embedding(12, 2)

    def forward(self, radial, numbers, edges):
        return atomic_edge_features(radial, numbers, edges, self.source, self.target)


def _inputs(dtype, device):
    return (
        torch.randn(5, 4, dtype=dtype, device=device),
        torch.tensor([8, 1, 6, 8], dtype=torch.int32, device=device),
        torch.tensor([[0, 1, 0, 2, 3], [1, 0, 1, 3, 0]], device=device),
    )


@pytest.mark.contract
@pytest.mark.parametrize("shared", [False, True])
def test_actual_ev2_radial_input_and_source_table_three_hvps(shared, dtype, device):
    cfg = utils.default_cfg(
        lmax=1, mmax=1, sphere_channels=3, attn_hidden_channels=4,
        num_heads=1, attn_alpha_channels=2, attn_value_channels=2,
        ffn_hidden_channels=4, max_num_elements=10, edge_channels=3,
        num_distance_basis=4, use_gate_act=True, share_atom_edge_embedding=shared,
    )
    with utils.default_dtype(dtype):
        source = utils.build_reference_model(cfg).to(device)
        target = utils.build_eqt_model(cfg).to(device)
    utils.convert_and_load(source, target)
    frame = {
        "pos": torch.tensor(
            [[0., 0., 0.], [.8, .1, .2], [.1, .9, -.2]],
            dtype=dtype, device=device,
        ),
        "atomic_numbers": torch.tensor([8, 1, 6], device=device),
    }
    data = utils.fixture_data(frame, cfg, dtype)
    captured = []
    block = source.edge_degree_embedding
    hook = block.rad_func.register_forward_pre_hook(
        lambda module, args: captured.append(args[0])
    )
    try:
        torch.manual_seed(137)
        source_output = source(dict(data))
    finally:
        hook.remove()
    torch.manual_seed(137)
    target_output = target(dict(data))
    for name in ("total_energy", "forces"):
        _compare(
            source_output[name], target_output[name],
            "actual shared endpoint model " + name,
            representation_axes=(-1,) if name == "forces" else (),
        )
    assert len(captured) == 1
    expected = captured[0]
    owner = source if shared else block
    tables = [owner.source_embedding, owner.target_embedding]
    copies = [copy.deepcopy(table) for table in tables]
    actual = atomic_edge_features(
        expected[:, :cfg["num_distance_basis"]].detach(),
        data["atomic_numbers"], data["edge_index"], *copies,
    )
    _compare(expected, actual, "actual source endpoint features", representation_axes=())
    probe = torch.randn_like(expected)
    losses = [
        ((value * probe).sum() * .1).sin() + value.square().sum() * .03
        for value in (expected, actual)
    ]
    params = [[table.weight for table in pair] for pair in (tables, copies)]
    grads = [
        torch.autograd.grad(loss, pair, create_graph=True)
        for loss, pair in zip(losses, params)
    ]
    for a, b in zip(*grads):
        _compare(a, b, "source table gradient", representation_axes=(0, 1))
    for _ in range(3):
        directions = [torch.randn_like(p) for p in params[0]]
        hvps = [
            torch.autograd.grad(
                sum((g * v).sum() for g, v in zip(grad, directions)),
                pair, retain_graph=True,
            )
            for grad, pair in zip(grads, params)
        ]
        for a, b in zip(*hvps):
            _compare(a, b, "source table three HVP", second=True,
                     representation_axes=(0, 1))


@pytest.mark.contract
@pytest.mark.compile
def test_compiled_exported_joint_ad_permutations_and_empty(dtype, device):
    torch._dynamo.reset()
    try:
        module = _EdgeFeatures().to(dtype=dtype, device=device)
        radial, numbers, edges = _inputs(dtype, device)
        radial.requires_grad_()
        expected = torch.cat(
            (radial, module.source(numbers[edges[0]].long()),
             module.target(numbers[edges[1]].long())), dim=1,
        )
        compiled = torch.compile(module, fullgraph=True)
        exported = torch.export.export(module, (radial, numbers, edges)).module()
        for candidate in (module, compiled, exported, copy.deepcopy(module)):
            result = candidate(radial, numbers, edges)
            _compare(expected, result, "joint endpoint forward", representation_axes=())
            inputs = (radial, *candidate.parameters())
            actual_grad = torch.autograd.grad(result.sin().sum(), inputs)
            reference = module(radial, numbers, edges)
            expected_grad = torch.autograd.grad(
                reference.sin().sum(), (radial, *module.parameters())
            )
            for a, b in zip(expected_grad, actual_grad):
                _compare(a, b, "joint endpoint AD", representation_axes=(0, 1))
        order = torch.tensor([3, 0, 4, 2, 1], device=device)
        assert torch.equal(module(radial[order], numbers, edges[:, order]), expected[order])
        permutation = torch.tensor([2, 0, 3, 1], device=device)
        inverse = torch.argsort(permutation)
        assert torch.equal(module(radial, numbers[permutation], inverse[edges]), expected)
        module.load_state_dict(copy.deepcopy(module.state_dict()))
        assert torch.equal(module(radial, numbers, edges), expected)
        for candidate in (module, compiled):
            empty = candidate(radial[:0], numbers[:0], edges[:, :0])
            assert empty.shape == (0, 9) and empty.dtype == dtype
    finally:
        torch._dynamo.reset()


@pytest.mark.contract
@pytest.mark.parametrize("problem", [
    "negative_endpoint", "large_endpoint", "float_endpoint", "zero_Z",
    "float_Z", "wrong_Z_axis", "rows", "integer_features", "target_domain",
])
def test_invalid_endpoint_domains_rejected_before_lookup(problem):
    module = _EdgeFeatures()
    radial, numbers, edges = _inputs(torch.float32, "cpu")
    if problem == "negative_endpoint":
        edges[0, 0] = -1
    elif problem == "large_endpoint":
        edges[1, 0] = numbers.shape[0]
    elif problem == "float_endpoint":
        edges = edges.float()
    elif problem == "zero_Z":
        numbers[0] = 0
    elif problem == "float_Z":
        numbers = numbers.float()
    elif problem == "wrong_Z_axis":
        numbers = numbers[:, None]
    elif problem == "rows":
        radial = radial[:1]
    elif problem == "integer_features":
        radial = radial.long()
    else:
        module.target = nn.Embedding(8, 2)
    with pytest.raises((ValueError, RuntimeError)):
        module(radial, numbers, edges)
