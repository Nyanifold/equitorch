"""Allegro node metadata preserves isolated nodes without inspecting edge values.

Positions and vector-valued edge/node fields transform as polar Cartesian
vectors under O(3); types and node counts are invariant. Position translations
leave this readout unchanged. The invariant output-norm loss gives vector input
gradients/HVPs. Empty edge domains have empty derivatives, with explicit node
outputs. Tensor-only source wrappers leave the actual reference forward intact.
"""

import pytest
import torch

from equitorch.nn.models.allegro.edgewise import EdgewiseReduce
from equitorch.tests.utils import allegro as utils, symmetry
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401

dtype, device = symmetry.dtype, symmetry.device


def _pair(dtype, device):
    with utils.default_dtype(dtype):
        arguments = dict(
            field="edge_value", out_field="node_value", avg_num_neighbors=4.0
        )
        source = utils.RefEdgewiseReduce(**arguments).to(device)
        target = EdgewiseReduce(**arguments).to(device)
    return source, target


def _data(metadata, empty, dtype, device):
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]], device=device)
    data = {"edge_index": edge_index[:, :0] if empty else edge_index}
    if metadata != "types":
        data["pos"] = torch.randn(6, 3, dtype=dtype, device=device)
    if metadata != "pos":
        data["atom_types"] = torch.zeros(6, 1, dtype=torch.long, device=device)
    return data


def _call(module, data, value):
    # AtomicDataDict fields are flat; split the two vector copies only for
    # physical transformation/error checks outside the untouched source math.
    return module(dict(data, edge_value=value.flatten(-2)))["node_value"].unflatten(
        -1, (3, 2)
    )


def _derivatives(module, data, value, direction):
    output = _call(module, data, value)
    norm2 = output.square().sum((-2, -1))
    loss = norm2.square().sum() + 0.2 * norm2.sum()
    gradient = torch.autograd.grad(loss, value, create_graph=True)[0]
    hvp = torch.autograd.grad((gradient * direction).sum(), value)[0]
    return output, gradient, hvp


@pytest.mark.model
@pytest.mark.parametrize("metadata", ["pos", "types", "both"])
@pytest.mark.parametrize("empty", [False, True])
def test_actual_allegro_isolated_and_empty_node_domain(metadata, empty, dtype, device):
    source, target = _pair(dtype, device)
    data = _data(metadata, empty, dtype, device)
    x = torch.randn(
        data["edge_index"].shape[1], 3, 2, dtype=dtype, device=device
    ).requires_grad_()
    if empty:
        for module in (source, target):
            output = _call(module, data, x)
            assert output.shape == (6, 3, 2)
            assert output.norm() == 0
            gradient = torch.autograd.grad(output.square().sum(), x)[0]
            assert gradient.shape == x.shape and gradient.numel() == 0
        return
    direction = torch.randn_like(x)
    actual = _derivatives(target, data, x, direction)
    expected = _derivatives(source, data, x, direction)
    for name, a, b in zip(("forward", "gradient", "HVP"), expected, actual):
        _compare(
            a,
            b,
            "Allegro explicit node " + name,
            second=name == "HVP",
            representation_axes=(-2,),
        )
    assert actual[0].shape == (6, 3, 2) and actual[0][4:].norm() == 0
    rotation = -symmetry.rotation_matrix(dtype, device)
    transformed = dict(data)
    if "pos" in transformed:
        transformed["pos"] = transformed["pos"] @ rotation.T + x.new_tensor(
            [0.2, 0.1, -0.3]
        )
    moved = _derivatives(
        target,
        transformed,
        torch.einsum("ij,ejc->eic", rotation, x),
        torch.einsum("ij,ejc->eic", rotation, direction),
    )
    for name, original, value in zip(("forward", "gradient", "HVP"), actual, moved):
        _compare(
            torch.einsum("ij,njc->nic", rotation, original),
            value,
            "Allegro node-domain O(3) " + name,
            second=name == "HVP",
            representation_axes=(-2,),
        )

    for _ in range(2):
        direction = torch.randn_like(x)
        expected_hvp = _derivatives(source, data, x, direction)[2]
        actual_hvp = _derivatives(target, data, x, direction)[2]
        _compare(
            expected_hvp,
            actual_hvp,
            "Allegro explicit node HVP",
            second=True,
            representation_axes=(-2,),
        )


@pytest.mark.model
@pytest.mark.parametrize(
    "problem", ["missing", "conflicting", "scalar_position", "scalar_types"]
)
@pytest.mark.parametrize("body", [False, True])
def test_allegro_rejects_missing_or_conflicting_node_metadata(problem, body):
    _, target = _pair(torch.float64, "cpu")
    if body:
        target = utils.EqtAllegroModule(
            num_layers=1,
            num_scalar_features=2,
            num_tensor_features=2,
            tensor_track_allowed_irreps="1x0e+1x1o",
            avg_num_neighbors=4.0,
            irreps_in={
                "edge_attrs": "1x0e+1x1o",
                "edge_features": "1x0e+1x1o",
                "edge_embedding": "2x0e",
            },
        )
    data = _data("both", False, torch.float64, "cpu")
    if problem == "missing":
        data.pop("pos")
        data.pop("atom_types")
    elif problem == "conflicting":
        data["atom_types"] = data["atom_types"][:4]
    elif problem == "scalar_position":
        data["pos"] = torch.tensor(6)
    else:
        data["atom_types"] = torch.tensor(6)
    with pytest.raises(ValueError, match="node"):
        _call(target, data, torch.randn(4, 3, 2, dtype=torch.float64))


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.cuda
def test_allegro_node_metadata_cuda_fullgraph_and_backward(dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    source, target = _pair(dtype, "cuda")
    compiled = torch.compile(target, fullgraph=True)
    for empty in (False, True):
        data = _data("both", empty, dtype, "cuda")
        x = torch.randn(
            data["edge_index"].shape[1], 3, 2, dtype=dtype, device="cuda"
        ).requires_grad_()
        expected = _call(source, data, x)
        actual = _call(compiled, data, x)
        _compare(
            expected,
            actual,
            "compiled explicit node forward",
            representation_axes=(-2,),
        )
        ga, gb = [
            torch.autograd.grad(y.square().sum(), x)[0] for y in (expected, actual)
        ]
        if empty:
            assert ga.shape == gb.shape == x.shape
        else:
            _compare(
                ga, gb, "compiled explicit node gradient", representation_axes=(-2,)
            )

            def materialized(value, direction):
                def objective(v):
                    norm2 = _call(target, data, v).square().sum((-2, -1))
                    return norm2.square().sum() + 0.2 * norm2.sum()

                return torch.func.jvp(
                    torch.func.grad(objective), (value,), (direction,)
                )[1]

            compiled_hvp = torch.compile(materialized, fullgraph=True)
            for _ in range(3):
                direction = torch.randn_like(x)
                expected_hvp = _derivatives(source, data, x, direction)[2]
                _compare(
                    expected_hvp,
                    compiled_hvp(x, direction),
                    "compiled explicit node HVP",
                    second=True,
                    representation_axes=(-2,),
                )


@pytest.mark.model
def test_actual_allegro_body_preserves_explicit_node_domain(dtype, device):
    from e3nn import o3
    from equitorch.tests.utils.allegro_layers_helpers import _transfer_allegro

    spec = {
        "edge_attrs": "1x0e+1x1o",
        "edge_features": "1x0e+1x1o",
        "edge_embedding": "2x0e",
    }
    arguments = dict(
        num_layers=1,
        num_scalar_features=2,
        num_tensor_features=2,
        tensor_track_allowed_irreps="1x0e+1x1o",
        avg_num_neighbors=4.0,
    )
    with utils.default_dtype(dtype):
        source = utils.RefAllegroModule(
            **arguments,
            irreps_in={key: o3.Irreps(value) for key, value in spec.items()},
        ).to(device)
        target = utils.EqtAllegroModule(**arguments, irreps_in=spec).to(device)
    _transfer_allegro(source, target, True)
    for empty in (False, True):
        data = _data("pos", empty, dtype, device)
        edges = data["edge_index"].shape[1]
        x = torch.randn(edges, 4, 2, dtype=dtype, device=device, requires_grad=True)
        data.update(
            edge_attrs=torch.randn(edges, 4, dtype=dtype, device=device),
            edge_embedding=torch.randn(edges, 2, dtype=dtype, device=device),
        )
        expected = source(dict(data, edge_features=x.transpose(-1, -2).contiguous()))
        actual = target(dict(data, edge_features=x))
        reference_env = expected["node_features"].reshape(6, 2, 4).transpose(-1, -2)
        native_env = actual["node_features_allegro_env"].reshape(6, 4, 2)
        _compare(
            reference_env,
            native_env,
            "Allegro body node environment",
            representation_axes=(-2,),
        )
        assert native_env[4:].norm() == 0
        assert (
            expected["edge_features"].shape
            == actual["edge_features"].shape
            == (edges, 4)
        )
        if empty:
            assert native_env.norm() == 0
        else:
            _compare(
                expected["edge_features"],
                actual["edge_features"],
                "Allegro body scalar forward",
                representation_axes=(),
            )
            ga, gb = [
                torch.autograd.grad(output["edge_features"].square().sum(), x)[0]
                for output in (expected, actual)
            ]
            _compare(ga, gb, "Allegro body feature gradient", representation_axes=(-2,))
