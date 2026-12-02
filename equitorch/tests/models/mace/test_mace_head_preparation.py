"""MACE graph-head labels are prepared as explicit model-wide integer routes.

Head ids are discrete invariant labels. Graph permutations transport their rows
and node ownership. Energies/parameter coordinates are invariant, forces and
position gradients/HVPs are Cartesian vectors. Source classes are untouched.
"""

import copy
import numpy as np
import pytest
import torch

from equitorch.convert.models.mace import (
    convert_atomic_data,
    model_input,
    reference_input,
    convert_weights,
    verify_conversion,
)
from equitorch.data import SpeciesTable
from equitorch.tests.utils import mace as utils, symmetry
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401

dtype, device = symmetry.dtype, symmetry.device


@pytest.fixture
def _compile_scope():
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


def _frame(dtype, device, head=None):
    data = dict(
        pos=torch.tensor(
            [[0.0, 0.0, 0.0], [0.8, 0.1, 0.2]], dtype=dtype, device=device
        ),
        atomic_numbers=torch.tensor([1, 6], device=device),
    )
    if head is not None:
        data["head"] = head
    return data


@pytest.mark.model
@pytest.mark.parity
def test_actual_atomic_data_head_names_and_unknown_last_head(dtype, device):
    from mace.data import AtomicData, Configuration
    from mace.tools import AtomicNumberTable

    heads = ("b", "a")
    labels = ("a", "b", "not-trained", "Default")
    expected = []
    with utils.default_dtype(dtype):
        for label in labels:
            config = Configuration(
                atomic_numbers=np.array([1, 6]),
                positions=np.array([[0.0, 0.0, 0.0], [0.8, 0.1, 0.2]]),
                properties={},
                property_weights={},
                head=label,
            )
            expected.append(
                AtomicData.from_config(
                    config,
                    z_table=AtomicNumberTable([1, 6]),
                    cutoff=2.0,
                    heads=list(heads),
                ).head
            )
    seen = []

    def frames():
        for label in labels:
            seen.append(label)
            yield _frame(dtype, device, label)

    result = convert_atomic_data(
        frames(), r_max=2.0, species=SpeciesTable((1, 6)), dtype=dtype, heads=heads
    )
    assert seen == list(labels)
    assert torch.equal(result["head"], torch.stack(expected).to(device))
    assert result["head"].shape == (4,) and result["head"].dtype == torch.long
    assert reference_input(model_input(result))["head"] is result["head"]


def _models(dtype, device):
    cfg = utils.default_cfg(
        num_elements=2,
        num_features=3,
        num_layers=2,
        l_max=1,
        correlation=2,
        radial_MLP=[4],
    )
    cfg.update(
        atomic_numbers=[1, 6],
        heads=["a", "b"],
        atomic_energies=[[0.2, 0.5], [0.9, -0.3]],
    )
    with utils.default_dtype(dtype):
        source = utils.build_reference_model(cfg).to(device)
        target = utils.build_eqt_model(cfg).to(device)
    return source, target, convert_weights(source, target)


@pytest.mark.model
@pytest.mark.parity
def test_actual_multihead_model_uses_prepared_graph_heads(dtype, device):
    source, target, report = _models(dtype, device)
    frames = [_frame(dtype, device, "b"), _frame(dtype, device, "a")]
    data = model_input(
        convert_atomic_data(
            iter(frames),
            r_max=target.r_max.item(),
            species=SpeciesTable((1, 6)),
            dtype=dtype,
            heads=target.heads,
        )
    )
    assert torch.equal(data["head"], torch.tensor([1, 0], device=device))
    checked = verify_conversion(source, target, data, conversion=report)
    assert checked.fully_verified
    initial = target(dict(data))
    changed = dict(data, head=data["head"].flip(0))
    other = target(changed)
    assert (
        torch.linalg.vector_norm(initial["total_energy"] - other["total_energy"]) > 0.01
    )
    moved = dict(
        data,
        batch=1 - data["batch"],
        head=data["head"].flip(0),
        cell=data["cell"].flip(0),
    )
    for key in ("total_energy", "atomic_energy", "forces"):
        actual = target(moved)[key]
        expected = initial[key].flip(0) if key == "total_energy" else initial[key]
        _compare(
            expected,
            actual,
            "head graph permutation " + key,
            representation_axes=(-1,) if key == "forces" else (),
        )
    restored = copy.deepcopy(target)
    restored.load_state_dict(target.state_dict())
    _compare(
        restored(dict(data))["total_energy"],
        initial["total_energy"],
        "head state reload",
        representation_axes=(),
    )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "bad",
    [
        torch.tensor([0.5, 1.0]),
        torch.tensor([True, False]),
        torch.tensor([-1, 0]),
        torch.tensor([2, 0]),
        torch.tensor([0]),
        torch.tensor([[0], [1]]),
    ],
)
def test_model_rejects_invalid_canonical_head_routes(bad):
    _, target, _ = _models(torch.float32, "cpu")
    data = model_input(
        convert_atomic_data(
            [_frame(torch.float32, "cpu", "a"), _frame(torch.float32, "cpu", "b")],
            r_max=2.0,
            species=SpeciesTable((1, 6)),
            heads=target.heads,
        )
    )
    data["head"] = bad
    with pytest.raises((ValueError, RuntimeError), match="head"):
        target(data)


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("heads", [[], ["a", "a"], "a", ["a", None]])
def test_head_declaration_validation_precedes_frame_construction(heads):
    with pytest.raises(ValueError, match="unique names"):
        convert_atomic_data(
            _frame(torch.float32, "cpu"),
            r_max=2.0,
            species=SpeciesTable((1, 6)),
            heads=heads,
        )


@pytest.mark.model
@pytest.mark.parity
def test_raw_numeric_heads_are_rejected_without_index_guessing():
    data = _frame(torch.float32, "cpu")
    data["head"] = 1
    with pytest.raises(ValueError, match="Raw head labels"):
        convert_atomic_data(
            data, r_max=2.0, species=SpeciesTable((1, 6)), heads=["a", "b"]
        )


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
def test_multihead_compiled_outputs_and_parameter_gradient(
    dtype, device, _compile_scope
):
    _, target, _ = _models(dtype, device)
    data = model_input(
        convert_atomic_data(
            [_frame(dtype, device, "b"), _frame(dtype, device, "a")],
            r_max=2.0,
            species=SpeciesTable((1, 6)),
            dtype=dtype,
            heads=target.heads,
        )
    )
    compiled = torch.compile(target, fullgraph=True)
    eager = target(dict(data))
    actual = compiled(dict(data))
    for key in ("total_energy", "forces"):
        _compare(
            eager[key],
            actual[key],
            "multihead compiled " + key,
            representation_axes=(-1,) if key == "forces" else (),
        )
    parameters = tuple(target.parameters())
    gradients = [
        torch.autograd.grad(
            out["total_energy"].square().sum(), parameters, allow_unused=True
        )
        for out in (eager, actual)
    ]
    for parameter, a, b in zip(parameters, *gradients):
        assert (a is None) == (b is None)
        if a is not None:
            _compare(
                a,
                b,
                "multihead compiled parameter",
                representation_axes=tuple(range(parameter.ndim)),
            )
