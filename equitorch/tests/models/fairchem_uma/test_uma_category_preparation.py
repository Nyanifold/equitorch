"""Prepared UMA categories preserve raw physical conditions and routed AD.

Raw charges/spins and category ids are invariant. Position gradients/HVPs are
Cartesian vectors, latent coefficients carry their declared SO(3) action, and
parameter comparisons retain full source-coordinate Frobenius norms. Random
tables have no continuous category AD. Source forwards are used unmodified.
"""

import copy
from dataclasses import replace

import pytest
import torch

from equitorch.convert import ConversionError
from equitorch.convert.models.fairchem import (
    convert_atomic_data,
    convert_charge_spin_embedding,
    convert_weights,
)
from equitorch.data import prepare_conditions
from equitorch.nn.models.fairchem.embedding import ChgSpinEmbedding
from equitorch.tests.utils.uma_expert_backbone_helpers import _pair, _data, _basis
from equitorch.tests.utils.metrics import _check, _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils import symmetry
from equitorch.tests.utils.fairchem import RefData

dtype, device = symmetry.dtype, symmetry.device


@pytest.fixture
def _compile_scope():
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("target", ["charge", "spin"])
def test_actual_uma_table_category_order_and_source_parameter_hvps(
    target, dtype, device
):
    from fairchem.core.models.uma.nn.embedding import ChgSpinEmbedding as Original

    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        source = Original("rand_emb", target, 4, grad=True).to(device)
        native = ChgSpinEmbedding("rand_emb", target, 4, grad=True).to(device)
    finally:
        torch.set_default_dtype(previous)
    report = convert_charge_spin_embedding(source, native)
    raw = torch.tensor(
        [-1.75, -0.25, 0.9, 2.25] if target == "charge" else [0.0, 0.9, 1.9, 2.25],
        dtype=dtype,
        device=device,
    )
    ids = prepare_conditions(
        {target: raw},
        (native.condition_spec,),
        num_nodes=0,
        num_graphs=4,
        device=device,
        dtype=dtype,
    )[target]
    expected = (raw + (100 if target == "charge" else 0)).long()
    assert torch.equal(ids, expected)
    x = torch.randn(4, 1, 1, 4, dtype=dtype, device=device)
    _check(
        source,
        native,
        report,
        x,
        reference_call=lambda m, v: m(raw)[:, None, None] * v,
        target_call=lambda m, v: m(ids)[:, None, None] * v,
        input_hvp_projections=3,
    )
    with pytest.raises(ValueError, match="integer tensor"):
        native(raw)


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("experts", [0, 3])
@pytest.mark.parametrize("balance", [False, True])
def test_actual_categorical_backbone_physical_fields_and_joint_derivatives(
    experts, balance, dtype, device
):
    source, native, report = _pair(
        dtype, device, experts=experts, embedding_type="rand_emb", balance=balance
    )
    raw = _data(dtype, device)
    raw["charge"] = torch.tensor([-1.75, 2.25], dtype=dtype, device=device)
    raw["spin"] = torch.tensor([0.9, 1.9], dtype=dtype, device=device)
    current = convert_atomic_data(raw, 5.0, condition_specs=native.condition_specs)
    assert current["charge"] is raw["charge"] and current["spin"] is raw["spin"]
    assert torch.equal(
        current["conditions"]["charge"], torch.tensor([98, 102], device=device)
    )
    basis = _basis(dtype, device)

    def rc(module, value):
        return module(RefData(**dict(raw, pos=value)))["node_embedding"][:, :, None]

    def tc(module, value):
        return basis(module(dict(current, pos=value))["node_embedding"])[:, :, None]

    _check(
        source,
        native,
        report,
        raw["pos"],
        reference_call=rc,
        target_call=tc,
        input_hvp_projections=3,
        input_representation_axes=(-1,),
        objective=lambda y: y.square().sum() / 6,
    )
    if balance:
        captured = []
        handle = native.norm.register_forward_pre_hook(
            lambda module, args: captured.append(args[0])
        )
        try:
            native(dict(current))
        finally:
            handle.remove()
        for column, target in [(0, raw["charge"]), (1, raw["spin"] - 1)]:
            totals = torch.zeros(2, dtype=dtype, device=device).scatter_add(
                0, current["batch"], captured[0][:, 0, column]
            )
            _compare(
                totals, target, "raw physical balance target", representation_axes=()
            )


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
def test_categorical_backbone_compiled_joint_ad_and_export(
    dtype, device, _compile_scope
):
    source, native, _ = _pair(dtype, device, experts=0, embedding_type="rand_emb")
    raw = _data(dtype, device)
    data = convert_atomic_data(raw, 5.0, condition_specs=native.condition_specs)
    state = dict(native.named_parameters())

    def objective(parameters, value):
        output = torch.func.functional_call(
            native, parameters, (dict(data, pos=value),)
        )["node_embedding"]
        return (output.square().sum() / 6).sin()

    def bundle(parameters, value, directions, tangent):
        return torch.func.jvp(
            torch.func.grad(objective, argnums=(0, 1)),
            (parameters, value),
            (directions, tangent),
        )

    directions = {n: torch.randn_like(p) for n, p in state.items()}
    tangent = torch.randn_like(data["pos"])
    expected = bundle(state, data["pos"], directions, tangent)
    observed = torch.compile(bundle, fullgraph=True)(
        state, data["pos"], directions, tangent
    )
    for a, b in zip(
        torch.utils._pytree.tree_leaves(expected),
        torch.utils._pytree.tree_leaves(observed),
    ):
        _compare(
            a,
            b,
            "categorical backbone compiled joint AD",
            representation_axes=tuple(range(a.ndim)),
            second=True,
        )
    exported = torch.export.export(native, (dict(data),)).module()
    _compare(
        native(dict(data))["node_embedding"],
        exported(dict(data))["node_embedding"],
        "categorical backbone export",
        representation_axes=(-2,),
    )


@pytest.mark.model
@pytest.mark.parity
def test_merged_experts_pin_prepared_category_values(dtype, device):
    _, native, _ = _pair(dtype, device, embedding_type="rand_emb")
    raw = _data(dtype, device)
    raw["charge"].zero_()
    raw["spin"].fill_(1.0)
    data = convert_atomic_data(raw, 5.0, condition_specs=native.condition_specs)
    merged = native.merge_experts(data, system=0)
    _compare(
        native(dict(data))["node_embedding"],
        merged(dict(data))["node_embedding"],
        "categorical expert merge",
        representation_axes=(-2,),
    )
    changed = dict(
        data, conditions={k: v.clone() for k, v in data["conditions"].items()}
    )
    changed["conditions"]["charge"] += 1
    with pytest.raises(ValueError, match="Prepared category differs"):
        merged(changed)
    restored = copy.deepcopy(merged)
    restored.load_state_dict(merged.state_dict())
    _compare(
        merged(dict(data))["node_embedding"],
        restored(dict(data))["node_embedding"],
        "category merge reload",
        representation_axes=(-2,),
    )


@pytest.mark.model
@pytest.mark.parity
def test_uma_schema_mismatch_rejects_conversion_atomically():
    from fairchem.core.models.uma.nn.embedding import ChgSpinEmbedding as Original

    source = Original("rand_emb", "charge", 4, grad=True)
    native = ChgSpinEmbedding("rand_emb", "charge", 4, grad=True)
    native.condition_spec = replace(
        native.condition_spec, category_cast="truncate_first"
    )
    previous = copy.deepcopy(native.state_dict())
    with pytest.raises(ConversionError, match="schema differs"):
        convert_charge_spin_embedding(source, native)
    assert all(torch.equal(previous[k], v) for k, v in native.state_dict().items())


@pytest.mark.model
@pytest.mark.parity
def test_backbone_schema_copy_is_checked():
    source, native, _ = _pair(
        torch.float32, "cpu", experts=0, embedding_type="rand_emb"
    )
    native.condition_specs = ()
    with pytest.raises(ConversionError, match="condition declarations"):
        convert_weights(source, native)
