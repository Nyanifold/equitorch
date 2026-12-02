"""Framework degree matrices use declared domains and checkpoint block order.

Features, input gradients and HVPs carry SO(3) components. Copies/channels and
weight/bias coordinates are invariant. Checkpoint degree-row permutations are
constant layout metadata absorbed into parameter conversion. Source classes and
forward methods stay unchanged. Comparisons use component L2 or full parameter
Frobenius coordinates, including the exact conversion Jacobian.
"""

import copy
import importlib
import importlib.util
from pathlib import Path

import pytest
import torch
from torch.func import functional_call

from equitorch.convert import ConversionError, verify_module_conversion
from equitorch.nn.models.equiformer_v2 import SO3_LinearV2
from equitorch.nn.models.equiformer_v3 import SO3_Linear as V3Linear
from equitorch.nn.models.fairchem import SO3_Linear as UMANative
from equitorch.tests.utils.harness import _joint
from equitorch.tests.utils.metrics import _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.fixture(scope="module")
def originals():
    from equitorch.tests.utils.equiformer_v2 import _REF
    from equitorch.tests.utils.equiformer_v3 import REF

    path = (
        Path(__file__).resolve().parents[4]
        / "references/fairchem/src/fairchem/core/models/uma/nn/so3_layers.py"
    )
    spec = importlib.util.spec_from_file_location("_original_uma_so3_contract", path)
    uma = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(uma)
    return {
        "equiformer_v2": (
            _REF["so3"].SO3_LinearV2,
            SO3_LinearV2,
            _REF["so3"].SO3_Embedding,
        ),
        "equiformer_v3": (REF["so3"].SO3Linear, V3Linear, None),
        "fairchem": (uma.SO3_Linear, UMANative, None),
    }


def _source_call(module, value, embedding):
    if embedding is None:
        return module(value)
    data = embedding(0, [module.lmax], module.in_features, value.device, value.dtype)
    data.set_embedding(value)
    return module(data).embedding


_PROFILES = [
    (framework, degree, permuted)
    for framework in ("equiformer_v2", "equiformer_v3", "fairchem")
    for degree, permuted in ((0, False), (2, False), (2, True))
    if not (framework == "fairchem" and permuted)
]


@pytest.mark.parity
@pytest.mark.parametrize("framework,lmax,permuted", _PROFILES)
def test_original_degree_row_conversion_compiled_joint_hvps(
    originals, framework, lmax, permuted, dtype, device
):
    source_cls, target_cls, embedding = originals[framework]
    source = source_cls(2, 3, lmax).to(device=device, dtype=dtype)
    target = target_cls(2, 3, lmax).to(device=device, dtype=dtype)
    if permuted:
        checkpoint = source.state_dict()
        row_order = source.expand_index.new_tensor([2, 0, 1])
        checkpoint["expand_index"] = row_order.index_select(
            0, checkpoint["expand_index"]
        )
        source.load_state_dict(checkpoint)
    converter = importlib.import_module("equitorch.convert.models." + framework).convert_weights
    conversion = converter(source, target)
    x = torch.randn((lmax + 1) ** 2, 3, 2, dtype=dtype, device=device).transpose(0, 1)
    verification = verify_module_conversion(
        source,
        target,
        x,
        reference_forward=lambda module, value: {
            "features": _source_call(module, value, embedding)
        },
        target_forward=lambda module, value: {"features": module(value)},
        outputs={"features": (-2,)},
        loss_key="features",
        conversion=conversion,
        energy_is_scalar=False,
        input_axes=(-2,),
    )
    assert verification.passed
    weight_map = next(
        item.apply for item in conversion.transforms if item.target == "linear.weights"
    )
    bias_map = next(
        item.apply for item in conversion.transforms if item.target == "linear.bias"
    )

    def actual(value, weight, bias):
        return functional_call(
            target,
            {"linear.weights": weight_map(weight), "linear.bias": bias_map(bias)},
            (value,),
        )

    def definition(value, weight, bias):
        if embedding is None:
            return functional_call(source, {"weight": weight, "bias": bias}, (value,))
        data = embedding(0, [lmax], 2, value.device, value.dtype)
        data.set_embedding(value)
        return functional_call(
            source, {"weight": weight, "bias": bias}, (data,)
        ).embedding

    _joint(
        actual,
        definition,
        (x, source.weight, source.bias),
        (-2,),
        ((-2,), (-3, -2, -1), tuple(range(source.bias.ndim))),
        "actual framework SO3 degree rows",
    )
    for element in (0, 1):
        spec = target.linear.irreps_in
        rotated = symmetry.rotate_features(x, spec, element=element)
        expected = symmetry.rotate_features(
            target(x), target.linear.irreps_out, element=element
        )
        symmetry.assert_equivariant(target(rotated), expected)
    for clone in (copy.deepcopy(target), copy.deepcopy(target).float().to(dtype=dtype)):
        clone.load_state_dict(target.state_dict())
        assert torch.equal(clone(x), target(x))
    assert (
        target(x[:0]).shape
        == _source_call(source, x[:0], embedding).shape
        == (0, (lmax + 1) ** 2, 3)
    )
    with pytest.raises(ValueError):
        target(x.unsqueeze(1).transpose(-1, -2))


@pytest.mark.parity
@pytest.mark.parametrize("framework", ["equiformer_v2", "equiformer_v3", "fairchem"])
def test_equal_parameter_count_different_degree_channel_domain_rejects_atomically(
    originals, framework, dtype, device
):
    source_cls, target_cls, _ = originals[framework]
    source = source_cls(3, 2, 1).to(device=device, dtype=dtype)
    target = target_cls(2, 2, 2).to(device=device, dtype=dtype)
    assert source.weight.numel() == target.linear.weight_numel
    before = {key: value.clone() for key, value in target.state_dict().items()}
    converter = importlib.import_module("equitorch.convert.models." + framework).convert_weights
    with pytest.raises(ConversionError, match="declarations"):
        converter(source, target)
    assert all(
        torch.equal(value, target.state_dict()[key]) for key, value in before.items()
    )


@pytest.mark.parity
@pytest.mark.parametrize("problem", ["duplicate_rows", "within_irrep"])
def test_invalid_source_checkpoint_expansion_is_rejected(originals, problem):
    source_cls, target_cls, _ = originals["equiformer_v3"]
    source = source_cls(2, 3, 2)
    checkpoint = source.state_dict()
    if problem == "duplicate_rows":
        checkpoint["expand_index"].zero_()
    else:
        checkpoint["expand_index"][2] = 2
    source.load_state_dict(checkpoint)
    target = target_cls(2, 3, 2)
    before = {key: value.clone() for key, value in target.state_dict().items()}
    converter = importlib.import_module("equitorch.convert.models.equiformer_v3").convert_weights
    with pytest.raises(ConversionError, match="expansion"):
        converter(source, target)
    assert all(
        torch.equal(value, target.state_dict()[key]) for key, value in before.items()
    )


@pytest.mark.parity
def test_actual_v2_source_bias_policy_is_preserved(originals):
    source_cls, _, _ = originals["equiformer_v2"]
    source = source_cls(2, 3, 2, bias=False)
    assert source.bias is not None
    target = SO3_LinearV2(2, 3, 2, bias=False)
    with pytest.raises(ConversionError, match="bias"):
        importlib.import_module("equitorch.convert.models.equiformer_v2").convert_weights(
            source, target
        )


@pytest.mark.parity
@pytest.mark.parametrize("cls", [SO3_LinearV2, V3Linear, UMANative])
@pytest.mark.parametrize("degree", [True, False, -1, 1.5, float("inf")])
def test_angular_constructor_domain_rejects_before_rng(cls, degree):
    before = torch.get_rng_state()
    with pytest.raises(ValueError, match="Require integer"):
        cls(2, 3, degree)
    assert torch.equal(before, torch.get_rng_state())
