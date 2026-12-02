"""Actual routed UMA backbone, scalar router conditions and covariant AD.

Positions/gradients/HVPs are Cartesian vectors; node irreps transform on their m
axis. Composition, charge/spin conditions, expert coefficients and all parameter
coordinates are invariant. Source/native features are compared in the source
basis using the declared fixed basis plan, not a componentwise absolute error.
"""

import copy
import pytest
import torch

from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.tests.utils.fairchem import RefData
from equitorch.tests.utils.metrics import (
    _check as _module_check,
    _compare,
    _METRICS,
    _record_metrics,  # noqa: F401 - autouse evidence fixture
)  # noqa: F401
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils import symmetry

from equitorch.tests.utils.uma_expert_backbone_helpers import (
    _pair as _pair,
    _data as _data,
    _basis as _basis,
)

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "config",
    [
        {},
        {"composition": True},
        {"composition": True, "include_self": True, "normalization": "pnorm"},
        {"shared": True},
        {"checkpoint": True},
        {"projections": "so2m0"},
        {"experts": 0},
    ],
)
def test_actual_routed_uma_backbone(config, dtype, device):
    source, native, report = _pair(dtype, device, **config)
    data = _data(dtype, device)
    basis = _basis(dtype, device)

    def rc(m, x):
        return m(RefData(**dict(data, pos=x)))["node_embedding"][:, :, None]

    def tc(m, x):
        current = dict(data, pos=x)
        current["unit_shifts"] = -current.pop("cell_offsets")
        return basis(m(current)["node_embedding"])[:, :, None]

    _module_check(
        source,
        native,
        report,
        data["pos"],
        reference_call=rc,
        target_call=tc,
        input_hvp_projections=3,
        input_representation_axes=(-1,),
        objective=lambda y: y.square().sum() / 6,
    )
    if source.num_experts:
        _compare(
            source.global_mole_tensors.expert_mixing_coefficients,
            native.global_mole_tensors.expert_mixing_coefficients,
            "actual model router coefficients",
            representation_axes=(),
        )
    assert report.complete
    if config.get("shared"):
        a = native.blocks[0].edge_wise.so2_conv_1.so2_m_conv[0].fc.expert_weights
        b = native.blocks[1].edge_wise.so2_conv_1.so2_m_conv[0].fc.expert_weights
        assert a is b


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.cuda
def test_actual_training_router_rng_and_copy(dtype, device):
    source, native, report = _pair(dtype, device, composition=True, dropout=0.3)
    source.train()
    native.train()
    data = _data(dtype, device)
    basis = _basis(dtype, device)

    def reference(m, x):
        return m(RefData(**dict(data, pos=x)))["node_embedding"]

    def target(m, x):
        current = dict(data, pos=x)
        current["unit_shifts"] = -current.pop("cell_offsets")
        return basis(m(current)["node_embedding"])

    with torch.random.fork_rng(
        devices=[torch.cuda.current_device()] if device == "cuda" else []
    ):
        torch.manual_seed(701)
        a = reference(source, data["pos"])
        cpu_rng = torch.get_rng_state().clone()
        cuda_rng = torch.cuda.get_rng_state().clone() if device == "cuda" else None
        torch.manual_seed(701)
        b = target(native, data["pos"])
        assert torch.equal(cpu_rng, torch.get_rng_state())
        if device == "cuda":
            assert torch.equal(cuda_rng, torch.cuda.get_rng_state())
        _compare(a, b, "training expert backbone", representation_axes=(1,))
    metrics = parameter_gradient_check(
        report,
        source,
        native,
        variable=data["pos"],
        parameter_hvp_projections=3,
        reference_objective=lambda m, x: reference(m, x).square().sum() / 6,
        target_objective=lambda m, x: target(m, x).square().sum() / 6,
    )()
    for name, value in metrics.items():
        _METRICS.append(
            dict(
                name="training expert " + name,
                dtype=str(dtype),
                worst_l2=value.worst_l2,
                reference_norm=value.reference_norm,
            )
        )
    clone = copy.deepcopy(native)
    assert clone.global_mole_tensors.expert_mixing_coefficients is None
    assert (
        clone.blocks[0].edge_wise.so2_conv_1.fc_m0.global_mole_tensors
        is clone.global_mole_tensors
    )
    clone.eval()
    native.eval()
    _compare(
        target(native, data["pos"]),
        target(clone, data["pos"]),
        "runtime context cleared on copy",
        representation_axes=(1,),
    )
    if hasattr(source, "fig"):
        import matplotlib.pyplot as plt

        plt.close(source.fig)
