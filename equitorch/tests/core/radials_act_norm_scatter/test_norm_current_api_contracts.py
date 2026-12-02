"""Current scalar normalization APIs reject removed inert constructor fields.

Every quantity is an invariant scalar. Inputs, gradients and Hessian directions
use independent scalar coordinates. Actual normalization constants are compared
to the declared theory table and elementwise definitions, with scalar L2 errors.
GGNN source/framework equivalence is exercised by its unchanged component and
complete-model oracles after removal of metadata-only product proxies.
"""

import copy
import importlib
import inspect
import re

import pytest
import torch

from equitorch import (
    NormalizedActivation,
    NormalizedSiLU,
    NormalizedSoftplus,
    NormalizedShiftedSoftplus,
    NormalizedGeLU,
    NormalizedMish,
    NormalizedSigmoid,
    NormalizedTanh,
)
from equitorch.core.normalized_activation import _THEORY_C
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry
from equitorch.tests.utils.allegro import default_dtype

dtype, device = symmetry.dtype, symmetry.device
CLASSES = (
    ("SiLU", NormalizedSiLU),
    ("Softplus", NormalizedSoftplus),
    ("ShiftedSoftplus", NormalizedShiftedSoftplus),
    ("GeLU", NormalizedGeLU),
    ("Mish", NormalizedMish),
    ("Sigmoid", NormalizedSigmoid),
    ("Tanh", NormalizedTanh),
)


@pytest.mark.contract
def test_core_public_exports_have_primitive_ownership():
    from equitorch import core

    assert len(core.__all__) == len(set(core.__all__))
    assert all(
        getattr(core, name).__module__.startswith("equitorch.core.") for name in core.__all__
    )


@pytest.mark.contract
def test_inherited_and_namedtuple_constructor_docs_match_runtime_signature():
    from equitorch import ChanneledIrreps
    from equitorch.nn import ScalarLayerNorm

    for cls in (ChanneledIrreps, ScalarLayerNorm):
        documented = set(
            re.findall(r"^        (\w+) \([^\n]+\):", cls.__doc__, re.MULTILINE)
        )
        assert documented == set(inspect.signature(cls).parameters)


@pytest.mark.contract
def test_o2_public_exports_have_canonical_module_paths():
    import equitorch
    from equitorch.core import o2

    modules = {
        "FourierBasis": "fourier",
        "ZRotation": "fourier",
        "RepresentationMatrixO2": "fourier",
        "RepresentationActionO2": "fourier",
        "representation_from_matrix_o2": "fourier",
        "GateO2": "gate",
        "SO2RealGate": "gate",
        "LinearO2": "linear",
        "SO2Linear": "linear",
        "NormO2": "norm",
        "SO2RealNorm": "norm",
        "TensorProductO2": "tensor_product",
        "FullTensorProductO2": "tensor_product",
        "SO2TensorProduct": "tensor_product",
        "SO2FullTensorProduct": "tensor_product",
    }
    assert set(o2.__all__) == set(modules)
    for name, module in modules.items():
        cls = getattr(o2, name)
        assert cls.__module__ == f"equitorch.core.o2.{module}"
        assert cls is getattr(importlib.import_module(cls.__module__), name)
        assert cls is getattr(equitorch, name)


@pytest.mark.contract
@pytest.mark.parametrize("name,cls", CLASSES)
@pytest.mark.parametrize(
    "keyword,value", [("seed", 4), ("n_samples", 10), ("rms_normalize", True)]
)
def test_predefined_normalization_rejects_removed_sampling_fields(
    name, cls, keyword, value
):
    with pytest.raises(TypeError, match=keyword):
        cls(**{keyword: value})


@pytest.mark.contract
def test_generic_normalization_rejects_removed_rms_switch():
    with pytest.raises(TypeError, match="rms_normalize"):
        NormalizedActivation(torch.tanh, rms_normalize=True)


@pytest.mark.contract
def test_current_theory_modes_scalar_gradient_three_hvps_and_reload(dtype, device):
    for name, cls in CLASSES:
        for index, mode in enumerate(("second_moment", "variance")):
            with default_dtype(dtype):
                model = cls(mode=mode).to(device)
            x = torch.randn(5, 3, dtype=dtype, device=device).requires_grad_()
            a = model.activation(x) / _THEORY_C[name][index]
            b = model(x)
            _compare(a, b, "current theory " + name, representation_axes=())
            grads = [
                torch.autograd.grad(v.sin().sum(), x, create_graph=True)[0]
                for v in (a, b)
            ]
            _compare(*grads, "theory scalar gradient", representation_axes=())
            for _ in range(3):
                direction = torch.randn_like(x)
                hvps = [
                    torch.autograd.grad((g * direction).sum(), x, retain_graph=True)[0]
                    for g in grads
                ]
                _compare(
                    *hvps,
                    "theory scalar three HVP",
                    second=True,
                    representation_axes=(),
                )
            clone = copy.deepcopy(model)
            clone.load_state_dict(model.state_dict())
            assert torch.equal(clone(x), b)
