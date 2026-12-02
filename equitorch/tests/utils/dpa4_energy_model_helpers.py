"""Shared dpa4 energy model helpers.

Kept separate from test modules so callers share state without importing tests.
"""

import importlib
import torch
from equitorch.tests.utils.dpa4_descriptor_helpers import _reference, _graph
from equitorch.tests.utils.dpa4_fitting_helpers import _fitting
from equitorch.tests.utils.metrics import _compare


def _model(
    dtype,
    device,
    *,
    bridge=False,
    exclude=False,
    condition=False,
    ordinary=False,
    mixed_types=True,
):
    descriptor = _reference(
        dtype,
        device,
        **(dict(inner_clamp_r_inner=0.4, inner_clamp_r_outer=0.8) if bridge else {}),
    )
    fitting = _fitting(
        dtype,
        device,
        ordinary=ordinary,
        mixed_types=mixed_types,
        **(
            dict(
                numb_fparam=2,
                numb_aparam=1,
                dim_case_embd=3,
                case_film_embd=not ordinary,
            )
            if condition
            else {}
        ),
    )
    cls = importlib.import_module("deepmd.pt.model.model.sezm_model").SeZMModel
    module = cls(
        descriptor=descriptor,
        fitting=fitting,
        type_map=["H", "O"],
        use_compile=False,
        enable_tf32=False,
        atom_exclude_types=[1] if exclude else [],
        bridging_method="zbl" if bridge else "none",
    ).to(device)
    with torch.no_grad():
        module.atomic_model.out_bias.copy_(
            torch.tensor([[[0.3], [0.7]]], device=device)
        )
        module.atomic_model.out_std.fill_(7.0)  # Source energy does not multiply std
    return module


def _inputs(dtype, device, *, images=False):
    x, types, edges, mask = _graph(dtype, device)
    positions = x[:, 0, 0].reshape(2, 3, 3)
    if images:
        positions = torch.cat(
            (positions, positions[:, 1:2] + positions.new_tensor([3.7, 0.2, -0.1])),
            dim=1,
        )
    width = positions.shape[1]
    frame = edges[0] // 3
    scatter = torch.stack((frame * width + edges[0] % 3, frame * width + edges[1] % 3))
    if images:
        scatter[0, 0] = 3
        scatter[0, 6] = 7
    flat = positions.reshape(-1, 3)
    vectors = flat[scatter[0]] - flat[scatter[1]]
    return dict(
        coord=positions,
        atype=types,
        edge_index=edges,
        edge_vec=vectors,
        edge_scatter_index=scatter,
        edge_mask=mask,
        fparam=torch.randn(2, 2, dtype=dtype, device=device),
        aparam=torch.randn(2, 3, 1, dtype=dtype, device=device),
    )


def _source_call(module, inputs):
    return module.forward_lower(**inputs, do_atomic_virial=True)


def _compare_outputs(source, native, dtype):
    for sk, tk in (("atom_energy", "atomic_energy"), ("energy", "total_energy")):
        a, b = source[sk].reshape(-1, 1, 1, 1), native[tk].reshape(-1, 1, 1, 1)
        assert a.dtype == b.dtype
        _compare(a.to(dtype), b.to(dtype), "model_" + tk)
    for sk, tk in (
        ("extended_force", "forces"),
        ("virial", "virial"),
        ("extended_virial", "atomic_virial"),
    ):
        a, b = source[sk], native[tk]
        assert a.dtype == b.dtype
        if tk == "forces":
            a, b = a.reshape(-1, 3, 1, 1), b.reshape(-1, 3, 1, 1)
            axes = (-3,)
        else:
            a, b = a.reshape(-1, 3, 3), b.reshape(-1, 3, 3)
            axes = (-2, -1)
        _compare(a.to(dtype), b.to(dtype), "model_" + tk, representation_axes=axes)
