"""Original EquFlash V2 conversions and shared combination contracts.

Features carry declared O(3) irreps; edge displacements/forces/edge gradients
are Cartesian polar vectors. Energy, species, graph ids, parameter coordinates
and radial weights are invariant. Stress transforms on both Cartesian axes.
Squared representation losses produce covariant input gradients/Hessian-vector
products and invariant parameter derivatives. Every comparison retains L2 axes.
"""

import copy
from itertools import product
import json
import pytest
import torch

from equitorch.nn.models.ggnn import EquFlashV2
from equitorch.convert.models.ggnn import convert_weights, verify_conversion
from equitorch.tests.utils.ggnn import import_reference_equflash_v2
from equitorch.tests.utils import symmetry

from equitorch.tests.utils.ggnn_v2_helpers import (
    configuration as configuration,
    data as data,
    build as build,
)

dtype = symmetry.dtype
device = symmetry.device


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "conv,nonlinear,architecture,ff",
    [
        case
        for case in list(
            product(
                ["full", "efficient"],
                ["gate", "bilinear_gate", "symmetric_contraction"],
                ["equflash", "nequip"],
                ["feedforward", "identity"],
            )
        )
        if not (case[1] == "bilinear_gate" and case[2] == "nequip")
    ],
)
def test_v2_whole_network_valid_architecture_combinations(
    conv, nonlinear, architecture, ff, dtype, device, record_property
):
    torch.manual_seed(143)
    reference, target = build(
        configuration(conv, nonlinear, architecture, ff), dtype, device
    )
    conversion = convert_weights(reference, target)
    assert conversion.complete
    for flag in (False, True):
        assert sum(
            p.numel() for p in reference.parameters() if p.requires_grad == flag
        ) == sum(p.numel() for p in target.parameters() if p.requires_grad == flag)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        result = verify_conversion(
            reference, target, data(dtype, device), conversion=conversion
        )
    finally:
        torch.set_default_dtype(previous)
    assert result.fully_verified
    grouped = {}
    for name, value in result.comparisons.items():
        key = name.split("/")[0]
        grouped[key] = max(grouped.get(key, 0), value.worst_l2)
    record_property(
        "verification",
        json.dumps(
            dict(
                dtype=str(dtype),
                device=device,
                scope=sorted(result.scope),
                max_l2=grouped,
            )
        ),
    )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "conv,ff", list(product(["full", "efficient"], ["feedforward", "identity"]))
)
def test_original_nequip_bilinear_declared_shape_mismatch_is_explicit(conv, ff):
    cfg = configuration(conv, "bilinear_gate", "nequip", ff)
    original = import_reference_equflash_v2()
    with pytest.raises(ValueError, match="declares output irreps"):
        EquFlashV2(copy.deepcopy(cfg))
    # Original network itself cannot run this declaration: its bilinear output
    # has more copies than the configured feed-forward/next interaction expects.
    reference = original.EquFlashV2(copy.deepcopy(cfg))
    with pytest.raises(RuntimeError, match="size|shape"):
        reference(data(torch.get_default_dtype(), "cpu"))


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "conv,ff", list(product(["full", "efficient"], ["feedforward", "identity"]))
)
def test_nequip_bilinear_scalar_only_valid_source(conv, ff, dtype, device):
    cfg = configuration(conv, "bilinear_gate", "nequip", ff)
    cfg["irreps_manual"] = ["3x0e", "3x0e", "3x0e"]
    reference, target = build(cfg, dtype, device)
    report = convert_weights(reference, target)
    assert verify_conversion(
        reference, target, data(dtype, device), conversion=report
    ).fully_verified


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "conv,architecture", list(product(["full", "efficient"], ["equflash", "nequip"]))
)
def test_joint_degree_three_actual_model(conv, architecture, dtype, device):
    cfg = configuration(conv, "symmetric_contraction", architecture)
    cfg["interaction_kwargs"]["nonlinear_kwargs"]["contraction_degree"] = 3
    cfg["feedforward_kwargs"]["nonlinear_kwargs"]["contraction_degree"] = 3
    reference, target = build(cfg, dtype, device)
    report = convert_weights(reference, target)
    assert verify_conversion(
        reference, target, data(dtype, device), conversion=report
    ).fully_verified


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "conv,architecture", list(product(["full", "efficient"], ["equflash", "nequip"]))
)
def test_mixed_parity_gate_norm_model_source(conv, architecture, dtype, device):
    cfg = configuration(conv, "gate", architecture)
    # Source's actual Gate output is odd scalar, even scalar, then higher blocks.
    cfg["irreps_manual"] = ["3x0e", "3x0o+3x0e+3x1o+3x1e+3x2o+3x2e", "3x0e"]
    cfg["interaction_kwargs"]["sc_type"] = "linear"
    reference, target = build(cfg, dtype, device)
    report = convert_weights(reference, target)
    assert verify_conversion(
        reference, target, data(dtype, device), conversion=report
    ).fully_verified


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("frozen_radial", [False, True])
def test_global_species_permutation_and_radial_state_kind(frozen_radial, dtype, device):
    cfg = configuration("efficient", "gate")
    cfg["radial_basis"]["trainable_coeff"] = not frozen_radial
    cfg["shift"] = {1: 0.2, 6: -0.4, 8: 1.1}
    cfg["scale"] = {1: 0.7, 6: 1.3, 8: 0.9}
    reference, _ = build(cfg, dtype, device)
    changed = copy.deepcopy(cfg)
    changed["type_map"] = {8: 0, 1: 1, 6: 2}
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        target = EquFlashV2(changed).to(device)
    finally:
        torch.set_default_dtype(previous)
    report = convert_weights(reference, target)
    assert verify_conversion(
        reference, target, data(dtype, device, species=target.node_embedding.species), conversion=report
    ).fully_verified
    assert (
        "edge_embedding.basis_function.coeffs" in dict(target.named_buffers())
    ) == frozen_radial


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "problem",
    ["cutoff", "species", "architecture", "extra_frozen", "radial_trainability"],
)
def test_semantic_or_state_mismatch_is_atomic(problem):
    from equitorch.convert import ConversionError

    cfg = configuration()
    reference, _ = build(cfg, torch.float32, "cpu")
    changed = copy.deepcopy(cfg)
    if problem == "cutoff":
        changed["cutoff"] = 6.0
    elif problem == "species":
        changed["type_map"] = {1: 0, 7: 1, 8: 2}
    elif problem == "architecture":
        changed["interaction_type"] = "nequip"
    elif problem == "radial_trainability":
        changed["radial_basis"]["trainable_coeff"] = False
    else:
        reference.register_parameter(
            "extra_frozen", torch.nn.Parameter(torch.ones(2), requires_grad=False)
        )
    target = EquFlashV2(changed)
    before = {key: value.clone() for key, value in target.state_dict().items()}
    with pytest.raises(ConversionError):
        convert_weights(reference, target)
    for key, value in target.state_dict().items():
        torch.testing.assert_close(value, before[key])


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("conv", ["full", "efficient"])
def test_checkpoint_no_grad_and_graph_permutations(conv, dtype, device):
    cfg = configuration(conv, "bilinear_gate")
    reference, target = build(cfg, dtype, device)
    convert_weights(reference, target)
    batch = data(dtype, device)
    target.eval()
    reference.eval()
    expected = target({key: value.clone() for key, value in batch.items()})
    with torch.no_grad():
        actual = target({key: value.clone() for key, value in batch.items()})
        source = reference({key: value.clone() for key, value in batch.items()})
    for key in expected:
        from equitorch.convert.base.verification import compare_tensor

        compare_tensor(
            actual[key],
            expected[key],
            representation_axes=(-1,) if key in ("forces", "stress") else (),
            atol=1e-10 if dtype == torch.float64 else 1e-5,
            rtol=1e-8 if dtype == torch.float64 else 1e-4,
            name="target no_grad " + key,
        )

        compare_tensor(
            source[key],
            actual[key],
            representation_axes=(-1,) if key in ("forces", "stress") else (),
            atol=1e-10 if dtype == torch.float64 else 1e-5,
            rtol=1e-8 if dtype == torch.float64 else 1e-4,
            name="V2 no_grad " + key,
        )
    _, restored = build(cfg, dtype, device)
    restored.load_state_dict(target.state_dict())
    restored.eval()
    copied = copy.deepcopy(target)
    for model in (restored, copied):
        check = model({key: value.clone() for key, value in batch.items()})
        for key in expected:
            compare_tensor(
                check[key],
                expected[key],
                representation_axes=(-1,) if key in ("forces", "stress") else (),
                atol=1e-10 if dtype == torch.float64 else 1e-5,
                rtol=1e-8 if dtype == torch.float64 else 1e-4,
                name="target checkpoint " + key,
            )
    nodes = torch.tensor([2, 0, 1], device=device)
    inverse = torch.argsort(nodes)
    edges = torch.tensor([4, 2, 0, 5, 1, 3], device=device)
    moved = {key: value.clone() for key, value in batch.items()}
    for key in ("atomic_numbers", "atom_types", "pos", "batch"):
        moved[key] = moved[key][nodes]
    moved["edge_index"] = inverse[moved["edge_index"][:, edges]]
    moved["edge_vec"] = moved["edge_vec"][edges]
    actual = target(moved)
    for key in ("energy", "stress", "atomic_energy", "forces"):
        desired = (
            expected[key][nodes]
            if key in ("atomic_energy", "forces")
            else expected[key]
        )
        compare_tensor(
            actual[key],
            desired,
            representation_axes=(-1,) if key in ("forces", "stress") else (),
            atol=1e-10 if dtype == torch.float64 else 1e-5,
            rtol=1e-8 if dtype == torch.float64 else 1e-4,
            name="graph permutation " + key,
        )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "kind,scale",
    list(product(["gate", "bilinear_gate", "symmetric_contraction"], [2, 2 / 3])),
)
def test_nonlinear_expansion_and_fractional_source_multiplicities(
    kind, scale, dtype, device
):
    cfg = configuration("efficient", kind)
    cfg["interaction_kwargs"]["nonlinear_kwargs"]["irreps_scale"] = scale
    cfg["feedforward_kwargs"]["nonlinear_kwargs"]["irreps_scale"] = scale
    reference, target = build(cfg, dtype, device)
    report = convert_weights(reference, target)
    assert verify_conversion(
        reference, target, data(dtype, device), conversion=report
    ).fully_verified


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "conv,parity", list(product(["full", "efficient"], [True, False]))
)
def test_energy_force_stress_and_gradient_group_actions(conv, parity, dtype, device):
    from equitorch.convert.base.verification import compare_tensor

    cfg = configuration(conv, "gate")
    cfg["is_parity"] = parity
    if not parity:
        cfg["irreps_manual"] = ["3x0e", "3x0e+3x1e+3x2e", "3x0e"]
    reference, target = build(cfg, dtype, device)
    report = convert_weights(reference, target)
    assert verify_conversion(
        reference, target, data(dtype, device), conversion=report
    ).fully_verified
    assert target.edge_embedding.spherical.irreps_out.has_parity == parity
    assert all(value.has_parity == parity for value in target.irreps_manual)
    original = data(dtype, device)
    base = target({key: value.clone() for key, value in original.items()})
    for improper in (False, True) if parity else (False,):
        R = symmetry.rotation_matrix(dtype, device)
        if improper:
            R = -R
        moved = {key: value.clone() for key, value in original.items()}
        moved["edge_vec"] = moved["edge_vec"] @ R.T
        moved["pos"] = moved["pos"] @ R.T
        moved["cell"] = moved["cell"] @ R.T
        if improper:
            # Cell basis vectors may be relabeled; retain a positive, invariant
            # physical volume after reflecting the Cartesian frame.
            moved["cell"] = moved["cell"][:, [1, 0, 2]]
        transformed = target(moved)
        expected = {
            **base,
            "forces": base["forces"] @ R.T,
            "stress": (R @ base["stress"].reshape(-1, 3, 3) @ R.T).flatten(-2),
        }
        for key in base:
            compare_tensor(
                transformed[key],
                expected[key],
                representation_axes=(-1,) if key in ("forces", "stress") else (),
                atol=1e-9 if dtype == torch.float64 else 1e-5,
                rtol=1e-7 if dtype == torch.float64 else 1e-4,
                name="V2 group " + key,
            )

        def gradient(batch):
            value = batch["edge_vec"].detach().requires_grad_(True)
            batch = {**batch, "edge_vec": value}
            output = target.forward_energy(batch)["total_energy"].sum()
            return torch.autograd.grad(output, value)[0]

        compare_tensor(
            gradient(moved),
            gradient(original) @ R.T,
            representation_axes=(-1,),
            atol=1e-9 if dtype == torch.float64 else 1e-5,
            rtol=1e-7 if dtype == torch.float64 else 1e-4,
            name="V2 edge gradient group",
        )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("conv", ["full", "efficient"])
@pytest.mark.parametrize("nonlinear", ["bilinear_gate", "symmetric_contraction"])
def test_so3_conversion_maps_nonlinear_coefficients(conv, nonlinear):
    cfg = configuration(conv, nonlinear)
    cfg.update(
        is_parity=False,
        irreps_manual=["3x0e", "3x0e+3x1e+3x2e", "3x0e"],
    )
    dtype, device = torch.float64, "cpu"
    reference, target = build(cfg, dtype, device)
    report = convert_weights(reference, target)
    assert verify_conversion(
        reference, target, data(dtype, device), conversion=report
    ).fully_verified


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("conv", ["full", "efficient"])
def test_checkpoint_schema_portable_between_cpu_and_cuda(conv, dtype):
    from equitorch.convert.base.verification import compare_tensor

    cfg = configuration(conv, "bilinear_gate")
    reference, cpu = build(cfg, dtype, "cpu")
    convert_weights(reference, cpu)
    _, gpu = build(cfg, dtype, "cuda")
    assert set(cpu.state_dict()) == set(gpu.state_dict())
    gpu.load_state_dict(cpu.state_dict())
    first = cpu(data(dtype, "cpu"))
    second = gpu(data(dtype, "cuda"))
    for key in first:
        compare_tensor(
            first[key],
            second[key],
            representation_axes=(-1,) if key in ("forces", "stress") else (),
            atol=1e-10 if dtype == torch.float64 else 1e-5,
            rtol=1e-8 if dtype == torch.float64 else 1e-4,
            name="CPU/CUDA checkpoint " + key,
        )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("conv", ["full", "efficient"])
def test_empty_edges_target_model_and_second_derivatives(conv, dtype, device):
    _, target = build(configuration(conv, "bilinear_gate"), dtype, device)
    batch = data(dtype, device)
    batch["edge_vec"] = batch["edge_vec"][:0]
    batch["edge_index"] = batch["edge_index"][:, :0]
    output = target(batch)
    assert torch.isfinite(output["energy"]).all()
    assert output["forces"].norm() == 0
    assert output["stress"].norm() == 0
    gradient = torch.autograd.grad(
        output["energy"].sum(), batch["edge_vec"], create_graph=True
    )[0]
    assert gradient.shape == (0, 3)
    second = torch.autograd.grad(gradient.sum(), batch["edge_vec"])[0]
    assert second.shape == (0, 3)


@pytest.mark.model
@pytest.mark.equivariance
@pytest.mark.parametrize("conv", ["full", "efficient"])
@pytest.mark.parametrize("is_parity", [True, False])
def test_v2_batched_equivariance(conv, is_parity, dtype, device):
    """EquFlashV2 B >= 2 异构多图批 O(3)/SO(3)、平移、跨图置换与边梯度等变性。"""
    from equitorch.convert.base.verification import compare_tensor
    from equitorch.convert.models.ggnn import convert_atomic_data
    from equitorch.tests.utils.allegro import default_dtype

    torch.manual_seed(214)
    cfg = configuration(conv, "gate")
    cfg["is_parity"] = is_parity
    if not is_parity:
        cfg["irreps_manual"] = ["3x0e", "3x0e+3x1e+3x2e", "3x0e"]
    with default_dtype(dtype):
        target = EquFlashV2(cfg).to(device).eval()

    pos = torch.tensor(
        [
            [0.0, 0.1, 0.0],
            [0.9, -0.2, 0.3],
            [-0.3, 0.8, -0.4],
            [2.0, 0.2, -0.1],
            [2.7, 0.9, 0.5],
        ],
        dtype=dtype,
        device=device,
    )
    edge_index = torch.tensor(
        [[0, 1, 1, 2, 0, 2, 3, 4], [1, 0, 2, 1, 2, 0, 4, 3]],
        dtype=torch.long,
        device=device,
    )
    raw = dict(
        atomic_numbers=torch.tensor([1, 6, 8, 6, 1], device=device),
        pos=pos,
        edge_vec=pos[edge_index[0]] - pos[edge_index[1]],
        edge_index=edge_index,
        batch=torch.tensor([0, 0, 0, 1, 1], dtype=torch.long, device=device),
        natoms=torch.tensor([3, 2], dtype=torch.long, device=device),
        cell=torch.stack(
            [
                torch.tensor([[3.1, 0.2, 0.0], [0.0, 3.2, 0.1], [0.1, 0.0, 3.0]], dtype=dtype, device=device),
                torch.tensor([[3.5, 0.0, 0.2], [-0.1, 3.4, 0.0], [0.0, 0.1, 3.3]], dtype=dtype, device=device),
            ]
        ),
    )
    batch = convert_atomic_data(raw, species=target.node_embedding.species)
    tol = (
        dict(atol=1e-9, rtol=1e-8)
        if dtype == torch.float64
        else dict(atol=2e-5, rtol=2e-4)
    )
    base = target({k: v.clone() for k, v in batch.items()})

    for improper in (False, True) if is_parity else (False,):
        R = symmetry.rotation_matrix(dtype, device) * (-1 if improper else 1)
        moved = {
            **batch,
            "edge_vec": batch["edge_vec"] @ R.T,
            "pos": batch["pos"] @ R.T,
            "cell": batch["cell"] @ R.T,
        }
        if improper:
            moved["cell"] = moved["cell"][:, [1, 0, 2]]
        out_r = target({k: v.clone() for k, v in moved.items()})
        expected = {
            **base,
            "forces": base["forces"] @ R.T,
            "stress": (R @ base["stress"].reshape(-1, 3, 3) @ R.T).flatten(-2),
        }
        for key in base:
            compare_tensor(
                out_r[key],
                expected[key],
                representation_axes=(-1,) if key in ("forces", "stress") else (),
                name="V2 batched O3 " + key,
                **tol,
            )

        def edge_grad(d):
            val = d["edge_vec"].detach().requires_grad_(True)
            out = target.forward_energy({**d, "edge_vec": val})["total_energy"].sum()
            return torch.autograd.grad(out, val)[0]

        compare_tensor(
            edge_grad(moved),
            edge_grad(batch) @ R.T,
            representation_axes=(-1,),
            name="V2 batched edge gradient",
            **tol,
        )

    # Translation invariance
    out_t = target(
        {**batch, "pos": batch["pos"] + batch["pos"].new_tensor([0.35, -0.25, 0.4])}
    )
    for key in base:
        compare_tensor(
            out_t[key],
            base[key],
            representation_axes=(-1,) if key in ("forces", "stress") else (),
            name="V2 batched translation " + key,
            **tol,
        )

    # Cross-graph permutation equivariance
    perm = torch.tensor([3, 1, 4, 0, 2], device=device)
    inv = torch.argsort(perm)
    moved_p = {
        **batch,
        "atomic_numbers": batch["atomic_numbers"][perm],
        "atom_types": batch["atom_types"][perm],
        "pos": batch["pos"][perm],
        "batch": batch["batch"][perm],
        "edge_index": inv[batch["edge_index"]],
    }
    out_p = target(moved_p)
    for key in base:
        desired = base[key][perm] if key in ("atomic_energy", "forces") else base[key]
        compare_tensor(
            out_p[key],
            desired,
            representation_axes=(-1,) if key in ("forces", "stress") else (),
            name="V2 batched perm " + key,
            **tol,
        )

    # Perturbing graph 1 leaves graph 0 unchanged
    pert = {**batch, "edge_vec": batch["edge_vec"].clone()}
    pert["edge_vec"][6:] *= 1.15
    out_pert = target(pert)
    mask0 = batch["batch"] == 0
    compare_tensor(out_pert["energy"][:1], base["energy"][:1], name="V2 iso energy", **tol)
    compare_tensor(
        out_pert["forces"][mask0],
        base["forces"][mask0],
        representation_axes=(-1,),
        name="V2 iso forces",
        **tol,
    )
    compare_tensor(
        out_pert["stress"][:1],
        base["stress"][:1],
        representation_axes=(-1,),
        name="V2 iso stress",
        **tol,
    )
