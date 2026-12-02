"""Fairchem UMA 整网对拍测试（小型配置，参考模块直接 import）。"""

from __future__ import annotations
import pytest

import torch

from equitorch.tests.utils.fairchem import (
    RefData,
    build_energy_model,
    build_eqt_backbone,
    build_gradient_model,
    build_reference_backbone,
    transfer_backbone_weights,
)
from equitorch.nn.models.fairchem import FairchemEnergyModel, FairchemGradientModel
from equitorch.convert.models.fairchem import (
    convert_energy_block,
    convert_linear_force_head,
    convert_stress_head,
)


from equitorch.tests.utils.fairchem_parity_helpers import (
    _data as _data,
    _small_cfg as _small_cfg,
)

def _grad_param_pairs(our_model, ref_bb, ref_head):
    """Read actual one-source parameter maps, including shared normalization."""
    conversion = transfer_backbone_weights(ref_bb, our_model.backbone)
    reference_params = dict(ref_bb.named_parameters())
    pairs = []
    for item in conversion.transforms:
        if (
            len(item.sources) == 1
            and item.sources[0] in reference_params
            and reference_params[item.sources[0]].requires_grad
        ):
            pairs.append((item.sources[0], "backbone." + item.target))
    target_params = dict(our_model.named_parameters())
    for name, parameter in ref_head.named_parameters():
        if parameter.requires_grad and name in target_params:
            pairs.append((name, name))
    return pairs


@pytest.mark.model
@pytest.mark.parity
def test_energy_backward_parity():
    cfg = _small_cfg()
    ref_bb, ref_energy_head, _, our_model = build_energy_model(cfg, direct_forces=False)
    data = _data()
    ref_data = RefData(**data)
    our_data = dict(data)
    our_data["unit_shifts"] = -our_data.pop("cell_offsets")

    pairs = _grad_param_pairs(our_model, ref_bb, ref_energy_head)
    ref_energy = ref_energy_head(ref_data, ref_bb(ref_data))["energy"].sum()
    our_energy = our_model(our_data)["total_energy"].sum()

    our_pn = dict(our_model.named_parameters())
    ref_pn = dict(ref_bb.named_parameters())
    ref_head_pn = dict(ref_energy_head.named_parameters())
    expected_names = {
        name
        for parameters in (ref_pn, ref_head_pn)
        for name, parameter in parameters.items()
        if parameter.requires_grad
    }
    assert {name for name, _ in pairs} == expected_names, (
        "Missing parameter-gradient mappings"
    )

    ref_params = [ref_pn[n] if n in ref_pn else ref_head_pn[n] for n, _ in pairs]
    our_params = [our_pn[o] for _, o in pairs]

    ref_grads = torch.autograd.grad(
        ref_energy, ref_params, allow_unused=True, retain_graph=True
    )
    our_grads = torch.autograd.grad(
        our_energy, our_params, allow_unused=True, retain_graph=True
    )

    checked = 0
    for (ref_name, our_name), rg, og in zip(pairs, ref_grads, our_grads):
        if rg is None or og is None:
            assert rg is None and og is None, (
                f"gradient connectivity differs: {ref_name}"
            )
            continue
        if rg.shape != og.shape:
            # SO2_m_Conv: ref [D_out, D_in] vs our flat
            assert og.flatten().numel() == rg.numel()
            og = og.reshape_as(rg)
        assert torch.allclose(og, rg, atol=1e-4, rtol=1e-4), (
            f"grad mismatch: {ref_name} vs {our_name}, max diff {(og - rg).abs().max()}"
        )
        checked += 1
    assert checked > 10


@pytest.mark.model
@pytest.mark.parity
def test_stress_parity():
    from fairchem.core.models.uma.escn_md import MLP_Stress_Head as RefStressHead

    cfg = _small_cfg()
    ref_bb = build_reference_backbone(cfg)
    our_bb = build_eqt_backbone(cfg)
    transfer_backbone_weights(ref_bb, our_bb)

    ref_head = RefStressHead(ref_bb, reduce="mean")
    from equitorch.nn.models.fairchem import MLP_Stress_Head

    our_head = MLP_Stress_Head(our_bb, reduce="mean")
    convert_stress_head(ref_head, our_head)

    data = _data()
    ref_data = RefData(**data)
    emb = ref_bb(ref_data)
    stress_ref = ref_head(ref_data, emb)["stress"]

    our_data = dict(data)
    our_data["unit_shifts"] = -our_data.pop("cell_offsets")
    emb_our = our_bb(our_data)
    stress_our = our_head(our_data, emb_our)["stress"]

    assert torch.allclose(
        stress_our, stress_ref.to(stress_our.dtype), atol=1e-4, rtol=1e-4
    )


def _batched_data():
    torch.manual_seed(2)
    n1, n2 = 3, 4
    e1, e2 = 4, 5
    N = n1 + n2
    E = e1 + e2
    pos = torch.randn(N, 3)
    atomic_numbers = torch.randint(1, 10, (N,))
    batch = torch.cat(
        [torch.zeros(n1, dtype=torch.long), torch.ones(n2, dtype=torch.long)]
    )
    cell = torch.eye(3).unsqueeze(0).repeat(2, 1, 1) * 10
    cell_offsets = torch.zeros(E, 3, dtype=torch.long)
    src = torch.cat([torch.tensor([0, 1, 2, 0]), torch.tensor([3, 4, 5, 6, 3])])
    dst = torch.cat([torch.tensor([1, 2, 0, 2]), torch.tensor([4, 5, 6, 3, 5])])
    edge_index = torch.stack([src, dst])
    natoms = torch.tensor([n1, n2])
    nedges = torch.tensor([e1, e2])
    charge = torch.zeros(2)
    spin = torch.zeros(2)
    return dict(
        pos=pos,
        atomic_numbers=atomic_numbers,
        batch=batch,
        cell=cell,
        cell_offsets=cell_offsets,
        natoms=natoms,
        nedges=nedges,
        edge_index=edge_index,
        charge=charge,
        spin=spin,
    )


def _build_comprehensive_models(cfg):
    import torch.nn as nn
    from fairchem.core.models.uma.escn_md import (
        Linear_Energy_Head,
        Linear_Force_Head,
        MLP_Stress_Head as RefStressHead,
    )
    from equitorch.nn.models.fairchem import MLP_Stress_Head

    ref_bb = build_reference_backbone(cfg)
    our_bb = build_eqt_backbone(cfg)
    transfer_backbone_weights(ref_bb, our_bb)

    ref_energy = Linear_Energy_Head(ref_bb, reduce="sum")
    ref_force = Linear_Force_Head(ref_bb)
    ref_stress = RefStressHead(ref_bb, reduce="mean")

    C = cfg["sphere_channels"]
    energy_block = nn.Linear(C, 1)
    convert_energy_block(ref_energy.energy_block, energy_block)
    our_model = FairchemEnergyModel(
        our_bb, energy_block=energy_block, reduce="sum", direct_forces=True
    )
    convert_linear_force_head(ref_force, our_model.direct_force_head)

    our_stress = MLP_Stress_Head(our_bb, reduce="mean")
    convert_stress_head(ref_stress, our_stress)

    return dict(
        ref_bb=ref_bb,
        our_bb=our_bb,
        ref_energy=ref_energy,
        ref_force=ref_force,
        ref_stress=ref_stress,
        our_model=our_model,
        our_stress=our_stress,
    )


def _run_models(models, data, fp64=False):
    models = dict(models)
    if fp64:
        for k, v in list(models.items()):
            models[k] = v.double()
        data = {
            k: v.double()
            if isinstance(v, torch.Tensor) and v.dtype == torch.float32
            else v
            for k, v in data.items()
        }

    ref_data = RefData(**data)
    emb = models["ref_bb"](ref_data)
    energy_ref = models["ref_energy"](ref_data, emb)["energy"]
    force_ref = models["ref_force"](ref_data, emb)["forces"]
    stress_ref = models["ref_stress"](ref_data, emb)["stress"]

    our_data = dict(data)
    our_data["unit_shifts"] = -our_data.pop("cell_offsets")
    our_out = models["our_model"](our_data)
    emb_our = models["our_bb"](our_data)
    stress_our = models["our_stress"](our_data, emb_our)["stress"]

    return (
        energy_ref,
        force_ref,
        stress_ref,
        our_out["total_energy"],
        our_out["forces"],
        stress_our,
    )


def _run_comprehensive(cfg, data, fp64=False):
    models = _build_comprehensive_models(cfg)
    return _run_models(models, data, fp64=fp64)


def _assert_close(ours, ref, atol=1e-4, rtol=1e-4):
    assert torch.allclose(ours, ref.to(ours.dtype), atol=atol, rtol=rtol), (
        f"max diff {(ours - ref.to(ours.dtype)).abs().max()}"
    )


@pytest.mark.model
@pytest.mark.parity
def test_comprehensive_configs_parity():
    base = dict(
        max_num_elements=10,
        sphere_channels=4,
        lmax=2,
        mmax=2,
        cutoff=5.0,
        edge_channels=3,
        num_distance_basis=8,
        hidden_channels=5,
        use_dataset_embedding=False,
        otf_graph=False,
    )
    variants = [
        {"num_layers": 1, "ff_type": "grid", "act_type": "gate"},
        {"num_layers": 2, "ff_type": "grid", "act_type": "gate"},
        {"num_layers": 1, "ff_type": "grid", "act_type": "s2"},
        {"num_layers": 1, "ff_type": "spectral", "act_type": "gate"},
    ]
    for var in variants:
        cfg = dict(base)
        cfg.update(var)
        e_ref, f_ref, s_ref, e_our, f_our, s_our = _run_comprehensive(cfg, _data())
        _assert_close(e_our, e_ref, atol=5e-4, rtol=5e-4)
        _assert_close(f_our, f_ref, atol=5e-4, rtol=5e-4)
        _assert_close(s_our, s_ref, atol=5e-4, rtol=5e-4)


@pytest.mark.model
@pytest.mark.parity
def test_batched_parity():
    cfg = _small_cfg()
    e_ref, f_ref, s_ref, e_our, f_our, s_our = _run_comprehensive(cfg, _batched_data())
    _assert_close(e_our, e_ref, atol=2e-4, rtol=2e-4)
    _assert_close(f_our, f_ref, atol=2e-4, rtol=2e-4)
    _assert_close(s_our, s_ref, atol=2e-4, rtol=2e-4)


@pytest.mark.model
@pytest.mark.parity
def test_fp64_parity():
    cfg = _small_cfg()
    e_ref, f_ref, s_ref, e_our, f_our, s_our = _run_comprehensive(
        cfg, _data(), fp64=True
    )
    _assert_close(e_our, e_ref, atol=5e-5, rtol=5e-5)
    _assert_close(f_our, f_ref, atol=5e-5, rtol=5e-5)
    _assert_close(s_our, s_ref, atol=5e-5, rtol=5e-5)


@pytest.mark.model
@pytest.mark.parity
def test_otf_batched_smoke():
    """批量 OTF 图构建 smoke：两个体系，otf_graph=True。"""
    from equitorch.nn.models.fairchem import eSCNMDBackbone

    torch.manual_seed(0)
    C, H, lmax, mmax = 4, 5, 2, 2
    bb = eSCNMDBackbone(
        max_num_elements=10,
        sphere_channels=C,
        lmax=lmax,
        mmax=mmax,
        cutoff=5.0,
        edge_channels=3,
        num_distance_basis=8,
        num_layers=1,
        hidden_channels=H,
        use_dataset_embedding=False,
        otf_graph=True,
    )
    n1, n2 = 3, 4
    N = n1 + n2
    pos = torch.randn(N, 3)
    atomic_numbers = torch.randint(1, 10, (N,))
    batch = torch.cat(
        [torch.zeros(n1, dtype=torch.long), torch.ones(n2, dtype=torch.long)]
    )
    cell = torch.eye(3).unsqueeze(0).repeat(2, 1, 1) * 10
    pbc = torch.ones(2, 3, dtype=torch.bool)
    natoms = torch.tensor([n1, n2])
    charge = torch.zeros(2)
    spin = torch.zeros(2)
    data = dict(
        pos=pos,
        atomic_numbers=atomic_numbers,
        batch=batch,
        cell=cell,
        pbc=pbc,
        natoms=natoms,
        charge=charge,
        spin=spin,
    )
    out = bb(data)
    assert out["node_embedding"].shape == (N, 9, C)


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.cuda
def test_compile_cuda_fullgraph():
    """CUDA compile：整网前向+反向，fullgraph=True 与 eager 一致。"""
    import pytest as _pytest

    if not torch.cuda.is_available():
        _pytest.skip("CUDA not available")

    from equitorch.nn.models.fairchem import eSCNMDBackbone, FairchemEnergyModel

    torch.manual_seed(0)
    dev = "cuda:0"
    C, H, lmax, mmax, N, E = 4, 5, 2, 2, 5, 6
    bb = eSCNMDBackbone(
        max_num_elements=10,
        sphere_channels=C,
        lmax=lmax,
        mmax=mmax,
        cutoff=5.0,
        edge_channels=3,
        num_distance_basis=8,
        num_layers=1,
        hidden_channels=H,
        use_dataset_embedding=False,
    ).to(dev)
    model = FairchemEnergyModel(bb, direct_forces=True).to(dev)

    pos = torch.randn(N, 3, device=dev)
    atomic_numbers = torch.randint(1, 10, (N,), device=dev)
    batch = torch.zeros(N, dtype=torch.long, device=dev)
    cell = torch.eye(3, device=dev).unsqueeze(0) * 10
    unit_shifts = torch.zeros(E, 3, dtype=torch.long, device=dev)
    edge_index = torch.tensor([[0, 1, 2, 3, 4, 0], [1, 2, 3, 4, 0, 1]], device=dev)
    natoms = torch.tensor([N], device=dev)
    nedges = torch.tensor([E], device=dev)
    charge = torch.zeros(1, device=dev)
    spin = torch.zeros(1, device=dev)
    data = dict(
        pos=pos,
        atomic_numbers=atomic_numbers,
        batch=batch,
        cell=cell,
        unit_shifts=unit_shifts,
        edge_index=edge_index,
        natoms=natoms,
        nedges=nedges,
        charge=charge,
        spin=spin,
    )

    model.eval()
    cm = torch.compile(model, fullgraph=True)
    out_eager = model({key: value.clone() for key, value in data.items()})
    out_compiled = cm({key: value.clone() for key, value in data.items()})
    assert torch.allclose(
        out_compiled["total_energy"], out_eager["total_energy"], atol=1e-4, rtol=1e-4
    )
    assert torch.allclose(
        out_compiled["forces"], out_eager["forces"], atol=1e-4, rtol=1e-4
    )

    parameters = tuple(
        parameter for parameter in model.parameters() if parameter.requires_grad
    )
    loss_eager = (
        out_eager["total_energy"].square().sum() + out_eager["forces"].square().sum()
    )
    loss_compiled = (
        out_compiled["total_energy"].square().sum()
        + out_compiled["forces"].square().sum()
    )
    eager_gradients = torch.autograd.grad(loss_eager, parameters)
    compiled_gradients = torch.autograd.grad(loss_compiled, parameters)
    assert sum(torch.linalg.vector_norm(g) for g in eager_gradients) > 0
    for actual, expected in zip(compiled_gradients, eager_gradients):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)


def _structure_to_data(s, cutoff):
    from equitorch.convert.models.fairchem import build_neighborlist

    pos = s["pos"]
    atomic_numbers = s["atomic_numbers"].long()
    cell = s["cell"]
    pbc = s["pbc"].bool()
    edge_index, unit_shifts = build_neighborlist(pos, cutoff, cell=cell, pbc=pbc)
    N = pos.shape[0]
    E = edge_index.shape[1]
    return dict(
        pos=pos,
        atomic_numbers=atomic_numbers,
        batch=torch.zeros(N, dtype=torch.long),
        cell=cell.unsqueeze(0),
        pbc=pbc.unsqueeze(0),
        cell_offsets=-unit_shifts,
        edge_index=edge_index,
        natoms=torch.tensor([N]),
        nedges=torch.tensor([E]),
        charge=torch.zeros(1),
        spin=torch.zeros(1),
    )


@pytest.mark.model
@pytest.mark.parity
def test_all_fixtures_parity():
    from equitorch.data.fixtures import load_mp, load_qm9

    cfg = _small_cfg()
    cfg["max_num_elements"] = 100
    models = _build_comprehensive_models(cfg)
    structures = load_mp(8, dtype=torch.float32) + load_qm9(32, dtype=torch.float32)
    for s in structures:
        data = _structure_to_data(s, cfg["cutoff"])
        e_ref, f_ref, s_ref, e_our, f_our, s_our = _run_models(models, data)
        _assert_close(e_our, e_ref, atol=5e-3, rtol=5e-3)
        _assert_close(f_our, f_ref, atol=5e-3, rtol=5e-3)
        _assert_close(s_our, s_ref, atol=5e-3, rtol=5e-3)


@pytest.mark.model
@pytest.mark.parity
def test_gradient_stress_parity():
    from fairchem.core.models.uma.escn_md import MLP_EFS_Head

    cfg = _small_cfg(direct_forces=False, regress_forces=True, regress_stress=True)
    ref_bb = build_reference_backbone(cfg)
    our_bb = build_eqt_backbone(cfg)
    transfer_backbone_weights(ref_bb, our_bb)

    ref_head = MLP_EFS_Head(ref_bb, reduce="sum", wrap_property=False)
    C, H = cfg["sphere_channels"], cfg["hidden_channels"]
    energy_block = torch.nn.Sequential(
        torch.nn.Linear(C, H),
        torch.nn.SiLU(),
        torch.nn.Linear(H, H),
        torch.nn.SiLU(),
        torch.nn.Linear(H, 1),
    )
    convert_energy_block(ref_head.energy_block, energy_block)
    our_model = FairchemGradientModel(our_bb, energy_block=energy_block, reduce="sum")

    data = _data()
    data["pos"] = data["pos"].requires_grad_(True)
    ref_data = RefData(**data)
    ref_out = ref_head(ref_data, ref_bb(ref_data))

    our_data = dict(data)
    our_data["unit_shifts"] = -our_data.pop("cell_offsets")
    our_data["pos"] = our_data["pos"].clone().requires_grad_(True)
    our_out = our_model(our_data)

    _assert_close(our_out["total_energy"], ref_out["energy"], atol=1e-4, rtol=1e-4)
    _assert_close(our_out["forces"], ref_out["forces"], atol=1e-4, rtol=1e-4)
    _assert_close(
        our_out["stress"].reshape(-1, 9), ref_out["stress"], atol=1e-4, rtol=1e-4
    )


@pytest.mark.model
@pytest.mark.parity
def test_balance_channels_parity():
    """charge/spin 通道平衡对拍。"""
    import math

    cfg = _small_cfg(charge_balanced_channels=[0, 1], spin_balanced_channels=[2])
    ref_bb = build_reference_backbone(cfg)
    our_bb = build_eqt_backbone(cfg)
    transfer_backbone_weights(ref_bb, our_bb)

    data = _data()
    ref_data = RefData(**data)
    torch.manual_seed(123)
    ref_out = ref_bb(ref_data)["node_embedding"]

    our_data = dict(data)
    our_data["unit_shifts"] = -our_data.pop("cell_offsets")
    torch.manual_seed(123)
    our_out = our_bb(our_data)["node_embedding"]

    B = torch.tensor(
        [
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, -0.5, 0.0, math.sqrt(3.0) / 2.0],
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -math.sqrt(3.0) / 2.0, 0.0, -0.5],
        ],
        dtype=torch.float32,
    )
    transformed = torch.empty_like(our_out)
    transformed[:, 0:1, :] = our_out[:, 0:1, :]
    transformed[:, 1:4, :] = our_out[:, 1:4, :][:, [2, 0, 1], :]
    transformed[:, 4:9, :] = torch.einsum("nlc,lm->nmc", our_out[:, 4:9, :], B)
    assert torch.allclose(transformed, ref_out, atol=1e-3)


@pytest.mark.model
@pytest.mark.parity
def test_mlp_efs_head_parity():
    """equitorch MLP_EFS_Head（autograd 力+应力） vs 参考。"""
    from fairchem.core.models.uma.escn_md import MLP_EFS_Head as RefHead
    from equitorch.nn.models.fairchem import MLP_EFS_Head

    cfg = _small_cfg(direct_forces=False, regress_forces=True, regress_stress=True)
    ref_bb = build_reference_backbone(cfg)
    our_bb = build_eqt_backbone(cfg)
    transfer_backbone_weights(ref_bb, our_bb)

    ref_head = RefHead(ref_bb, reduce="sum", wrap_property=False)
    our_head = MLP_EFS_Head(our_bb, reduce="sum", wrap_property=False)
    convert_energy_block(ref_head.energy_block, our_head.energy_block)

    data = _data()
    data["pos"] = data["pos"].requires_grad_(True)
    ref_data = RefData(**data)
    ref_out = ref_head(ref_data, ref_bb(ref_data))

    our_data = dict(data)
    our_data["unit_shifts"] = -our_data.pop("cell_offsets")
    our_data["pos"] = our_data["pos"].clone().requires_grad_(True)
    emb_our = our_bb(our_data)
    our_out = our_head(our_data, emb_our)

    _assert_close(our_out["energy"], ref_out["energy"], atol=1e-4, rtol=1e-4)
    _assert_close(our_out["forces"], ref_out["forces"], atol=1e-4, rtol=1e-4)
    _assert_close(
        our_out["stress"].reshape(-1, 9), ref_out["stress"], atol=1e-4, rtol=1e-4
    )


@pytest.mark.model
@pytest.mark.parity
def test_hessian_parity():
    """autograd Hessian 对拍。"""
    from fairchem.core.models.uma.escn_md import MLP_EFS_Head as RefHead
    from equitorch.nn.models.fairchem import MLP_EFS_Head

    cfg = _small_cfg(direct_forces=False, regress_forces=True, regress_hessian=True)
    ref_bb = build_reference_backbone(cfg)
    our_bb = build_eqt_backbone(cfg)
    transfer_backbone_weights(ref_bb, our_bb)

    ref_head = RefHead(ref_bb, reduce="sum", wrap_property=False)
    our_head = MLP_EFS_Head(our_bb, reduce="sum", wrap_property=False)
    convert_energy_block(ref_head.energy_block, our_head.energy_block)

    data = _data()
    data["pos"] = data["pos"].requires_grad_(True)
    ref_data = RefData(**data)
    ref_out = ref_head(ref_data, ref_bb(ref_data))

    our_data = dict(data)
    our_data["unit_shifts"] = -our_data.pop("cell_offsets")
    our_data["pos"] = our_data["pos"].clone().requires_grad_(True)
    our_out = our_head(our_data, our_bb(our_data))

    _assert_close(our_out["hessian"], ref_out["hessian"], atol=1e-4, rtol=1e-4)


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.cuda
def test_compile_cuda_variants():
    """CUDA compile：s2 / spectral / 2 层前向 smoke。"""
    import pytest as _pytest

    if not torch.cuda.is_available():
        _pytest.skip("CUDA not available")

    from equitorch.nn.models.fairchem import eSCNMDBackbone, FairchemEnergyModel

    torch.manual_seed(0)
    dev = "cuda:0"
    C, H, lmax, mmax, N, E = 4, 5, 2, 2, 5, 6
    variants = [
        {"num_layers": 1, "ff_type": "grid", "act_type": "s2"},
        {"num_layers": 1, "ff_type": "spectral", "act_type": "gate"},
        {"num_layers": 2, "ff_type": "grid", "act_type": "gate"},
    ]
    for var in variants:
        bb = eSCNMDBackbone(
            max_num_elements=10,
            sphere_channels=C,
            lmax=lmax,
            mmax=mmax,
            cutoff=5.0,
            edge_channels=3,
            num_distance_basis=8,
            hidden_channels=H,
            use_dataset_embedding=False,
            **var,
        ).to(dev)
        model = FairchemEnergyModel(bb, direct_forces=True).to(dev)
        data = dict(
            pos=torch.randn(N, 3, device=dev),
            atomic_numbers=torch.randint(1, 10, (N,), device=dev),
            batch=torch.zeros(N, dtype=torch.long, device=dev),
            cell=torch.eye(3, device=dev).unsqueeze(0) * 10,
            unit_shifts=torch.zeros(E, 3, dtype=torch.long, device=dev),
            edge_index=torch.tensor(
                [[0, 1, 2, 3, 4, 0], [1, 2, 3, 4, 0, 1]], device=dev
            ),
            natoms=torch.tensor([N], device=dev),
            nedges=torch.tensor([E], device=dev),
            charge=torch.zeros(1, device=dev),
            spin=torch.zeros(1, device=dev),
        )
        cm = torch.compile(model, fullgraph=True)
        out = cm(data)
        assert out["total_energy"].shape == (1,)
        assert out["forces"].shape == (N, 3)


@pytest.mark.model
@pytest.mark.parity
def test_energy_parity():
    cfg = _small_cfg()
    ref_bb, ref_energy_head, _, our_model = build_energy_model(cfg, direct_forces=False)
    data = _data()
    ref_data = RefData(**data)
    ref_energy = ref_energy_head(ref_data, ref_bb(ref_data))["energy"]

    our_data = dict(data)
    our_data["unit_shifts"] = -our_data.pop("cell_offsets")
    our_energy = our_model(our_data)["total_energy"]

    assert torch.allclose(
        our_energy, ref_energy.to(our_energy.dtype), atol=1e-4, rtol=1e-4
    )


@pytest.mark.model
@pytest.mark.parity
def test_direct_force_parity():
    cfg = _small_cfg()
    ref_bb, _, ref_force_head, our_model = build_energy_model(cfg, direct_forces=True)
    data = _data()
    ref_data = RefData(**data)
    ref_forces = ref_force_head(ref_data, ref_bb(ref_data))["forces"]

    our_data = dict(data)
    our_data["unit_shifts"] = -our_data.pop("cell_offsets")
    our_forces = our_model(our_data)["forces"]

    assert torch.allclose(
        our_forces, ref_forces.to(our_forces.dtype), atol=1e-4, rtol=1e-4
    )


@pytest.mark.model
@pytest.mark.parity
def test_autograd_force_parity():
    cfg = _small_cfg(direct_forces=False, regress_forces=True)
    ref_bb, ref_head, our_model = build_gradient_model(cfg)
    data = _data()
    data["pos"] = data["pos"].requires_grad_(True)
    ref_data = RefData(**data)
    ref_out = ref_head(ref_data, ref_bb(ref_data))

    our_data = dict(data)
    our_data["unit_shifts"] = -our_data.pop("cell_offsets")
    our_data["pos"] = our_data["pos"].clone().requires_grad_(True)
    our_out = our_model(our_data)

    assert torch.allclose(
        our_out["total_energy"],
        ref_out["energy"].to(our_out["total_energy"].dtype),
        atol=1e-4,
        rtol=1e-4,
    )
    assert torch.allclose(
        our_out["forces"],
        ref_out["forces"].to(our_out["forces"].dtype),
        atol=1e-4,
        rtol=1e-4,
    )
