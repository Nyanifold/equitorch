"""Fairchem MoLE 对拍测试。"""

from __future__ import annotations
import pytest

import sys

import torch
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401

sys.path.insert(0, "references/fairchem/src")

from fairchem.core.models.uma.nn.mole import (  # noqa: E402
    MOLE as RefMOLE,
)
from fairchem.core.models.uma.nn.mole import (  # noqa: E402
    MOLEGlobals as RefMOLEGlobals,
)

from equitorch.nn.models.fairchem.mole import MOLE  # noqa: E402
from equitorch.nn.models.fairchem.mole import MOLEGlobals  # noqa: E402


@pytest.mark.model
@pytest.mark.parity
def test_mole_pytorch_parity():
    torch.manual_seed(0)
    num_experts, in_f, out_f = 3, 4, 5
    ref_g = RefMOLEGlobals(torch.randn(2, num_experts), torch.tensor([3, 3]))
    our_g = MOLEGlobals(
        ref_g.expert_mixing_coefficients.clone(), ref_g.mole_sizes.clone()
    )
    ref = RefMOLE(num_experts, in_f, out_f, ref_g, bias=True)
    our = MOLE(num_experts, in_f, out_f, our_g, bias=True)
    with torch.no_grad():
        our.weights.copy_(ref.weights)
        our.bias.copy_(ref.bias)
    x = torch.randn(6, in_f)
    _compare(ref(x), our(x), "existing MOLE dense parity", representation_axes=())


@pytest.mark.model
@pytest.mark.parity
def test_so2m0_replace_smoke():
    from equitorch.nn.models.fairchem import eSCNMDBackbone
    from equitorch.nn.models.fairchem.mole_utils import convert_model_to_MOLE_model

    torch.manual_seed(0)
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
    )
    convert_model_to_MOLE_model(bb, num_experts=2, mole_type="so2m0", layers_mole=[0])
    bb.global_mole_tensors.expert_mixing_coefficients = torch.randn(1, 2)
    bb.global_mole_tensors.mole_sizes = torch.tensor([E])
    data = dict(
        pos=torch.randn(N, 3),
        atomic_numbers=torch.randint(1, 10, (N,)),
        batch=torch.zeros(N, dtype=torch.long),
        cell=torch.eye(3).unsqueeze(0) * 10,
        unit_shifts=torch.zeros(E, 3, dtype=torch.long),
        edge_index=torch.tensor([[0, 1, 2, 3, 4, 0], [1, 2, 3, 4, 0, 1]]),
        natoms=torch.tensor([N]),
        nedges=torch.tensor([E]),
        charge=torch.zeros(1),
        spin=torch.zeros(1),
    )
    out = bb(data)
    assert out["node_embedding"].shape == (N, 9, C)


@pytest.mark.model
@pytest.mark.parity
def test_explicit_shared_expert_parity():
    from equitorch.nn.experts import ExpertLinear, SegmentPartition

    torch.manual_seed(0)
    num_experts, in_f, out_f = 3, 4, 5
    for B, sizes in [(1, [6]), (2, [3, 3]), (3, [2, 3, 1])]:
        ref_g = RefMOLEGlobals(torch.randn(B, num_experts), torch.tensor(sizes))
        our_g = MOLEGlobals(
            ref_g.expert_mixing_coefficients.clone(), ref_g.mole_sizes.clone()
        )
        ref = RefMOLE(num_experts, in_f, out_f, ref_g, bias=True)
        our = ExpertLinear(num_experts, in_f, out_f, bias=True)
        with torch.no_grad():
            our.weights.copy_(ref.weights)
            our.bias.copy_(ref.bias)
        x = torch.randn(sum(sizes), in_f)
        plan = SegmentPartition.from_sizes(our_g.mole_sizes)
        _compare(
            ref(x),
            our(x, our_g.expert_mixing_coefficients, plan),
            "explicit shared expert parity",
            representation_axes=(),
        )


@pytest.mark.model
@pytest.mark.parity
def test_so2_mole_backbone_parity():
    """mole_type='so2' 整网 MoLE 替换对拍（MOLE_SO2Linear 外部权重路径）。"""
    import math
    import sys as _sys

    _sys.path.insert(0, "references/fairchem/src")
    from fairchem.core.models.uma.escn_md import (
        eSCNMDBackbone as RefBackbone,
    )
    from fairchem.core.models.uma.nn.mole_utils import (
        convert_model_to_MOLE_model as RefConvert,
    )
    from equitorch.nn.models.fairchem import eSCNMDBackbone
    from equitorch.nn.models.fairchem.mole_utils import convert_model_to_MOLE_model
    from equitorch.convert.models.fairchem import convert_weights

    class Data(dict):
        def get(self, key, default=None):
            return super().get(key, default)

    torch.manual_seed(0)
    C, H, lmax, mmax, N, E = 4, 5, 2, 2, 5, 6
    kwargs = dict(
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
        otf_graph=False,
    )
    ref = RefBackbone(**kwargs, radius_pbc_version=1, max_neighbors=20)
    our = eSCNMDBackbone(**kwargs)
    convert_weights(ref, our)

    RefConvert(ref, num_experts=2, mole_type="so2", layers_mole=[0])
    convert_model_to_MOLE_model(our, num_experts=2, mole_type="so2", layers_mole=[0])

    coeffs = torch.randn(1, 2)
    ref.global_mole_tensors.expert_mixing_coefficients = coeffs.clone()
    our.global_mole_tensors.expert_mixing_coefficients = coeffs.clone()
    sizes = torch.tensor([E])
    ref.global_mole_tensors.mole_sizes = sizes.clone()
    our.global_mole_tensors.mole_sizes = sizes.clone()

    report = convert_weights(ref, our)
    assert report.complete

    pos = torch.randn(N, 3)
    atomic_numbers = torch.randint(1, 10, (N,))
    batch = torch.zeros(N, dtype=torch.long)
    cell = torch.eye(3).unsqueeze(0) * 10
    cell_offsets = torch.zeros(E, 3, dtype=torch.long)
    edge_index = torch.tensor([[0, 1, 2, 3, 4, 0], [1, 2, 3, 4, 0, 1]])
    natoms = torch.tensor([N])
    nedges = torch.tensor([E])
    charge = torch.zeros(1)
    spin = torch.zeros(1)
    base = dict(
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
    torch.manual_seed(123)
    ref_out = ref(Data(**base))["node_embedding"]
    our_data = dict(base)
    our_data["unit_shifts"] = -our_data.pop("cell_offsets")
    torch.manual_seed(123)
    our_out = our(our_data)["node_embedding"]

    # l=1 置换 + l=2 基变换
    Bmat = torch.tensor(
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
    transformed[:, 4:9, :] = torch.einsum("nlc,lm->nmc", our_out[:, 4:9, :], Bmat)

    _compare(
        ref_out, transformed, "existing actual MoLE backbone", representation_axes=(-2,)
    )
