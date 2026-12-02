"""完整 Hamiltonian、位置梯度和 Hessian 的物理变换律。

主动旋转使 H_ij 变为 D_i H_ij D_j^T，原子置换诱导完整轨道块置换。
Hamiltonian 平方 Frobenius 损失不变，其位置梯度为笛卡尔向量，HVP 通过
同步旋转切向量检验协变性。所有矩阵差异保留两端轨道轴的 Frobenius 范数。
"""
import pytest

import torch

from equitorch.core import RepresentationAction, representation_from_matrix
from equitorch.irreps import Irreps
from equitorch.convert.models.qhnet import from_reference, convert_atomic_data
from equitorch.tests.utils.qhnet import stable_reference
from equitorch.tests.utils.allegro import default_dtype
from equitorch.tests.utils import symmetry
from equitorch.tests.utils.qhnet_model_helpers import _data, _target_inputs
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.model
@pytest.mark.parity
def test_full_hamiltonian_rotation_translation_permutation_and_hessian(dtype, device):
    torch.manual_seed(172)
    with default_dtype(dtype):
        source = stable_reference(
            hidden_size=2, bottle_hidden_size=2, num_gnn_layers=4, radius_embed_dim=3
        )
        target, _ = from_reference(source)
        target = target.to(device)
        raw = _data(dtype)
        prepared = _target_inputs(
            convert_atomic_data(raw), raw["pos"], target.node_embedding.weight
        )

        def run(position):
            return target({**prepared, "pos": position})["hamiltonian"]

        x = prepared["pos"].detach().requires_grad_()
        expected = run(x)
        rotation = symmetry.rotation_matrix(dtype, device)
        orbitals = Irreps("3x0+2x1+1x2")
        action = RepresentationAction(orbitals).to(device=device, dtype=dtype)
        packed = representation_from_matrix(orbitals, rotation[None])
        canonical = action(torch.eye(14, device=device, dtype=dtype), packed).T
        order = target.readout.onsite.orders[0].to_source_index
        orbital_rotation = canonical.index_select(0, order).index_select(1, order)
        mask = torch.tensor([0, 1, 3, 4, 5], device=device)
        hydrogen = orbital_rotation.index_select(0, mask).index_select(1, mask)
        full_rotation = torch.block_diag(hydrogen, orbital_rotation, hydrogen)
        changed = x.detach() @ rotation.T
        changed.requires_grad_()
        observed = run(changed)
        _compare(
            observed,
            full_rotation @ expected @ full_rotation.T,
            "QHNet full SO3 action",
            representation_axes=(-2, -1),
        )
        direction = torch.randn_like(x)
        gradients = []
        curvatures = []
        for position, value, tangent in (
            (x, expected, direction),
            (changed, observed, direction @ rotation.T),
        ):
            gradient = torch.autograd.grad(
                value.square().sum(), position, create_graph=True
            )[0]
            gradients.append(gradient)
            curvatures.append(
                torch.autograd.grad((gradient * tangent).sum(), position)[0]
            )
        _compare(
            gradients[1],
            gradients[0] @ rotation.T,
            "QHNet Cartesian gradient rotation",
            second=True,
            representation_axes=(-1,),
        )
        _compare(
            curvatures[1],
            curvatures[0] @ rotation.T,
            "QHNet Cartesian Hessian rotation",
            second=True,
            representation_axes=(-1,),
        )
        _compare(
            run(x.detach() + x.new_tensor([1.2, -0.7, 0.4])),
            expected,
            "QHNet translation",
            representation_axes=(-2, -1),
        )
        permutation = torch.tensor([2, 0, 1])
        permuted = {
            **raw,
            "pos": raw["pos"][permutation],
            "atoms": raw["atoms"][permutation],
        }
        inputs = _target_inputs(
            convert_atomic_data(permuted), permuted["pos"], target.node_embedding.weight
        )
        matrix = target(inputs)["hamiltonian"]
        indices = torch.tensor(
            [*range(19, 24), *range(0, 5), *range(5, 19)], device=device
        )
        _compare(
            matrix,
            expected.index_select(-2, indices).index_select(-1, indices),
            "QHNet orbital block permutation",
            representation_axes=(-2, -1),
        )


@pytest.mark.model
@pytest.mark.equivariance
def test_batched_hamiltonian_equivariance(dtype, device):
    """QHNet B >= 2 多图批 SO(3)/平移/置换与跨图独立性（含异构块模式与完整矩阵模式）。"""
    from equitorch.nn.models.qhnet import QHNet

    torch.manual_seed(216)
    with default_dtype(dtype):
        target = QHNet(
            hidden_size=4, bottle_hidden_size=2, num_gnn_layers=4, radius_embed_dim=4
        ).to(device).eval()

    rotation = symmetry.rotation_matrix(dtype, device)
    orbitals = Irreps("3x0+2x1+1x2")
    action = RepresentationAction(orbitals).to(device=device, dtype=dtype)
    packed = representation_from_matrix(orbitals, rotation[None])
    canonical = action(torch.eye(14, device=device, dtype=dtype), packed).T
    order = target.readout.onsite.orders[0].to_source_index
    rot14 = canonical.index_select(0, order).index_select(1, order)
    h_slots = torch.tensor([0, 1, 3, 4, 5], device=device)
    rot5 = rot14.index_select(0, h_slots).index_select(1, h_slots)

    # Part 1: Heterogeneous B=2 (natoms=[3, 2]) via keep_blocks=True
    het_raw = dict(
        pos=torch.tensor(
            [
                [0.0, 0.1, 0.0],
                [0.75, -0.2, 0.3],
                [0.2, 0.85, -0.3],
                [3.0, -0.1, 0.2],
                [3.9, 0.6, -0.25],
            ],
            dtype=dtype,
            device=device,
        ),
        atomic_numbers=torch.tensor([1, 8, 1, 6, 1], device=device),
        batch=torch.tensor([0, 0, 0, 1, 1], dtype=torch.long, device=device),
        ptr=torch.tensor([0, 3, 5], dtype=torch.long, device=device),
    )
    het_in = convert_atomic_data(het_raw, cutoff=target.max_radius)
    base_blocks = target(het_in, keep_blocks=True)

    rot_het = convert_atomic_data(
        {**het_raw, "pos": het_raw["pos"] @ rotation.T}, cutoff=target.max_radius
    )
    rot_blocks = target(rot_het, keep_blocks=True)
    _compare(
        rot_blocks["hamiltonian_diagonal_blocks"],
        rot14 @ base_blocks["hamiltonian_diagonal_blocks"] @ rot14.T,
        "QHNet batched diagonal blocks SO3",
        representation_axes=(-2, -1),
    )
    _compare(
        rot_blocks["hamiltonian_non_diagonal_blocks"],
        rot14 @ base_blocks["hamiltonian_non_diagonal_blocks"] @ rot14.T,
        "QHNet batched non-diagonal blocks SO3",
        representation_axes=(-2, -1),
    )

    # Per-graph independent translation & cross-graph isolation
    shift = torch.tensor([[0.4, -0.3, 0.25], [0.0, 0.0, 0.0]], dtype=dtype, device=device)[
        het_raw["batch"]
    ]
    trans_blocks = target(
        convert_atomic_data({**het_raw, "pos": het_raw["pos"] + shift}, cutoff=target.max_radius),
        keep_blocks=True,
    )
    _compare(
        trans_blocks["hamiltonian_diagonal_blocks"],
        base_blocks["hamiltonian_diagonal_blocks"],
        "QHNet batched diagonal blocks translation",
        representation_axes=(-2, -1),
    )
    _compare(
        trans_blocks["hamiltonian_non_diagonal_blocks"],
        base_blocks["hamiltonian_non_diagonal_blocks"],
        "QHNet batched non-diagonal blocks translation",
        representation_axes=(-2, -1),
    )

    pert_pos = het_raw["pos"].clone()
    pert_pos[4] += torch.tensor([0.2, -0.1, 0.15], dtype=dtype, device=device)
    pert_blocks = target(
        convert_atomic_data({**het_raw, "pos": pert_pos}, cutoff=target.max_radius),
        keep_blocks=True,
    )
    _compare(
        pert_blocks["hamiltonian_diagonal_blocks"][:3],
        base_blocks["hamiltonian_diagonal_blocks"][:3],
        "QHNet batched graph isolation",
        representation_axes=(-2, -1),
    )

    # Part 2: Equal-orbital-count B=2 full matrix mode (keep_blocks=False): [6,1,1] + [1,7,1]
    mat_raw = dict(
        pos=torch.tensor(
            [
                [0.0, 0.1, 0.0],
                [0.8, -0.2, 0.3],
                [0.2, 0.9, -0.3],
                [4.0, 0.0, 0.1],
                [4.8, 0.7, -0.2],
                [3.5, -0.6, 0.4],
            ],
            dtype=dtype,
            device=device,
        ),
        atomic_numbers=torch.tensor([6, 1, 1, 1, 7, 1], device=device),
        batch=torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long, device=device),
        ptr=torch.tensor([0, 3, 6], dtype=torch.long, device=device),
    )
    mat_in = convert_atomic_data(mat_raw, cutoff=target.max_radius)
    base_mat = target(mat_in, keep_blocks=False)["hamiltonian"]
    rot_mat = target(
        convert_atomic_data({**mat_raw, "pos": mat_raw["pos"] @ rotation.T}, cutoff=target.max_radius),
        keep_blocks=False,
    )["hamiltonian"]
    g0_rot = torch.block_diag(rot14, rot5, rot5)
    g1_rot = torch.block_diag(rot5, rot14, rot5)
    _compare(
        rot_mat,
        torch.stack((g0_rot @ base_mat[0] @ g0_rot.T, g1_rot @ base_mat[1] @ g1_rot.T)),
        "QHNet batched full matrix SO3",
        representation_axes=(-2, -1),
    )

    # Per-graph node permutation on full matrix mode
    # Permute graph 0 as [1, 2, 0] and graph 1 as [2, 0, 1] -> global [1, 2, 0, 5, 3, 4]
    perm = torch.tensor([1, 2, 0, 5, 3, 4], device=device)
    perm_mat = target(
        convert_atomic_data(
            {
                **mat_raw,
                "pos": mat_raw["pos"][perm],
                "atomic_numbers": mat_raw["atomic_numbers"][perm],
            },
            cutoff=target.max_radius,
        ),
        keep_blocks=False,
    )["hamiltonian"]
    idx0 = torch.tensor([*range(14, 19), *range(19, 24), *range(0, 14)], device=device)
    idx1 = torch.tensor([*range(19, 24), *range(0, 5), *range(5, 19)], device=device)
    exp_perm = torch.stack(
        (
            base_mat[0].index_select(-2, idx0).index_select(-1, idx0),
            base_mat[1].index_select(-2, idx1).index_select(-1, idx1),
        )
    )
    _compare(perm_mat, exp_perm, "QHNet batched full matrix permutation", representation_axes=(-2, -1))
