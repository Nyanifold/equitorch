"""QHFlow2 实际来源的独立进程对拍。

位置按物理 SO(3) 向量变换，矩阵条件和输出按双轨道轴变换。
时间与参数为标量。置换同时作用于节点、时间、条件矩阵与 pair 域。
输出协向量随矩阵双轴同步变换时，梯度按输入的对偶表示变换。
Hessian 方向随输入表示同步变换。数值对拍在同一点使用相同协向量，误差采用最大样本表示 L2。
"""

import importlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path = [
    entry for entry in sys.path if Path(entry or ".").resolve() != Path(__file__).parent
]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "references/QHFlow2/QHFlow2/src"))
if os.environ.get("EQT_QHFLOW2_FAIRCHEM_PATH"):
    sys.path.insert(0, os.environ["EQT_QHFLOW2_FAIRCHEM_PATH"])

import torch  # noqa: E402
from e3nn import o3  # noqa: E402
from torch_geometric.data import Data  # noqa: E402
from models.QHFlow2_equivariant import QHFlow2_order_fixed, QHFlow2_O3  # noqa: E402
from equitorch.convert.models.qhflow2 import (  # noqa: E402
    from_reference,
    convert_output,
    convert_atomic_data,
    verify_conversion,
    convert_weights,
)  # noqa: E402
from equitorch.convert.base.verification import compare_tensor  # noqa: E402
from equitorch.convert.base.report import ConversionError  # noqa: E402
from equitorch.nn.models.qhflow2 import QHFlow2  # noqa: E402


torch.set_num_threads(1)
dtype, device, profile = getattr(torch, sys.argv[1]), sys.argv[2], sys.argv[3]
torch.set_default_dtype(dtype)
if device == "cuda":
    # 当前 torch_cluster 扩展只编译了 CPU，离散邻居指派保持来源算法。
    reference_geometry = importlib.import_module("models.QHFlow_so2_v5_1")
    original_radius_graph = reference_geometry.radius_graph

    def cpu_radius_graph(position, radius, batch, **kwargs):
        return original_radius_graph(
            position.detach().cpu(), radius, batch.cpu(), **kwargs
        ).to(position.device)

    reference_geometry.radius_graph = cpu_radius_graph
torch.manual_seed(42)
projected = profile == "o3"
conditioned = profile != "minimal"
model_class = QHFlow2_O3 if projected else QHFlow2_order_fixed
if profile == "upcast":
    torch.set_default_dtype(torch.float32)
source = (
    model_class(
        hidden_size=4,
        bottle_hidden_size=2,
        num_gnn_layers=2,
        num_ham_gnn_layers=2,
        use_block_H=conditioned,
        use_block_S=conditioned,
        radius_embed_dim=6,
    )
    .to(device=device)
    .eval()
)
if profile != "mixed":
    source.to(dtype=dtype)
if profile == "upcast":
    torch.set_default_dtype(dtype)
# 真实未训练参数保持来源初始化，条件配置同时验证部分冻结。
if profile == "conditioned":
    source.node_attr_backbone.sphere_embedding.weight.requires_grad_(False)
if profile == "mixed":
    torch.set_default_dtype(torch.float32)
native, conversion = from_reference(source)
if profile == "mixed":
    assert torch.get_default_dtype() == torch.float32
    assert (
        native.distance_expansion._alpha.dtype
        == source.distance_expansion._alpha.dtype
        == torch.float32
    )
    torch.set_default_dtype(dtype)
assert conversion.complete
assert sum(p.numel() for p in source.parameters()) == sum(
    p.numel() for p in native.parameters()
)

n = 5
position = torch.tensor(
    [
        [0.1, 0.2, 0.3],
        [1.0, 0.3, 0.5],
        [0.3, 1.2, -0.2],
        [5.1, 0.2, 0.1],
        [6.0, 0.5, -0.3],
    ],
    device=device,
)


def symmetric():
    matrix = torch.randn(n, 14, 14, device=device) * 0.2
    return (matrix + matrix.mT) * 0.5


data = Data(
    pos=position,
    atoms=torch.tensor([[6], [1], [8], [7], [6]], device=device),
    batch=torch.tensor([0, 0, 0, 1, 1], device=device),
    ptr=torch.tensor([0, 3, 5], device=device),
    natoms=torch.tensor([3, 2], device=device),
    cell=torch.zeros(2, 3, 3, device=device),
    t=torch.tensor([0.13, 0.29], device=device),
    diagonal_init_ham=symmetric(),
    diagonal_overlap=symmetric(),
)
h = symmetric()
prepared = convert_atomic_data(data, target=native)
keys = ("hamiltonian_diagonal_blocks", "hamiltonian_non_diagonal_blocks")
metrics = {}
budget = (
    dict(atol=2e-5, rtol=2e-5)
    if dtype == torch.float32
    else dict(atol=2e-10, rtol=2e-9)
)


def compare(a, b, name, axes=(-2, -1)):
    result = compare_tensor(a, b, representation_axes=axes, name=name, **budget)
    metrics[name] = dict(
        worst_l2=result.worst_l2,
        relative_l2=result.relative_l2,
        reference_norm=result.reference_norm,
    )


def source_call(graph, matrix):
    # 来源对逐图时间的分派已在当前 QH9 主干实现。
    torch.manual_seed(711)
    return source(graph.clone(), matrix, keep_blocks=True)


def native_call(graph, matrix):
    torch.manual_seed(711)
    return native(graph, matrix)


expected = source_call(data, h)
actual = native_call(prepared, h)
converted = convert_output(actual, native)
assert converted.keys() == expected.keys()
for key in expected:
    if key == "full_edge_index":
        assert torch.equal(expected[key], converted[key])
    else:
        axes = (-2, -1) if key in keys else (() if key == "node_attr_init" else (-1,))
        compare(expected[key], converted[key], "public_output/" + key, axes)
assert (
    native.node_attr_backbone.sphere_embedding.weight.requires_grad
    == source.node_attr_backbone.sphere_embedding.weight.requires_grad
)
for key in keys:
    compare(expected[key], actual[key], "forward/" + key)
assert torch.equal(expected["full_edge_index"], prepared["pair_index"].flip(0))

node_time = data.clone()
node_time.t = data.t[data.batch]
node_time_result = native_call(convert_atomic_data(node_time, target=native), h)
node_time_source = source_call(node_time, h)
for key in keys:
    compare(node_time_source[key], node_time_result[key], "node_time/" + key)
    compare(actual[key], node_time_result[key], "time_dispatch/" + key)
if projected:
    source.batch_branches = True
    batched_projection = source_call(data, h)
    for key in keys:
        compare(batched_projection[key], actual[key], "batched_o3/" + key)
    source.batch_branches = False

# 独立重载和状态 roundtrip。
restored = QHFlow2(**native.config).to(device)
restored.load_state_dict(native.state_dict(), strict=True)
torch.manual_seed(711)
roundtrip = restored(prepared, h)
for key in keys:
    compare(actual[key], roundtrip[key], "roundtrip/" + key)

# 实际权重迁移的事务拒绝应保持目标原有状态。
snapshot = {key: value.clone() for key, value in native.state_dict().items()}
original = native.config["max_radius"]
native.config["max_radius"] += 1
try:
    convert_weights(source, native)
    raise AssertionError("Expected structural conversion rejection")
except ConversionError:
    pass
finally:
    native.config["max_radius"] = original
assert all(
    torch.equal(value, native.state_dict()[key]) for key, value in snapshot.items()
)

# 来源 AO 变换明确包含物理坐标的循环置换。
rotation = o3.rand_matrix(dtype=dtype, device=device)
permutation_basis = torch.eye(3, dtype=dtype, device=device)[[1, 2, 0]]
ao_irreps = o3.Irreps("3x0e+2x1o+1x2e")
for operation, matrix in (
    ("rotation", rotation),
    ("translation", torch.eye(3, dtype=dtype, device=device)),
):
    d = ao_irreps.D_from_matrix(
        (permutation_basis @ matrix @ permutation_basis.T).cpu()
    ).to(device)
    rotated = data.clone()
    rotated.pos = data.pos @ matrix.T + position.new_tensor([0.31, -0.27, 0.19])
    for key in ("diagonal_init_ham", "diagonal_overlap"):
        rotated[key] = d @ data[key] @ d.T
    result = native_call(convert_atomic_data(rotated, target=native), d @ h @ d.T)
    for key in keys:
        compare(d @ actual[key] @ d.T, result[key], operation + "/" + key)

if projected:
    d = torch.diag(native.ao_parity)
    reflected = data.clone()
    reflected.pos = -data.pos
    for key in ("diagonal_init_ham", "diagonal_overlap"):
        reflected[key] = d @ data[key] @ d
    result = native_call(convert_atomic_data(reflected, target=native), d @ h @ d)
    for key in keys:
        compare(d @ actual[key] @ d, result[key], "inversion/" + key)

permutation = torch.tensor([2, 0, 1, 4, 3], device=device)
permuted = data.clone()
for key in ("pos", "atoms", "diagonal_init_ham", "diagonal_overlap"):
    permuted[key] = data[key][permutation]
result = native_call(convert_atomic_data(permuted, target=native), h[permutation])
compare(actual[keys[0]][permutation], result[keys[0]], "permutation/diagonal")
old_pairs = {
    tuple(edge): index for index, edge in enumerate(actual["pair_index"].T.tolist())
}
route = [
    old_pairs[tuple(edge)] for edge in permutation[result["pair_index"]].T.tolist()
]
compare(actual[keys[1]][route], result[keys[1]], "permutation/pairs")

# 联合连续输入、全部来源权重梯度、混合导数及三个参数 HVP。
verification = verify_conversion(
    source,
    native,
    data,
    h,
    conversion=conversion,
    seed=711,
    atol=budget["atol"],
    rtol=budget["rtol"],
)
assert verification.fully_verified, verification.not_checked
for key, value in verification.comparisons.items():
    metrics["verification/" + key] = dict(
        worst_l2=value.worst_l2,
        relative_l2=value.relative_l2,
        reference_norm=value.reference_norm,
    )
print(
    json.dumps(
        dict(
            dtype=str(dtype),
            device=device,
            profile=profile,
            parameters=sum(p.numel() for p in source.parameters()),
            scope=sorted(verification.scope),
            metrics=metrics,
        )
    )
)
