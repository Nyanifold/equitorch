"""孤立 Fairchem 977a803 来源，按表示二范数验证 eSCN 及输入/参数导数。"""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path = [
    str(ROOT / "references/fairchem1/src"),
    str(ROOT),
    *[
        entry
        for entry in sys.path
        if Path(entry or ".").resolve() != Path(__file__).parent
    ],
]
import torch  # noqa: E402
from torch_geometric.data import Data  # noqa: E402
from fairchem.core.models.base import HydraModel  # noqa: E402
from fairchem.core.models.escn.escn import eSCN  # noqa: E402

from equitorch.convert.models.escn import convert_atomic_data, from_reference, verify_conversion  # noqa: E402
from equitorch.convert.base.verification import compare_tensor  # noqa: E402


def main():
    dtype, device, profile = sys.argv[1:4]
    torch.set_default_dtype(getattr(torch, dtype))
    torch.set_num_threads(1)
    torch.manual_seed(111)
    multi = profile in ("multi", "hydra", "hydra_flat", "pbc")
    high = profile == "high"
    cfg = dict(
        use_pbc=profile in ("pbc", "pbc_otf"),
        otf_graph=profile in ("otf", "pbc_otf"),
        num_layers=2,
        lmax_list=[2, 1] if multi else ([6] if high else [2]),
        mmax_list=[1, 0] if multi else ([2] if high else [1]),
        sphere_channels=3,
        hidden_channels=4,
        edge_channels=3,
        cutoff=3.0,
        num_sphere_samples=32,
        distance_resolution=0.5,
        distance_function=profile
        if profile in ("sigmoid", "linearsigmoid", "silu")
        else "gaussian",
        regress_forces=profile != "energy_only",
        activation_checkpoint=profile == "checkpoint_frozen",
    )
    if profile.startswith("hydra"):
        reference = HydraModel(
            backbone={"model": "escn_backbone", **cfg},
            heads={
                "energy": {"module": "escn_energy_head", "reduce": "mean"},
                "force": {"module": "escn_force_head"},
            },
            pass_through_head_outputs=profile == "hydra_flat",
        )
    else:
        reference = eSCN(**cfg)
    if profile == "checkpoint_frozen":
        message = reference.layer_blocks[1].message_block.so2_block_target
        message.so2_conv[0].fc1_i.weight.requires_grad_(False)
    reference = reference.to(device)
    graph = Data(
        pos=torch.tensor(
            [
                [0.1, 0.2, 0.3],
                [0.8, -0.1, 0.4],
                [-0.2, 0.8, -0.3],
                [1.0, 0.3, 0.7],
                [1.5, 0.7, 0.5],
            ],
            device=device,
        ),
        edge_index=torch.tensor(
            [[0, 1, 1, 2, 0, 2, 3, 4], [1, 0, 2, 1, 2, 0, 4, 3]],
            device=device,
        ),
        atomic_numbers=torch.tensor([1, 6, 8, 6, 1], device=device),
        batch=torch.tensor([0, 0, 0, 1, 1], device=device),
        natoms=torch.tensor([3, 2], device=device),
    )
    if profile in ("pbc", "pbc_otf"):
        graph.cell = torch.eye(3, device=device).repeat(2, 1, 1) * 2
        graph.cell_offsets = torch.tensor(
            [
                [1, 0, 0],
                [-1, 0, 0],
                [0, 0, 0],
                [0, 0, 0],
                [0, 0, 0],
                [0, 0, 0],
                [0, 1, 0],
                [0, -1, 0],
            ],
            device=device,
        )
        graph.neighbors = torch.tensor([6, 2], device=device)
    native, conversion = from_reference(reference)
    assert conversion.complete
    verification = verify_conversion(reference, native, graph, conversion=conversion)
    assert verification.fully_verified
    if profile == "checkpoint_frozen":
        assert reference.activation_checkpoint
        native.train()
        assert (
            not native.backbone.layers[1]
            .target.frequencies[1]
            .encoders[1]
            .weights.requires_grad
        )
        data = convert_atomic_data(graph, reference=reference)
        torch.manual_seed(29)
        output = native(data)
        assert all(value.isfinite().all() for value in output.values())
        sum(value.square().sum() for value in output.values()).backward()
        assert native.backbone.sphere_embedding.weight.grad.isfinite().all()

    if profile == "compile":

        def evaluate(model):
            pos = graph.pos.detach().clone().requires_grad_()
            batch = {**prepared, "pos": pos}
            output = model(batch)
            objective = sum(value.square().sum() for value in output.values())
            return output, torch.autograd.grad(objective, pos)[0]

        prepared = convert_atomic_data(graph, reference=reference)
        del prepared["edge_vectors"], prepared["edge_lengths"]
        torch.manual_seed(334)
        original, gradient = evaluate(native)
        compiled = torch.compile(native, backend="aot_eager", fullgraph=True)
        torch.manual_seed(334)
        result, actual_gradient = evaluate(compiled)
        for key, value in original.items():
            compare_tensor(
                value,
                result[key],
                representation_axes=() if key == "energy" else (-1,),
                atol=1e-6,
                rtol=1e-5,
                name=key,
            )
        compare_tensor(
            gradient, actual_gradient, representation_axes=(-1,), atol=1e-6, rtol=1e-5
        )

    stats = {}
    for name, item in verification.comparisons.items():
        key = name.split("/")[0]
        stats[key] = max(stats.get(key, 0), item.worst_l2)
    print(json.dumps({"scope": sorted(verification.scope), "max_errors": stats}))


if __name__ == "__main__":
    main()
