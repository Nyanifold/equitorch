"""验证当前 QHFlow2 checkpoint 在随参考仓库提供的三个样本上的转换。"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "references/QHFlow2/QHFlow2/src"))
if os.environ.get("EQT_QHFLOW2_FAIRCHEM_PATH"):
    sys.path.insert(0, os.environ["EQT_QHFLOW2_FAIRCHEM_PATH"])

import torch  # noqa: E402
from models import get_model  # noqa: E402
from reproduction.sample_data import read_samples, as_pyg  # noqa: E402
from torch_geometric.data import Batch  # noqa: E402
from equitorch.convert.models.qhflow2 import (  # noqa: E402
    from_reference,
    convert_atomic_data,
    verify_conversion,
)
from equitorch.convert.base.verification import compare_tensor  # noqa: E402
from equitorch.nn import QHFlow2  # noqa: E402


def main():
    """严格加载发布权重，报告每个样本的最大轨道双轴误差。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-gradients", action="store_true")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    args = parser.parse_args()
    torch.set_num_threads(1)
    dtype = getattr(torch, args.dtype)
    torch.set_default_dtype(dtype)
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    config = checkpoint["hyper_parameters"]["conf"]["model"]
    source = get_model(SimpleNamespace(**config)).to(dtype=dtype).eval()
    source.load_state_dict(
        {
            key.removeprefix("model."): value
            for key, value in checkpoint["state_dict"].items()
            if key.startswith("model.")
        },
        strict=True,
    )
    native, conversion = from_reference(source)
    manifest = ROOT / "references/QHFlow2/QHFlow2/examples/qh9stable/manifest.json"
    _, samples = read_samples(manifest)
    records = []
    derivatives = None
    restored_checked = False
    for record, arrays in samples:
        data = Batch.from_data_list([as_pyg(arrays)]).apply(
            lambda value: value.to(dtype=dtype) if value.is_floating_point() else value
        )
        data.t = torch.full((data.pos.shape[0],), 0.37)
        data.cell = torch.zeros(1, 3, 3)
        matrix = data.diagonal_init_ham
        prepared = convert_atomic_data(data, target=native)
        torch.manual_seed(711)
        with torch.no_grad():
            expected = source(data.clone(), matrix, keep_blocks=True)
        torch.manual_seed(711)
        with torch.no_grad():
            actual = native(prepared, matrix)
        comparisons = {}
        for key in ("hamiltonian_diagonal_blocks", "hamiltonian_non_diagonal_blocks"):
            result = compare_tensor(
                expected[key],
                actual[key],
                representation_axes=(-2, -1),
                atol=2e-5 if dtype == torch.float32 else 2e-10,
                rtol=2e-5 if dtype == torch.float32 else 2e-9,
                name=key,
            )
            comparisons[key] = dict(
                worst_l2=result.worst_l2,
                relative_l2=result.relative_l2,
                reference_norm=result.reference_norm,
            )
        records.append(
            dict(dataset_index=record["dataset_index"], comparisons=comparisons)
        )
        if not restored_checked:
            restored = QHFlow2(**native.config).to(dtype=dtype)
            restored.load_state_dict(native.state_dict(), strict=True)
            torch.manual_seed(711)
            with torch.no_grad():
                reloaded = restored(prepared, matrix)
            for key, value in actual.items():
                assert torch.equal(value, reloaded[key]), key
            restored_checked = True
            del restored
        if args.verify_gradients and derivatives is None:
            verification = verify_conversion(
                source,
                native,
                data,
                matrix,
                conversion=conversion,
                seed=711,
                atol=2e-5 if dtype == torch.float32 else 2e-10,
                rtol=2e-5 if dtype == torch.float32 else 2e-9,
            )
            assert verification.fully_verified
            derivatives = {
                "dataset_index": record["dataset_index"],
                "scope": sorted(verification.scope),
                "comparisons": {
                    key: dict(
                        worst_l2=value.worst_l2,
                        relative_l2=value.relative_l2,
                        reference_norm=value.reference_norm,
                    )
                    for key, value in verification.comparisons.items()
                },
            }
    result = dict(
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        parameters=sum(value.numel() for value in source.parameters()),
        complete=conversion.complete,
        config=native.config,
        dtype=args.dtype,
        samples=records,
        derivatives=derivatives,
        strict_state_roundtrip=restored_checked,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
