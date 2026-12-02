"""在同一 GPU 上比较官方 QHNet 与 equitorch 的逐块 Hamiltonian 执行效率。"""

import argparse
import gc
import json
import os
from pathlib import Path
import statistics
import time
from types import SimpleNamespace

import torch

from equitorch.convert.models.qhnet import convert_atomic_data, from_reference
from equitorch.convert.base.verification import compare_tensor
from equitorch.tests.utils.qhnet import reference_module, stable_reference


def geometry(graphs, device):
    """生成每图八个原子、56 条有向边的非周期分子批次。"""
    generator = torch.Generator().manual_seed(173)
    positions = torch.randn(graphs * 8, 3, generator=generator) * 0.7
    return {
        "pos": positions.to(device).requires_grad_(),
        "atoms": torch.tensor([6, 6, 8, 7, 1, 1, 1, 1] * graphs, device=device)[:, None],
        "batch": torch.arange(graphs, device=device).repeat_interleave(8),
        "ptr": torch.arange(graphs + 1, device=device) * 8,
    }


def measure(call, model, position, training, warmup, repeats, device):
    """测量同步墙钟时间及清空梯度后的增量峰值 allocated 显存。"""
    model.train(training)
    def step():
        model.zero_grad(set_to_none=True)
        position.grad = None
        with torch.set_grad_enabled(training):
            output = call()
            if training:
                loss = sum(value.square().mean() for value in output.values())
                loss.backward()

    for _ in range(warmup):
        step()
    if training and warmup:
        gradients = [position.grad, *(parameter.grad for parameter in model.parameters())]
        if any(not torch.isfinite(value).all() for value in gradients if value is not None):
            raise RuntimeError("Nonfinite gradients invalidate the timing comparison")
    torch.cuda.synchronize(device)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        step()
        torch.cuda.synchronize(device)
        times.append((time.perf_counter() - start) * 1000)
    model.zero_grad(set_to_none=True)
    position.grad = None
    gc.collect()
    torch.cuda.synchronize(device)
    baseline = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    step()
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - baseline
    model.zero_grad(set_to_none=True)
    position.grad = None
    return {
        "median_ms": statistics.median(times),
        "min_ms": min(times),
        "max_ms": max(times),
        "incremental_peak_mib": peak / 2**20,
        "samples_ms": times,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1 or args.warmup < 0:
        parser.error("repeats must be positive and warmup nonnegative")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.set_default_dtype(torch.float32)
    torch.set_num_threads(1)
    torch.manual_seed(172)
    reference = reference_module()
    original_radius_graph = reference.radius_graph
    graph_backend = "native torch_cluster"
    try:
        original_radius_graph(torch.randn(3, 3, device=device), 12.0)
    except RuntimeError as error:
        if "Not compiled with CUDA support" not in str(error):
            raise

        def cpu_radius_graph(pos, radius, batch):
            return original_radius_graph(pos.cpu(), radius, batch.cpu()).to(pos.device)

        reference.radius_graph = cpu_radius_graph
        graph_backend = "reference CPU torch_cluster radius_graph plus device transfers, included in timing"
    report = {
        "device": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "dtype": "float32",
        "eqt_execution": "auto",
        "weighted_tp_grouping": os.environ.get("EQT_WEIGHTED_TP_GROUPING", "1"),
        "threads": torch.get_num_threads(),
        "warmup": args.warmup,
        "repeats": args.repeats,
        "timing": "synchronized wall clock, eager execution, keep_blocks=True",
        "backward": "sum of both block mean squares, all used parameters and positions",
        "initialization": "official NormGate final FC weight/bias multiplied by 0.2 before conversion",
        "reference_graph_backend": graph_backend,
        "cases": [],
    }
    for config, batches in [
        (dict(hidden_size=8, bottle_hidden_size=4, num_gnn_layers=4, radius_embed_dim=8), [1]),
        (dict(hidden_size=128, bottle_hidden_size=32, num_gnn_layers=5, radius_embed_dim=32), [1, 8]),
    ]:
        source = stable_reference(**config)
        target, conversion = from_reference(source)
        assert conversion.complete
        source.set(device)
        target.to(device)
        for graphs in batches:
            raw = geometry(graphs, device)
            prepared = convert_atomic_data(raw, cutoff=source.max_radius)
            calls = {
                "reference": (source, lambda model=source, data=raw: model(SimpleNamespace(**data), keep_blocks=True)),
                "eqt_raw": (target, lambda model=target, data=raw: model(data, keep_blocks=True)),
                "eqt_prepared": (target, lambda model=target, data=prepared: model(data, keep_blocks=True)),
            }
            with torch.no_grad():
                expected = calls["reference"][1]()
                comparisons = {}
                for label in ("eqt_raw", "eqt_prepared"):
                    output = calls[label][1]()
                    comparisons[label] = {}
                    for key in expected:
                        comparison = compare_tensor(
                            expected[key], output[key], representation_axes=(-2, -1),
                            atol=3e-4, rtol=3e-4, name=f"{label} {key}",
                        )
                        comparisons[label][key] = vars(comparison)
            del expected, output
            case = {
                "config": config,
                "graphs": graphs,
                "nodes": graphs * 8,
                "edges": prepared["edge_index"].shape[1],
                "pairs": prepared["pair_index"].shape[1],
                "parameters": sum(p.numel() for p in source.parameters()),
                "comparison": comparisons,
                "measurements": {},
            }
            print(json.dumps({"config": config, "graphs": graphs, "status": "verified"}), flush=True)
            for label, (model, call) in calls.items():
                case["measurements"][label] = {}
                for training in (False, True):
                    mode = "forward_backward" if training else "forward"
                    result = measure(call, model, raw["pos"], training,
                                     args.warmup, args.repeats, device)
                    case["measurements"][label][mode] = result
                    print(json.dumps({"label": label, "mode": mode,
                                      "median_ms": result["median_ms"],
                                      "peak_mib": result["incremental_peak_mib"]}), flush=True)
            report["cases"].append(case)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
        del calls, call, model, source, target, prepared, raw
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
