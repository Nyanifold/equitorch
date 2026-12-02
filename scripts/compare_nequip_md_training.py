"""串行比较原始 NequIP 与 equitorch 的独立初始化 MD 训练。

使用参考仓库的数据模块、邻居表、统计模块和 EnergyForceLoss。模型分别通过
两边公开构造器创建，不读取另一边的权重。先运行两个短程冒烟任务，核对日志
和损失口径，然后在同一 GPU 上按种子依次运行 reference、equitorch。

运行示例
    uv run --no-sync python scripts/compare_nequip_md_training.py --epochs 20

默认只使用普通即时执行和恒定学习率，不启用 EMA、ZBL 或编译。数据维持
sGDML 文件的 kcal/mol 和 Angstrom 单位。下载文件校验和及源码哈希写入结果。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import zipfile


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "references/nequip"
DATA_URL = "https://www.quantum-machine.org/gdml/data/npz/ethanol_ccsd_t.zip"
TYPE_NAMES = ["H", "C", "O"]
STEP_FIELDS = [
    "step", "epoch", "batch", "batch_sha256", "num_graphs", "num_atoms",
    "loss", "energy_per_atom_mse", "forces_mse", "grad_norm",
    "step_seconds", "train_seconds", "lr",
]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(
        value, ensure_ascii=False, indent=2, default=lambda item: item.tolist()
    ) + "\n")
    temporary.replace(path)


def import_runtime():
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(REFERENCE))
    import torch
    from nequip.utils.global_state import set_global_state

    torch.set_num_threads(1)
    set_global_state(allow_tf32=False)
    return torch


def prepare(args):
    import numpy as np

    (args.output / "runner-used.py").write_bytes(Path(__file__).read_bytes())
    torch = import_runtime()
    from nequip.data import AtomicDataDict, CommonDataStatisticsManager
    from nequip.data.datamodule import sGDML_CCSD_DataModule
    from nequip.data.transforms import (
        ChemicalSpeciesToAtomTypeMapper, NeighborListTransform,
    )

    args.data_dir.mkdir(parents=True, exist_ok=True)
    archive = args.data_dir / "ethanol_ccsd_t.zip"
    if not archive.exists():
        temporary = archive.with_suffix(".download")
        urllib.request.urlretrieve(DATA_URL, temporary)
        temporary.replace(archive)
    with zipfile.ZipFile(archive) as source:
        for filename in ("ethanol_ccsd_t-train.npz", "ethanol_ccsd_t-test.npz"):
            if not (args.data_dir / filename).exists():
                source.extract(filename, args.data_dir)

    module = sGDML_CCSD_DataModule(
        dataset="ethanol", data_source_dir=str(args.data_dir), seed=456,
        transforms=[
            ChemicalSpeciesToAtomTypeMapper(model_type_names=TYPE_NAMES),
            NeighborListTransform(r_max=5.0, backend="ase"),
        ],
        train_val_split=[800, 200],
    )
    module.prepare_data()
    module.setup("fit")
    train_set, val_set = module.train_dataset[0], module.val_dataset[0]
    train, val = train_set[:], val_set[:]
    module.setup("test")
    test = module.test_dataset[0][:]
    stats = CommonDataStatisticsManager(type_names=TYPE_NAMES)
    statistics = stats.get_statistics([
        AtomicDataDict.batched_from_list(train[start:start + 50])
        for start in range(0, len(train), 50)
    ])
    config = {
        "num_layers": 4, "l_max": 1, "parity": True, "num_features": 32,
        "radial_mlp_depth": 2, "radial_mlp_width": 64,
        "r_max": 5.0, "type_names": TYPE_NAMES, "num_bessels": 8,
        "polynomial_cutoff_p": 6,
        "avg_num_neighbors": statistics["num_neighbors_mean"],
        "per_type_energy_scales": statistics["per_type_forces_rms"],
        "per_type_energy_shifts": statistics["per_atom_energy_mean"],
        "do_derivatives": True,
    }
    batch_order = []
    generator = torch.Generator().manual_seed(456)
    for _ in range(args.epochs):
        batch_order.append(torch.randperm(len(train), generator=generator).tolist())
    torch.save({"train": train, "val": val, "test": test}, args.output / "data.pt")
    manifest = {
        "dataset_url": DATA_URL, "archive_sha256": sha256(archive),
        "files": {
            name: sha256(args.data_dir / name) for name in
            ["ethanol_ccsd_t-train.npz", "ethanol_ccsd_t-test.npz"]
        },
        "units": {"energy": "kcal/mol", "forces": "kcal/mol/Angstrom"},
        "train_indices": list(map(int, train_set.indices)),
        "val_indices": list(map(int, val_set.indices)),
        "test_size": len(test), "data_seed": 456,
        "model": config, "statistics": statistics,
        "batch_order": batch_order,
        "epochs": args.epochs, "seeds": args.seeds,
        "batch_size": args.batch_size, "validation_batch_size": 50,
        "optimizer": {"lr": args.lr, "betas": [0.9, 0.999], "eps": 1e-8,
                      "weight_decay": 0.0, "amsgrad": False},
        "scheduler": None, "ema": False, "compile": False,
        "initialization": "各自公开构造器默认初始化，随机种子相同，不共享权重",
        "loss": "0.5 * (mean(((E_pred-E_true)/N)^2) + mean((F_pred-F_true)^2))",
        "reference_revision": subprocess.check_output(
            ["git", "-C", str(REFERENCE), "rev-parse", "HEAD"], text=True
        ).strip(),
        "source_hashes": {
            str(path.relative_to(ROOT)): sha256(path)
            for directory in [REFERENCE / "nequip", ROOT / "equitorch"]
            for path in sorted(directory.rglob("*.py"))
        },
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(args.device),
        "script_sha256": sha256(__file__),
        "prepared_data_sha256": sha256(args.output / "data.pt"),
        "timing": "CUDA同步的前向、原始损失、反向、Adam更新，排除诊断、日志、数据准备与验证",
    }
    assert not set(manifest["train_indices"]) & set(manifest["val_indices"])
    assert len(train) == 800 and len(val) == 200 and len(test) == 1000
    # 单位信息不存在于旧 NPZ 中，数据模块原样读取，记录原始数值范围供核对。
    with np.load(args.data_dir / "ethanol_ccsd_t-train.npz") as raw:
        manifest["raw_energy_range"] = [float(raw["E"].min()), float(raw["E"].max())]
    write_json(args.output / "manifest.json", manifest)
    print("数据准备完成，800 训练 / 200 验证 / 1000 测试", flush=True)


def make_model(backend, seed, config):
    import torch

    if backend in ("reference", "reference-oeq"):
        from nequip.model import NequIPGNNModel, modify

        model = NequIPGNNModel(seed=seed, model_dtype="float32", **config)
        if backend == "reference-oeq":
            model = modify(model=model, modifiers=[{"modifier": "enable_OpenEquivariance"}])
        return model
    from equitorch.nn.models.nequip import build_simple_nequip_model

    torch.manual_seed(seed)
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        return build_simple_nequip_model(**config)
    finally:
        torch.set_default_dtype(previous_dtype)


def batches(data, indices, size, backend, device):
    import torch
    from nequip.data import AtomicDataDict

    result = []
    for start in range(0, len(indices), size):
        selected = indices[start:start + size]
        batch = AtomicDataDict.batched_from_list([data[index] for index in selected])
        batch = {key: value.to(device) for key, value in batch.items()}
        batch["pos"] = batch["pos"].to(torch.float32)
        if backend == "equitorch":
            counts = batch["num_atoms"].reshape(-1)
            batch["ptr"] = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
        fingerprint = hashlib.sha256(json.dumps(selected).encode()).hexdigest()
        result.append((batch, fingerprint))
    return result


def forward(model, inputs):
    # 两边都会写中间字段，坐标也会被设为 requires_grad，逐次使用新叶张量。
    batch = dict(inputs)
    batch["pos"] = batch["pos"].detach().clone().requires_grad_(True)
    output = model(batch)
    # equitorch 的图计数使用 ptr，来源损失显式读取 num_atoms。这里只补充数据元信息。
    output["num_atoms"] = inputs["num_atoms"]
    return output


def check_loss_values(values, output, target):
    import torch

    assert output["forces"].shape == target["forces"].shape
    assert output["total_energy"].shape == target["total_energy"].shape
    counts = target["num_atoms"].reshape(-1)
    energy = ((output["total_energy"].reshape(-1) -
               target["total_energy"].reshape(-1)) / counts).square().mean()
    force_difference = output["forces"] - target["forces"]
    force = torch.linalg.vector_norm(force_difference, dim=-1).square().mean() / 3
    # 每批核对来源原始 loss 与显式数学定义，防止广播或单位归一化不一致。
    torch.testing.assert_close(values["per_atom_energy_mse"], energy, rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(values["forces_mse"], force, rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(values["weighted_sum"], (energy + force) / 2, rtol=1e-6, atol=1e-8)


def evaluate(model, loss, prepared):
    import torch

    model.eval()
    energy_sum = force_sum = 0.0
    num_graphs = num_atoms = 0
    with torch.enable_grad():
        for inputs, _ in prepared:
            output = forward(model, inputs)
            values = loss(output, inputs)
            check_loss_values(values, output, inputs)
            graphs = inputs["num_atoms"].numel()
            atoms = inputs["pos"].shape[0]
            energy_sum += float(values["per_atom_energy_mse"].detach()) * graphs
            force_sum += float(values["forces_mse"].detach()) * atoms
            num_graphs += graphs
            num_atoms += atoms
    loss.reset()
    energy_mse, forces_mse = energy_sum / num_graphs, force_sum / num_atoms
    return {
        "loss": (energy_mse + forces_mse) / 2,
        "energy_per_atom_mse": energy_mse, "forces_mse": forces_mse,
        "energy_per_atom_rmse": math.sqrt(energy_mse),
        "forces_rmse": math.sqrt(forces_mse),
        "force_vector_rmse": math.sqrt(3 * forces_mse),
    }


def initialization_audit(model):
    result = []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            values = parameter.detach().double()
            result.append({"name": name, "shape": list(values.shape),
                           "numel": values.numel(), "mean": float(values.mean()),
                           "std": float(values.std(unbiased=False)),
                           "norm": float(values.norm())})
    return result


def worker(args):
    torch = import_runtime()
    from nequip.train import EnergyForceLoss

    torch.cuda.set_device(args.device)
    manifest = json.loads((args.output / "manifest.json").read_text())
    if manifest["script_sha256"] != sha256(__file__):
        raise RuntimeError("运行脚本与实验清单的哈希不一致")
    if manifest["prepared_data_sha256"] != sha256(args.output / "data.pt"):
        raise RuntimeError("准备数据与实验清单的哈希不一致")
    for filename, expected in manifest["source_hashes"].items():
        if sha256(ROOT / filename) != expected:
            raise RuntimeError(f"实现源码在实验期间发生变更 {filename}")
    data = torch.load(args.output / "data.pt", weights_only=False)
    name = f"{args.backend}-seed{args.seed}" + ("-smoke" if args.smoke else "")
    directory = args.output / name
    directory.mkdir(exist_ok=True)
    device = torch.device("cuda", args.device)
    model = make_model(args.backend, args.seed, manifest["model"]).to(device)
    execution = [
        {"name": name, "class": f"{type(module).__module__}.{type(module).__name__}"}
        for name, module in model.named_modules() if name.endswith("tp_scatter")
    ]
    if args.backend == "reference-oeq":
        from nequip.nn._tp_scatter_oeq import OpenEquivarianceTensorProductScatter

        scatter_modules = [module for name, module in model.named_modules()
                           if name.endswith("tp_scatter")]
        assert len(scatter_modules) == manifest["model"]["num_layers"]
        assert all(isinstance(module, OpenEquivarianceTensorProductScatter)
                   for module in scatter_modules)
    write_json(directory / "execution.json", execution)
    loss = EnergyForceLoss(type_names=TYPE_NAMES).to(device)
    optimizer = torch.optim.Adam(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        **{**manifest["optimizer"], "betas": tuple(manifest["optimizer"]["betas"])},
    )
    audit = initialization_audit(model)
    write_json(directory / "initialization.json", audit)
    initial_hash = hashlib.sha256(
        b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())
    ).hexdigest()
    expected_initial_hash = manifest.get("baseline_initial_parameter_sha256", {}).get(str(args.seed))
    if expected_initial_hash is not None and initial_hash != expected_initial_hash:
        raise RuntimeError("参考模型初始参数与基线同种子记录不一致")
    validation = batches(data["val"], list(range(200)), 50, args.backend, device)
    torch.cuda.synchronize()
    initial = evaluate(model, loss, validation)
    print(f"{name} 初始验证 {initial}", flush=True)
    history = [{"epoch": 0, "step": 0, "train_seconds": 0.0, "val": initial}]
    train_seconds = 0.0
    step = 0
    # 干运行使用6批和一次验证，全部通过后调度器才开始正式训练。
    epochs = 1 if args.smoke else manifest["epochs"]
    torch.cuda.reset_peak_memory_stats()
    with (directory / "steps.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=STEP_FIELDS)
        writer.writeheader()
        for epoch in range(epochs):
            order = manifest["batch_order"][epoch]
            if args.smoke:
                order = order[:6 * manifest["batch_size"]]
            prepared = batches(data["train"], order, manifest["batch_size"], args.backend, device)
            model.train()
            loss.reset()
            epoch_loss = 0.0
            for batch_index, (inputs, fingerprint) in enumerate(prepared):
                torch.cuda.synchronize()
                started = time.perf_counter()
                optimizer.zero_grad(set_to_none=True)
                output = forward(model, inputs)
                values = loss(output, inputs)
                objective = values["weighted_sum"]
                if not torch.isfinite(objective):
                    raise RuntimeError(f"{name} step={step} 出现非有限损失")
                objective.backward()
                optimizer.step()
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
                # 数学口径核对、梯度诊断及文件写入均位于训练计时区间之外。
                with torch.no_grad():
                    check_loss_values(values, output, inputs)
                gradients = [p.grad for p in model.parameters() if p.grad is not None]
                if not gradients or not all(torch.isfinite(grad).all() for grad in gradients):
                    raise RuntimeError(f"{name} step={step} 梯度无效")
                grad_norm = torch.linalg.vector_norm(torch.stack([
                    torch.linalg.vector_norm(grad.detach().double()) for grad in gradients
                ]))
                train_seconds += elapsed
                step += 1
                row = {
                    "step": step, "epoch": epoch + 1, "batch": batch_index,
                    "batch_sha256": fingerprint, "num_graphs": inputs["num_atoms"].numel(),
                    "num_atoms": inputs["pos"].shape[0],
                    "loss": float(objective.detach()),
                    "energy_per_atom_mse": float(values["per_atom_energy_mse"].detach()),
                    "forces_mse": float(values["forces_mse"].detach()),
                    "grad_norm": float(grad_norm), "step_seconds": elapsed,
                    "train_seconds": train_seconds, "lr": optimizer.param_groups[0]["lr"],
                }
                writer.writerow(row)
                stream.flush()
                epoch_loss += row["loss"]
            validation_values = evaluate(model, loss, validation)
            history.append({
                "epoch": epoch + 1, "step": step, "train_seconds": train_seconds,
                "train_loss": epoch_loss / len(prepared), "val": validation_values,
            })
            write_json(directory / "history.json", history)
            print(f"{name} epoch={epoch + 1} step={step} "
                  f"train={epoch_loss / len(prepared):.7g} "
                  f"val={validation_values['loss']:.7g} "
                  f"force_rmse={validation_values['forces_rmse']:.7g} "
                  f"train_seconds={train_seconds:.2f}", flush=True)
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "epoch": epoch + 1}, directory / "checkpoint.pt")
    final_hash = hashlib.sha256(
        b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())
    ).hexdigest()
    if initial_hash == final_hash:
        raise RuntimeError("优化器没有改变模型参数")
    test = None if args.smoke else evaluate(
        model, loss, batches(data["test"], list(range(len(data["test"]))), 50, args.backend, device)
    )
    write_json(directory / "result.json", {
        "backend": args.backend, "seed": args.seed, "smoke": args.smoke,
        "steps": step, "train_seconds": train_seconds,
        "parameter_count": sum(item["numel"] for item in audit),
        "initial_parameter_sha256": initial_hash, "final_parameter_sha256": final_hash,
        "initial": initial, "final": history[-1]["val"], "test": test,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "loss_formula_checked_every_batch": True, "parameter_update_checked": True,
    })


def check_pair(output, seed, smoke=False):
    rows = []
    counts = []
    suffix = "-smoke" if smoke else ""
    for backend in ["reference", "equitorch"]:
        directory = output / f"{backend}-seed{seed}{suffix}"
        result = json.loads((directory / "result.json").read_text())
        with (directory / "steps.csv").open() as stream:
            reader = csv.DictReader(stream)
            assert reader.fieldnames == STEP_FIELDS
            records = list(reader)
        assert len(records) == result["steps"]
        assert all(float(row["grad_norm"]) > 0 for row in records)
        rows.append(records)
        counts.append(result["parameter_count"])
    assert counts[0] == counts[1]
    assert len(rows[0]) == len(rows[1])
    for source, target in zip(*rows):
        for field in ["step", "epoch", "batch", "batch_sha256", "num_graphs", "num_atoms", "lr"]:
            assert source[field] == target[field], (field, source[field], target[field])
    return {"seed": seed, "smoke": smoke, "steps": len(rows[0]),
            "parameter_count": counts[0],
            "same_batch_order": True, "same_log_schema": True, "same_learning_rates": True}


def summarize(args):
    import numpy as np
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    comparisons = [check_pair(args.output, seed) for seed in args.seeds]
    results = []
    aggregates = {}
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    axes = axes.reshape(-1)
    for backend, color in [("reference", "tab:blue"), ("equitorch", "tab:orange")]:
        histories = []
        step_times = []
        for seed in args.seeds:
            directory = args.output / f"{backend}-seed{seed}"
            results.append(json.loads((directory / "result.json").read_text()))
            histories.append(json.loads((directory / "history.json").read_text()))
            with (directory / "steps.csv").open() as stream:
                step_times.append([
                    float(row["step_seconds"]) for row in csv.DictReader(stream)
                    if int(row["step"]) > 20
                ])
        values = np.array([[row["val"]["loss"] for row in history] for history in histories])
        steps = np.array([row["step"] for row in histories[0]])
        seconds = np.array([[row["train_seconds"] for row in history] for history in histories])
        training = np.array([[row["train_loss"] for row in history[1:]] for history in histories])
        label = "NequIP 参考" if backend == "reference" else "equitorch"
        aggregates[backend] = {
            "checkpoints": [
                {"epoch": histories[0][index]["epoch"], "step": int(steps[index]),
                 "mean_val_loss": float(values[:, index].mean()),
                 "std_val_loss": float(values[:, index].std(ddof=1)) if len(histories) > 1 else 0.0,
                 "mean_train_loss": float(training[:, index - 1].mean()) if index else None,
                 "min_val_loss": float(values[:, index].min()),
                 "max_val_loss": float(values[:, index].max())}
                for index in range(len(steps))
            ],
            "median_step_ms_by_seed": [float(np.median(times) * 1000) for times in step_times],
            "first_threshold_by_seed": [
                {str(threshold): next(
                    ({"step": row["step"], "train_seconds": row["train_seconds"]}
                     for row in history if row["val"]["loss"] <= threshold), None
                ) for threshold in [50, 10, 5, 1, 0.5]}
                for history in histories
            ],
        }
        for x, axis in [(steps, axes[0]), (seconds.mean(axis=0), axes[1])]:
            axis.plot(x, values.mean(axis=0), label=label, color=color)
            axis.fill_between(x, values.min(axis=0), values.max(axis=0), alpha=0.15, color=color)
        force_values = np.array([
            [row["val"]["forces_rmse"] for row in history] for history in histories
        ])
        axes[2].plot(steps, force_values.mean(axis=0), label=label, color=color)
        axes[2].fill_between(steps, force_values.min(axis=0), force_values.max(axis=0), alpha=0.15, color=color)
        axes[3].plot(steps[1:], training.mean(axis=0), label=label, color=color)
        axes[3].fill_between(steps[1:], training.min(axis=0), training.max(axis=0), alpha=0.15, color=color)
    for axis, xlabel, ylabel in zip(
        axes, ["优化步数", "累计训练时间 / 秒", "优化步数", "优化步数"],
        ["验证总损失", "验证总损失", "验证力 RMSE / (kcal/mol/Å)", "每轮平均训练损失"],
    ):
        axis.set(xlabel=xlabel, ylabel=ylabel, yscale="log")
        axis.grid(alpha=0.25)
        axis.legend()
    fig.savefig(args.output / "curves.png", dpi=160)
    plt.close(fig)
    comparison = {"contracts": comparisons, "runs": results, "aggregates": aggregates}
    write_json(args.output / "comparison.json", comparison)
    manifest = json.loads((args.output / "manifest.json").read_text())
    lines = [
        "# NequIP 与 equitorch 独立初始化 MD 训练比较", "",
        "## 参考仓库中的 MD 入口", "",
        "参考仓库提供 rMD17DataModule、MD22DataModule 和 sGDML_CCSD_DataModule。",
        "configs/tutorial.yaml 使用 ASEDataModule 和 fcu.xyz，本次依据该教程的四层、",
        "32 通道网络配置，使用 sGDML_CCSD_DataModule 加载乙醇 CCSD(T) MD 数据。",
        "学习率采用共同的恒定 0.001，执行 20 epoch，EMA 和 ZBL 均关闭。",
        "", "[参考数据模块](../../../references/nequip/nequip/data/datamodule/sgdml_datamodule.py)", "",
        "## 设置", "",
        "- 数据为 sGDML 乙醇 CCSD(T)，800 训练、200 验证、1000 独立测试。",
        f"- 原始仓库版本为 `{manifest['reference_revision']}`。",
        f"- 四层、32 通道、l_max=1，FP32，同一 GPU，batch={manifest['batch_size']}。",
        f"- Adam 恒定学习率 {manifest['optimizer']['lr']}，{manifest['epochs']} epoch。",
        f"- 种子为 {manifest['seeds']}，运行顺序为每个种子的 reference 后接 equitorch。",
        "- 使用原仓库的数据模块、图、统计与 EnergyForceLoss，共用显式训练循环。",
        "- 两边使用各自公开构造器的默认初始化，未做权重转换或拷贝。",
        "- 能量单位为 kcal/mol，力单位为 kcal/mol/Angstrom。",
        "- 总损失为 0.5 × [每原子能量 MSE + 笛卡尔力分量 MSE]。",
        "- 网络参数和坐标为 FP32，标签与能量累计保持原始 FP64 口径。",
        "- 力 RMSE 为 sqrt(mean(||力差||²)/3)。全部标签都没有单位换算。",
        "- 训练时间包含前向、损失、反向、Adam 与同步，诊断、日志、数据准备及验证另计。",
        "", "## 逐次结果", "",
        "| 实现 | 种子 | 初始验证损失 | 最终验证损失 | 验证力 RMSE | 测试力 RMSE | 训练秒数 |",
        "|------|------|--------------|--------------|-------------|-------------|----------|",
    ]
    for result in results:
        lines.append(
            f"| {result['backend']} | {result['seed']} | {result['initial']['loss']:.6g} "
            f"| {result['final']['loss']:.6g} | {result['final']['forces_rmse']:.6g} "
            f"| {result['test']['forces_rmse']:.6g} | {result['train_seconds']:.2f} |"
        )
    lines += ["", "## 多次运行汇总", "",
              "| 实现 | 最终验证损失均值 ± 样本标准差 | 稳态每步中位数的均值/ms |",
              "|------|--------------------------------|------------------------------|"]
    for backend, aggregate in aggregates.items():
        final = aggregate["checkpoints"][-1]
        lines.append(
            f"| {backend} | {final['mean_val_loss']:.6g} ± {final['std_val_loss']:.6g} "
            f"| {np.mean(aggregate['median_step_ms_by_seed']):.3f} |"
        )
    lines += ["", "## 下降过程", "",
              "| epoch | 参考训练损失 | equitorch 训练损失 | 参考验证损失 | equitorch 验证损失 |",
              "|-------|--------------|--------------|--------------|--------------|"]
    for index in [1, 5, 10, manifest["epochs"]]:
        if index > manifest["epochs"]:
            continue
        source = aggregates["reference"]["checkpoints"][index]
        target = aggregates["equitorch"]["checkpoints"][index]
        lines.append(
            f"| {index} | {source['mean_train_loss']:.6g} | {target['mean_train_loss']:.6g} "
            f"| {source['mean_val_loss']:.6g} | {target['mean_val_loss']:.6g} |"
        )
    lines += ["", "## 首次达到验证损失阈值", "",
              "| 验证损失阈值 | 参考平均步数 | equitorch 平均步数 | 参考平均训练秒数 | equitorch 平均训练秒数 |",
              "|--------------|--------------|--------------|------------------|------------------|"]
    for threshold in [50, 10, 5]:
        means = []
        for backend in ["reference", "equitorch"]:
            reached = [seed[str(threshold)] for seed in aggregates[backend]["first_threshold_by_seed"]]
            means.append({key: float(np.mean([row[key] for row in reached]))
                          for key in ["step", "train_seconds"]} if all(reached) else None)
        if all(means):
            source, target = means
            lines.append(
                f"| {threshold} | {source['step']:.1f} | {target['step']:.1f} "
                f"| {source['train_seconds']:.2f} | {target['train_seconds']:.2f} |"
            )
    lines += ["", "![训练、验证损失和力误差曲线](curves.png)", "", "## 解释边界", "",
              "构造器使用各自默认初始化，线性权重的分布及路径坐标可能不同。相同种子",
              "不保证初始函数相同，因此比较跨种子的下降趋势和误差范围。曲线阴影为最小值",
              "到最大值，三个种子不足以证明统计等价。该短程实验也没有达到完整论文训练预算。",
              "", "逐步记录保存在各次运行的 steps.csv，验证记录为 history.json，初始参数统计",
              "为 initialization.json。阈值到达步数按每个 epoch 的验证点记录，分辨率为",
              f"{math.ceil(800 / manifest['batch_size'])} 个优化步。comparison.json 汇总所有运行及阈值信息。", ""]
    (args.output / "report.md").write_text("\n".join(lines))
    print(json.dumps({"output": str(args.output), "runs": results}, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dev-docs/experiments/nequip-md-2026-11-09")
    parser.add_argument("--data-dir", type=Path, default=Path("/tmp/eqt-nequip-md-data"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seeds", type=int, nargs="+", default=[456, 457, 458])
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--backend", choices=["reference", "reference-oeq", "equitorch"], help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--smoke", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.worker:
        worker(args)
        return
    if args.epochs <= 0 or args.batch_size <= 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("epochs、batch-size 必须为正，seeds 必须互异")
    if (args.output / "manifest.json").exists():
        raise RuntimeError("输出目录已有实验清单，请使用新的 --output，防止混合运行记录")
    prepare(args)
    status = {"stage": "smoke", "completed": [], "active": None}
    write_json(args.output / "status.json", status)

    def run(backend, seed, smoke=False):
        name = f"{backend}-seed{seed}" + ("-smoke" if smoke else "")
        command = [sys.executable, str(Path(__file__).resolve()),
                   "--worker", "--backend", backend, "--seed", str(seed),
                   "--output", str(args.output), "--device", str(args.device)]
        if smoke:
            command.append("--smoke")
        status["active"] = name
        write_json(args.output / "status.json", status)
        print(f"开始 {name}", flush=True)
        environment = {**os.environ, "OMP_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"}
        with (args.output / f"{name}.log").open("w") as log:
            process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, env=environment)
            try:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    print(line, end="", flush=True)
                code = process.wait()
            except BaseException:
                process.terminate()
                process.wait()
                raise
        if code:
            raise RuntimeError(f"{name} 失败，exit={code}，见 {name}.log")
        status["completed"].append(name)
        status["active"] = None
        write_json(args.output / "status.json", status)

    try:
        for backend in ["reference", "equitorch"]:
            run(backend, args.seeds[0], smoke=True)
        contract = check_pair(args.output, args.seeds[0], smoke=True)
        write_json(args.output / "smoke-contract.json", contract)
        print("两个冒烟训练及记录口径核对通过", flush=True)
        if args.smoke_only:
            status["stage"] = "smoke_complete"
        else:
            status["stage"] = "training"
            for seed in args.seeds:
                for backend in ["reference", "equitorch"]:
                    run(backend, seed)
            summarize(args)
            status["stage"] = "complete"
    except BaseException as error:
        status.update(stage="failed", error=repr(error))
        raise
    finally:
        write_json(args.output / "status.json", status)


if __name__ == "__main__":
    main()
