"""按 NequIP 教程配置串行训练 OEQ 参考与 equitorch，并自动汇总。

保留乙醇 MD 数据及原始独立测试集。将 kcal/mol 标签统一转换为 eV，使用
教程的 metal 单位 ZBL。模型独立初始化，训练上限1000轮，EMA、调度、早停、
编译和最优检查点测试由原始 NequIP/Lightning 训练组件执行。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from compare_nequip_md_training import ROOT, import_runtime, sha256, write_json

torch = import_runtime()
import lightning as L  # noqa: E402
import torch.backends.opt_einsum as opt_einsum  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

# 三输入 einsum 的 Python 路径规划会将符号批次维转为整数。
# 两边统一由 Inductor 优化 FX 图，保留符号批次维。
opt_einsum.enabled = False

class CachedFrames(Dataset):
    """保留帧索引的已处理原始 MD 图。"""

    def __init__(self, frames, indices):
        self.frames, self.indices = frames, indices

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, index):
        return {**self.frames[index], "sample_id": torch.tensor(self.indices[index])}


def collate_frames(frames):
    """使用原始批图组装，显式声明位置求导与帧编号。"""
    from nequip.data import AtomicDataDict

    values = [{key: value for key, value in frame.items() if key != "sample_id"} for frame in frames]
    data = AtomicDataDict.batched_from_list(values)
    data["pos"] = data["pos"].to(torch.float32).requires_grad_(True)
    data["sample_id"] = torch.stack([frame["sample_id"] for frame in frames])
    return data


class MDData(L.LightningDataModule):
    """两边共用相同的 DataLoader 随机源、批次和教程批大小。"""

    def __init__(self, root):
        super().__init__()
        self.root = Path(root)

    def setup(self, stage=None):
        self.data = torch.load(self.root / "data.pt", weights_only=False)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        self.generator = torch.Generator().manual_seed(456)

    def state_dict(self):
        return {"train_generator_state": self.generator.get_state()}

    def load_state_dict(self, state):
        self.generator.set_state(state["train_generator_state"])

    def train_dataloader(self):
        return DataLoader(
            CachedFrames(self.data["train"], self.manifest["train_indices"]),
            batch_size=5, num_workers=5, shuffle=True, generator=self.generator,
            collate_fn=collate_frames,
        )

    def val_dataloader(self):
        return DataLoader(
            CachedFrames(self.data["val"], self.manifest["val_indices"]),
            batch_size=10, num_workers=5, collate_fn=collate_frames,
        )

    def test_dataloader(self):
        indices = list(range(len(self.data["test"])))
        return DataLoader(
            CachedFrames(self.data["test"], indices),
            batch_size=10, num_workers=5, collate_fn=collate_frames,
        )


class NativeInterface(torch.nn.Module):
    """声明真实输入输出表示，将来源批图元数据映射到 equitorch。"""

    def __init__(self, model):
        super().__init__()
        from e3nn.o3 import Irreps

        self.model = model
        self.model_dtype = torch.float32
        self.irreps_in = {"pos": Irreps("1o"), "atom_types": None,
                          "edge_index": None, "batch": None, "num_atoms": None}
        self.irreps_out = {"total_energy": Irreps("0e"), "atomic_energy": Irreps("0e"),
                           "forces": Irreps("1o")}

    def forward(self, data):
        data = {**data, "pos": data["pos"].requires_grad_(True)}
        counts = data["num_atoms"].reshape(-1)
        ptr = torch.cat([counts.new_zeros(1), counts.cumsum(0)])
        result = self.model({**data, "ptr": ptr})
        result["num_atoms"] = data["num_atoms"]
        return result


def build_tutorial_model(backend, seed, model_kwargs):
    """独立构造含 ZBL 的模型，统一使用教程的 FX/Inductor 编译包装。"""
    from nequip.model import NequIPGNNModel, modify

    if backend == "reference-oeq":
        model = NequIPGNNModel(
            seed=seed, model_dtype="float32", compile_mode="compile", **model_kwargs,
        )
        return modify(model=model, modifiers=[{"modifier": "enable_OpenEquivariance"}])
    from equitorch.nn.models.nequip import ZBL, build_simple_nequip_model
    from nequip.nn.compile import CompileGraphModel
    from nequip.utils.dtype import torch_default_dtype

    config = dict(model_kwargs)
    pair = config.pop("pair_potential")
    torch.manual_seed(seed)
    with torch_default_dtype(torch.float32):
        native = build_simple_nequip_model(
            **config, pair_potential=ZBL(config["type_names"], pair["chemical_species"], pair["units"]),
        )
        return CompileGraphModel(
            NativeInterface(native),
            model_config={**config, "seed": seed, "model_dtype": "float32"},
        )


class TrainingRecord(L.Callback):
    """记录逐步损失、EMA验证、学习率、计时及真实后端。"""

    def __init__(self, directory, verify_gradients=False):
        self.directory = Path(directory)
        self.verify_gradients = verify_gradients
        history_path = self.directory / "history.json"
        self.history = json.loads(history_path.read_text()) if history_path.exists() else []
        self.train_seconds = self.history[-1]["train_seconds"] if self.history else 0.0
        self.validation_energy = self.validation_force = 0.0
        self.validation_graphs = self.validation_atoms = 0

    def on_train_start(self, trainer, module):
        fields = ["step", "epoch", "batch_sha256", "num_graphs", "num_atoms", "loss",
                  "energy_per_atom_mse", "forces_mse", "lr", "batch_seconds", "train_seconds"]
        steps_path = self.directory / "steps.csv"
        previous = []
        if trainer.global_step and steps_path.exists():
            with steps_path.open() as stream:
                previous = [row for row in csv.DictReader(stream) if int(row["step"]) <= trainer.global_step]
            self.history = [row for row in json.loads((self.directory / "history.json").read_text())
                            if row["step"] <= trainer.global_step]
            self.train_seconds = float(previous[-1]["train_seconds"]) if previous else 0.0
        self.stream = steps_path.open("w", newline="")
        self.writer = csv.DictWriter(self.stream, fieldnames=fields)
        self.writer.writeheader()
        self.writer.writerows(previous)
        root = module.model["sole_model"]
        execution = [{"name": name, "class": f"{type(child).__module__}.{type(child).__name__}"}
                     for name, child in root.named_modules() if name.endswith("tp_scatter")]
        assert len(execution) == 4
        if self.directory.name.startswith("reference"):
            assert all(row["class"].endswith(".OpenEquivarianceTensorProductScatter") for row in execution)
        write_json(self.directory / "execution.json", execution)
        if not (self.directory / "initialization.json").exists():
            initial = hashlib.sha256(b"".join(p.detach().cpu().numpy().tobytes() for p in root.parameters())).hexdigest()
            write_json(self.directory / "initialization.json", {
                "parameter_sha256": initial,
                "trainable_parameters": sum(p.numel() for p in root.parameters() if p.requires_grad),
            })
        if self.verify_gradients:
            self.check_compiled_training(trainer, root)

    def check_compiled_training(self, trainer, root):
        """用同一模型的即时执行核对编译后的能量、力及参数梯度。"""
        from equitorch.convert.base.verification import compare_tensor

        dataset = CachedFrames(trainer.datamodule.data["train"], trainer.datamodule.manifest["train_indices"])
        sample = collate_frames([dataset[i] for i in range(5)])
        sample = {key: value.to(root.model_dtype if key == "pos" else value.dtype).to("cuda:0")
                  for key, value in sample.items()}
        parameters = [p for p in root.parameters() if p.requires_grad]
        checks = []
        for objective in ["forces", "joint"]:
            outputs = []
            gradients = []
            for model in [root.model, root]:
                inputs = {**sample, "pos": sample["pos"].detach().clone().requires_grad_(True)}
                out = model(inputs)
                outputs.append(out)
                force = (out["forces"] - sample["forces"]).square().mean()
                loss = force
                if objective == "joint":
                    energy = ((out["total_energy"].reshape(-1) - sample["total_energy"].reshape(-1))
                              / sample["num_atoms"].reshape(-1)).square().mean()
                    loss = (energy + force) / 2
                gradients.append(torch.autograd.grad(loss, parameters, allow_unused=True))
            for key, axes in [("total_energy", ()), ("forces", (-1,))]:
                metric = compare_tensor(outputs[0][key], outputs[1][key], representation_axes=axes,
                                        name=f"compiled {objective} {key}", rtol=1e-4, atol=1e-5)
                checks.append({"name": f"{objective}/{key}", "worst_l2": metric.worst_l2,
                               "reference_norm": metric.reference_norm})
            norm = 0.0
            for index, (parameter, eager, compiled) in enumerate(zip(parameters, *gradients)):
                eager = torch.zeros_like(parameter) if eager is None else eager
                compiled = torch.zeros_like(parameter) if compiled is None else compiled
                norm += float(torch.linalg.vector_norm(eager.detach().double()).square())
                metric = compare_tensor(eager, compiled, representation_axes=tuple(range(eager.ndim)),
                                        name=f"compiled {objective} parameter {index}", rtol=1e-3, atol=1e-4)
                checks.append({"name": f"{objective}/parameter{index}", "worst_l2": metric.worst_l2,
                               "reference_norm": metric.reference_norm})
            assert norm > 0
        write_json(self.directory / "compiled-gradient-check.json", checks)

    def on_train_batch_start(self, trainer, module, batch, batch_idx):
        torch.cuda.synchronize()
        self.started = time.perf_counter()

    def on_before_optimizer_step(self, trainer, module, optimizer):
        if not all(torch.isfinite(p.grad).all() for p in module.parameters() if p.grad is not None):
            raise RuntimeError("训练梯度出现非有限值")

    def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - self.started
        self.train_seconds += elapsed
        metrics = module.loss.metrics_values_step
        energy, force = metrics["per_atom_energy_mse"], metrics["forces_mse"]
        objective = float(outputs["loss"].detach())
        assert math.isfinite(objective)
        assert math.isclose(objective, 0.5 * (energy + force), rel_tol=1e-6, abs_tol=1e-9)
        self.writer.writerow({
            "step": trainer.global_step, "epoch": trainer.current_epoch + 1,
            "batch_sha256": hashlib.sha256(batch["sample_id"].cpu().numpy().tobytes()).hexdigest(),
            "num_graphs": batch["num_atoms"].numel(), "num_atoms": batch["pos"].shape[0],
            "loss": objective, "energy_per_atom_mse": energy, "forces_mse": force,
            "lr": trainer.optimizers[0].param_groups[0]["lr"],
            "batch_seconds": elapsed, "train_seconds": self.train_seconds,
        })
        self.stream.flush()

    def on_validation_epoch_start(self, trainer, module):
        self.validation_energy = self.validation_force = 0.0
        self.validation_graphs = self.validation_atoms = 0

    def on_validation_batch_end(self, trainer, module, outputs, batch, batch_idx, dataloader_idx=0):
        with torch.no_grad():
            output = outputs["val_0_output"]
            counts = batch["num_atoms"].reshape(-1)
            energy = ((output["total_energy"].reshape(-1) - batch["total_energy"].reshape(-1)) / counts).square()
            force = torch.linalg.vector_norm(output["forces"] - batch["forces"], dim=-1).square() / 3
            self.validation_energy += float(energy.sum())
            self.validation_force += float(force.sum())
            self.validation_graphs += energy.numel()
            self.validation_atoms += force.numel()

    def on_validation_epoch_end(self, trainer, module):
        if trainer.sanity_checking:
            return
        metrics = {key: float(value) for key, value in module.val_metrics[0].compute().items()}
        losses = {key: float(value) for key, value in module.loss.compute().items()}
        energy = self.validation_energy / self.validation_graphs
        force = self.validation_force / self.validation_atoms
        self.history.append({
            "epoch": trainer.current_epoch + 1, "step": trainer.global_step,
            "train_seconds": self.train_seconds, "train_loss": losses["weighted_sum"],
            "lr": trainer.optimizers[0].param_groups[0]["lr"],
            "val": {**metrics, "loss": 0.5 * (energy + force),
                    "energy_per_atom_mse": energy, "forces_mse": force},
        })
        write_json(self.directory / "history.json", self.history)
        print(f"epoch={trainer.current_epoch + 1} step={trainer.global_step} "
              f"train={losses['weighted_sum']:.8g} EMA_monitor={metrics['weighted_sum']:.8g} "
              f"EMA_loss={0.5 * (energy + force):.8g} lr={self.history[-1]['lr']:.6g}", flush=True)

    def on_fit_end(self, trainer, module):
        if hasattr(self, "stream"):
            self.stream.close()

    def on_exception(self, trainer, module, exception):
        if hasattr(self, "stream"):
            self.stream.close()


def prepare(args):
    from nequip.data import AtomicDataDict, CommonDataStatisticsManager
    from nequip.data.datamodule.rmd17_datamodule import _kcalmol_to_ev
    from omegaconf import OmegaConf

    previous = json.loads((args.baseline / "manifest.json").read_text())
    data = torch.load(args.baseline / "data.pt", weights_only=False)
    data = {split: [_kcalmol_to_ev(dict(frame)) for frame in frames] for split, frames in data.items()}
    stats = CommonDataStatisticsManager(type_names=["H", "C", "O"])
    statistics = stats.get_statistics([
        AtomicDataDict.batched_from_list(data["train"][i:i + 10]) for i in range(0, 800, 10)
    ])
    config = OmegaConf.load(ROOT / "references/nequip/configs/tutorial.yaml")
    model = dict(previous["model"])
    model.update(
        avg_num_neighbors=statistics["num_neighbors_mean"],
        per_type_energy_scales=statistics["per_type_forces_rms"],
        per_type_energy_shifts=statistics["per_atom_energy_mean"],
        pair_potential={"_target_": "nequip.nn.pair_potential.ZBL",
                        "units": "metal", "chemical_species": ["H", "C", "O"]},
    )
    manifest = {
        "dataset": "sGDML ethanol CCSD(T)", "train_indices": previous["train_indices"],
        "val_indices": previous["val_indices"], "test_size": 1000, "seeds": [456, 457, 458],
        "units": {"energy": "eV", "forces": "eV/Angstrom", "kcalmol_to_ev": 0.0433641},
        "model": model, "statistics": statistics,
        "tutorial_sha256": sha256(ROOT / "references/nequip/configs/tutorial.yaml"),
        "max_epochs": config.trainer.max_epochs, "max_time": config.trainer.max_time,
        "optimizer": OmegaConf.to_container(config.training_module.optimizer, resolve=False),
        "scheduler": OmegaConf.to_container(config.training_module.lr_scheduler.scheduler, resolve=False),
        "ema_decay": config.training_module.ema_decay,
        "early_stopping": {"min_delta": 1e-3, "patience": 20, "monitor": "val0_epoch/weighted_sum"},
        "compile": True, "reference_modifier": "enable_OpenEquivariance",
        "opt_einsum_enabled": False,
        "batch_size": 5, "validation_batch_size": 10, "num_workers": 5,
        "script_sha256": sha256(__file__),
        "source_hashes": {str(p.relative_to(ROOT)): sha256(p)
                          for directory in [ROOT / "equitorch", ROOT / "references/nequip/nequip"]
                          for p in sorted(directory.rglob("*.py"))},
        "data_adaptation": "沿用乙醇MD的800/200/1000划分，标签转换为eV以匹配教程metal单位ZBL。",
        "logger": "本地CSV，所有训练、验证、最优检查点和曲线存入实验目录。",
        "compilation": "两边共用原始CompileGraphModel的FX/Inductor编译组件，equitorch接口仅映射批图元数据。",
    }
    torch.save(data, args.output / "data.pt")
    manifest["data_sha256"] = sha256(args.output / "data.pt")
    shutil.copy2(__file__, args.output / "runner-used.py")
    shutil.copy2(ROOT / "references/nequip/configs/tutorial.yaml", args.output / "tutorial-original.yaml")
    write_json(args.output / "manifest.json", manifest)


def worker(args):
    from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger
    from nequip.train import EMALightningModule

    torch.cuda.set_device(0)
    manifest = json.loads((args.output / "manifest.json").read_text())
    assert sha256(__file__) == manifest["script_sha256"]
    for filename, expected in manifest["source_hashes"].items():
        assert sha256(ROOT / filename) == expected, filename
    directory = args.output / (f"{args.backend}-seed{args.seed}" + ("-smoke" if args.smoke else ""))
    directory.mkdir(exist_ok=True)
    monitor = manifest["early_stopping"]["monitor"]
    checkpoint = ModelCheckpoint(monitor=monitor, dirpath=directory, filename="best", save_last=True)
    early = EarlyStopping(monitor=monitor, min_delta=1e-3, patience=20)
    record = TrainingRecord(directory, verify_gradients=args.smoke)
    model_config = {
        "_target_": "train_nequip_md_tutorial.build_tutorial_model", "backend": args.backend,
        "seed": args.seed, "model_kwargs": manifest["model"],
    }
    metrics = {"_target_": "nequip.train.EnergyForceMetrics",
               "coeffs": {"total_energy_mae": 1.0, "forces_mae": 1.0}}
    module = EMALightningModule(
        model=model_config, num_datasets={"train": 1, "val": 1, "test": 1, "predict": 0},
        optimizer=manifest["optimizer"], ema_decay=manifest["ema_decay"],
        lr_scheduler={"scheduler": manifest["scheduler"], "monitor": monitor,
                      "interval": "epoch", "frequency": 1},
        loss={"_target_": "nequip.train.EnergyForceLoss", "per_atom_energy": True,
              "coeffs": {"total_energy": 1.0, "forces": 1.0}},
        val_metrics=metrics, train_metrics=metrics, test_metrics=metrics,
    )
    trainer = L.Trainer(
        accelerator="gpu", devices=[0], max_epochs=2 if args.smoke else manifest["max_epochs"],
        max_time=manifest["max_time"], inference_mode=False, log_every_n_steps=20,
        enable_checkpointing=True, enable_progress_bar=False, enable_model_summary=False,
        logger=CSVLogger(directory, name="metrics"),
        callbacks=[record, early, checkpoint, LearningRateMonitor(logging_interval="epoch")],
        limit_train_batches=6 if args.smoke else 1.0,
        limit_val_batches=2 if args.smoke else 1.0,
        limit_test_batches=2 if args.smoke else 1.0,
    )
    started = time.perf_counter()
    fit_path = directory / "fit-result.json"
    if fit_path.exists():
        fit_result = json.loads(fit_path.read_text())
        record.train_seconds = fit_result["train_seconds"]
    else:
        last = directory / "last.ckpt"
        trainer.fit(module, datamodule=MDData(args.output), ckpt_path=str(last) if last.exists() else None)
        fit_result = {
            "epochs": record.history[-1]["epoch"], "steps": trainer.global_step,
            "early_stopped": early.stopped_epoch > 0, "stop_epoch": early.stopped_epoch,
            "best_score": float(checkpoint.best_model_score),
            "best_checkpoint": checkpoint.best_model_path, "train_seconds": record.train_seconds,
        }
        write_json(fit_path, fit_result)
    tests = trainer.test(module, datamodule=MDData(args.output), ckpt_path=fit_result["best_checkpoint"])
    result = {
        "backend": args.backend, "seed": args.seed, "smoke": args.smoke,
        **fit_result, "test": tests,
        "train_seconds": record.train_seconds, "wall_seconds": time.perf_counter() - started,
        "compile_cache_entries": len(module.model["sole_model"]._compiled_cache[0]),
    }
    assert result["compile_cache_entries"] > 0
    write_json(directory / "result.json", result)


def summarize(args):
    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    results = []
    for backend, label, color in [("reference-oeq", "NequIP + OEQ", "tab:green"), ("equitorch", "equitorch", "tab:orange")]:
        for index, seed in enumerate([456, 457, 458]):
            directory = args.output / f"{backend}-seed{seed}"
            history = json.loads((directory / "history.json").read_text())
            results.append(json.loads((directory / "result.json").read_text()))
            x = [row["step"] for row in history]
            for axis, key in [(axes[0, 0], "loss"), (axes[0, 1], "weighted_sum"), (axes[1, 0], "forces_mae")]:
                axis.plot(x, [row["val"][key] for row in history], color=color,
                          alpha=0.7, label=label if index == 0 else None)
            axes[1, 1].plot(x, [row["train_loss"] for row in history], color=color,
                            alpha=0.7, label=label if index == 0 else None)
    for axis, name in zip(axes.reshape(-1), ["EMA 验证 MSE 损失", "EMA 验证监控指标", "EMA 验证力 MAE / (eV/Å)", "每轮训练 MSE 损失"]):
        axis.set(xlabel="优化步数", ylabel=name, yscale="log")
        axis.grid(alpha=0.25)
        axis.legend()
    fig.savefig(args.output / "curves.png", dpi=160)
    plt.close(fig)
    write_json(args.output / "comparison.json", results)
    lines = ["# NequIP 教程设置的 MD 训练复现", "",
             "采用教程的1000轮上限、Adam 0.01、ReduceLROnPlateau、EMA 0.999、早停和ZBL。",
             "两边通过相同的NequIP/Lightning训练及FX/Inductor编译组件训练，模型独立初始化。",
             "参考仅使用OpenEquivariance。保留乙醇800/200/1000划分，标签统一为eV。",
             "日志使用本地CSV。验证监控为教程的能量MAE与力MAE等权平均，测试采用最优EMA检查点。",
             "", "| 模型 | 种子 | 轮数 | 步数 | 早停 | 最优EMA监控值 | 测试力MAE/eVÅ⁻¹ |",
             "|------|------|------|------|------|----------------|------------------|"]
    for row in results:
        force = row["test"][0]["test0_epoch/forces_mae"]
        lines.append(f"| {row['backend']} | {row['seed']} | {row['epochs']} | {row['steps']} "
                     f"| {row['early_stopped']} | {row['best_score']:.7g} | {force:.7g} |")
    for backend in ["reference-oeq", "equitorch"]:
        values = [row["test"][0]["test0_epoch/forces_mae"] for row in results if row["backend"] == backend]
        lines += ["", f"{backend} 测试力MAE均值为 {float(np.mean(values)):.7g} eV/Å。"]
    lines += ["", "![三个种子的训练与EMA验证曲线](curves.png)", "",
              "各条线保留独立种子及实际早停终点。横轴为优化步数，各运行的停止条件、",
              "最优检查点、学习率和逐步帧编号哈希均有记录。早停表示满足教程的监控条件。", ""]
    (args.output / "report.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=ROOT / "dev-docs/experiments/nequip-md-2026-11-09")
    parser.add_argument("--output", type=Path, default=ROOT / "dev-docs/experiments/nequip-md-tutorial-2026-11-10")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--backend", choices=["reference-oeq", "equitorch"])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.baseline = args.baseline.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.worker:
        worker(args)
        return
    if (args.output / "manifest.json").exists():
        if not args.resume:
            raise RuntimeError("输出目录已含实验清单，使用 --resume 或新的 --output")
        manifest = json.loads((args.output / "manifest.json").read_text())
        assert manifest["script_sha256"] == sha256(__file__)
    else:
        prepare(args)
    status = {"stage": "smoke", "active": None, "completed": []}

    def run(backend, seed, smoke=False):
        name = f"{backend}-seed{seed}" + ("-smoke" if smoke else "")
        if (args.output / name / "result.json").exists():
            status["completed"].append(name)
            return
        command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--backend", backend,
                   "--seed", str(seed), "--output", str(args.output)]
        if smoke:
            command.append("--smoke")
        status["active"] = name
        write_json(args.output / "status.json", status)
        environment = {**os.environ, "OMP_NUM_THREADS": "1", "TORCHINDUCTOR_COMPILE_THREADS": "2",
                       "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"}
        with (args.output / f"{name}.log").open("w") as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                           env=environment, check=True)
        status["completed"].append(name)
        status["active"] = None
        write_json(args.output / "status.json", status)

    try:
        for backend in ["reference-oeq", "equitorch"]:
            run(backend, 456, smoke=True)
        if args.smoke_only:
            status["stage"] = "smoke_complete"
            return
        status["stage"] = "training"
        for seed in [456, 457, 458]:
            for backend in ["reference-oeq", "equitorch"]:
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
