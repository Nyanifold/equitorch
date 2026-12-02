"""复用 MD 基线实验，串行重跑启用 OpenEquivariance 的原始 NequIP。

先进行六步能量／力训练冒烟，再按基线种子逐一重新训练。数据、批次顺序、
初始化种子及优化设置读取基线清单。全部模型通过公开构造器重新初始化。
"""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys

from compare_nequip_md_training import ROOT, STEP_FIELDS, sha256, write_json


WORKER = ROOT / "scripts/compare_nequip_md_training.py"


def check_records(baseline, directory):
    """核对优化步、批次、损失口径与初始参数，返回运行摘要。"""
    result = json.loads((directory / "result.json").read_text())
    original = json.loads((baseline / "result.json").read_text())
    assert result["initial_parameter_sha256"] == original["initial_parameter_sha256"]
    assert result["parameter_count"] == original["parameter_count"]
    with (directory / "steps.csv").open() as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == STEP_FIELDS
        rows = list(reader)
    with (baseline / "steps.csv").open() as stream:
        baseline_rows = list(csv.DictReader(stream))
    assert len(rows) == result["steps"]
    for current, previous in zip(rows, baseline_rows):
        for key in ["step", "epoch", "batch", "batch_sha256", "num_graphs", "num_atoms", "lr"]:
            assert current[key] == previous[key], (key, current[key], previous[key])
        assert all(math.isfinite(float(current[key])) for key in
                   ["loss", "energy_per_atom_mse", "forces_mse", "grad_norm", "step_seconds"])
        assert float(current["grad_norm"]) > 0
        assert math.isclose(float(current["loss"]), 0.5 * (
            float(current["energy_per_atom_mse"]) + float(current["forces_mse"])
        ), rel_tol=1e-10)
    if not result["smoke"]:
        assert len(rows) == len(baseline_rows)
    execution = json.loads((directory / "execution.json").read_text())
    assert len(execution) == 4
    assert all(row["class"].endswith(".OpenEquivarianceTensorProductScatter") for row in execution)
    result["median_step_ms"] = statistics.median(
        float(row["step_seconds"]) * 1000 for row in rows[20:]
    ) if len(rows) > 20 else None
    return result


def summarize(args, manifest):
    """生成三种执行方式的重叠图和中文报告。"""
    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = ["Noto Sans CJK SC", "DejaVu Sans"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    axes = axes.reshape(-1)
    groups = [
        ("reference", "NequIP 默认", args.baseline, "tab:blue"),
        ("reference-oeq", "NequIP + OpenEquivariance", args.output, "tab:green"),
        ("equitorch", "equitorch", args.baseline, "tab:orange"),
    ]
    summaries = {}
    for backend, label, directory, color in groups:
        histories, results, medians = [], [], []
        for seed in manifest["seeds"]:
            run = directory / f"{backend}-seed{seed}"
            histories.append(json.loads((run / "history.json").read_text()))
            results.append(json.loads((run / "result.json").read_text()))
            with (run / "steps.csv").open() as stream:
                medians.append(statistics.median(
                    float(row["step_seconds"]) * 1000 for row in csv.DictReader(stream)
                    if int(row["step"]) > 20
                ))
        steps = np.array([row["step"] for row in histories[0]])
        seconds = np.array([[row["train_seconds"] for row in history] for history in histories])
        losses = np.array([[row["val"]["loss"] for row in history] for history in histories])
        forces = np.array([[row["val"]["forces_rmse"] for row in history] for history in histories])
        training = np.array([[row["train_loss"] for row in history[1:]] for history in histories])
        for axis, x, values in [
            (axes[0], steps, losses), (axes[1], seconds.mean(axis=0), losses),
            (axes[2], steps, forces), (axes[3], steps[1:], training),
        ]:
            axis.plot(x, values.mean(axis=0), label=label, color=color)
            axis.fill_between(x, values.min(axis=0), values.max(axis=0), color=color, alpha=0.13)
        summaries[backend] = {
            "runs": results, "median_step_ms_by_seed": medians,
            "mean_median_step_ms": statistics.mean(medians),
            "mean_final_train_loss": float(training[:, -1].mean()),
            "mean_final_val_loss": float(losses[:, -1].mean()),
            "std_final_val_loss": float(losses[:, -1].std(ddof=1)),
            "mean_train_seconds": float(seconds[:, -1].mean()),
        }
    for axis, xlabel, ylabel in zip(
        axes, ["优化步数", "累计训练时间 / 秒", "优化步数", "优化步数"],
        ["验证总损失", "验证总损失", "验证力 RMSE / (kcal/mol/Å)", "每轮平均训练损失"],
    ):
        axis.set(xlabel=xlabel, ylabel=ylabel, yscale="log")
        axis.grid(alpha=0.25)
        axis.legend()
    fig.savefig(args.output / "curves.png", dpi=160)
    plt.close(fig)
    write_json(args.output / "comparison.json", summaries)
    lines = [
        "# NequIP OpenEquivariance MD 训练比较", "", "## 设置", "",
        "复用上次乙醇 CCSD(T) MD 实验的数据、划分、逐轮批次、三个种子和优化配置。",
        "使用原仓库公开的 enable_OpenEquivariance modifier，四层均实际调用",
        "OpenEquivarianceTensorProductScatter。每次重新初始化并与上次参考初始参数哈希核对。",
        "", f"- OpenEquivariance 版本为 {manifest['openequivariance_version']}。",
        f"- 每个种子训练 {manifest['epochs']} 轮，共 {manifest['epochs'] * 160} 步。",
        "- batch size 5，Adam 恒定学习率 0.001，FP32，同一 RTX 2080 Ti GPU 0。",
        "- 即时执行，OEQ torch_op=True、use_opaque=False、deterministic=False。",
        "- 总损失为 0.5 × [每原子能量 MSE + 笛卡尔力分量 MSE]。",
        "- 先六步训练冒烟，再串行运行种子 456、457、458。",
        "- NequIP 默认与 equitorch 两条基线来自上次记录，OEQ 为本次新运行。",
        "", "## 三个种子的均值", "",
        "| 执行方式 | 最终训练损失 | 最终验证损失 ± 样本标准差 | 稳态单步/ms | 训练计时/s |",
        "|----------|--------------|------------------------------|-------------|------------|",
    ]
    for backend, label, _, _ in groups:
        result = summaries[backend]
        lines.append(
            f"| {label} | {result['mean_final_train_loss']:.6g} "
            f"| {result['mean_final_val_loss']:.6g} ± {result['std_final_val_loss']:.6g} "
            f"| {result['mean_median_step_ms']:.3f} | {result['mean_train_seconds']:.2f} |"
        )
    lines += ["", "![三种执行方式的重叠曲线](curves.png)", "", "## 解释边界", "",
              "稳态单步耗时取第21步起各次运行的中位数，再对种子取均值。训练计时使用",
              "相同的 CUDA 同步口径，诊断、数据准备、验证和日志另计。阴影为种子范围。",
              "OpenEquivariance 的并行浮点归约会引入舍入差异，相同初始化的训练轨迹也可能",
              "逐步分离。三个种子及20轮结果用于此次设置下的比较。", ""]
    (args.output / "report.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=ROOT / "dev-docs/experiments/nequip-md-2026-11-09")
    parser.add_argument("--output", type=Path, default=ROOT / "dev-docs/experiments/nequip-md-oeq-2026-11-10")
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    args.baseline, args.output = args.baseline.resolve(), args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "manifest.json").exists():
        raise RuntimeError("输出目录已有实验，请使用新的 --output")
    manifest = json.loads((args.baseline / "manifest.json").read_text())
    for filename, expected in manifest["source_hashes"].items():
        if sha256(ROOT / filename) != expected:
            raise RuntimeError(f"实现源码与基线有差异 {filename}")
    assert sha256(args.baseline / "data.pt") == manifest["prepared_data_sha256"]
    manifest.update({
        "baseline_dir": str(args.baseline), "script_sha256": sha256(WORKER),
        "orchestrator_sha256": sha256(__file__),
        "openequivariance_version": importlib.metadata.version("openequivariance"),
        "reference_modifier": "enable_OpenEquivariance",
        "baseline_initial_parameter_sha256": {
            str(seed): json.loads((args.baseline / f"reference-seed{seed}" / "result.json").read_text())
            ["initial_parameter_sha256"] for seed in manifest["seeds"]
        },
    })
    shutil.copy2(args.baseline / "data.pt", args.output / "data.pt")
    shutil.copy2(WORKER, args.output / "runner-used.py")
    shutil.copy2(__file__, args.output / "orchestrator-used.py")
    write_json(args.output / "manifest.json", manifest)
    status = {"stage": "smoke", "completed": [], "active": None}

    def run(seed, smoke=False):
        name = f"reference-oeq-seed{seed}" + ("-smoke" if smoke else "")
        status["active"] = name
        write_json(args.output / "status.json", status)
        command = [sys.executable, str(WORKER), "--worker", "--backend", "reference-oeq",
                   "--seed", str(seed), "--output", str(args.output), "--device", str(args.device)]
        if smoke:
            command.append("--smoke")
        print(f"开始 {name}", flush=True)
        with (args.output / f"{name}.log").open("w") as log:
            process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, env={**os.environ, "OMP_NUM_THREADS": "1", "PYTHONUNBUFFERED": "1"})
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
            raise RuntimeError(f"{name} 失败，exit={code}")
        check_records(args.baseline / f"reference-seed{seed}", args.output / name)
        status["completed"].append(name)
        status["active"] = None
        write_json(args.output / "status.json", status)

    try:
        run(manifest["seeds"][0], smoke=True)
        print("OEQ 冒烟与基线记录核对通过", flush=True)
        status["stage"] = "training"
        for seed in manifest["seeds"]:
            run(seed)
        summarize(args, manifest)
        status["stage"] = "complete"
    except BaseException as error:
        status.update(stage="failed", error=repr(error))
        raise
    finally:
        write_json(args.output / "status.json", status)


if __name__ == "__main__":
    main()
