"""Summarize a completed E3 search using its saved validation histories."""

import argparse
import json
import os
import shutil
from pathlib import Path

from experiments.e1.random_search import EPOCHS, PROJECT_ROOT, TRIALS


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def report(run_dir, output_dir):
    plan = read_json(run_dir / "plan.json")
    summary = read_json(run_dir / "summary.json")
    trials = summary["trials"]
    models = list(plan["models"])
    if (summary["completed_trials"] != len(TRIALS) or summary["total_trials"] != len(TRIALS)
            or len(trials) != len(TRIALS) or len(models) != 1 or models[0] not in ("M4", "M5", "M6")):
        raise ValueError("All ten trials of a single E3 model must finish before reporting")
    model_id = models[0]
    architecture = plan["models"][model_id]["architecture"]
    if [row["trial_id"] for row in trials] != [row["trial_id"] for row in plan["trials"]]:
        raise ValueError("Search results do not agree with trial plan")

    best = max(trials, key=lambda row: row["val_accuracy"])
    if best != summary["best_by_model"][model_id]:
        raise ValueError("Saved best trial disagrees with validation accuracy")
    for trial in trials:
        checkpoint = run_dir / trial["checkpoint"]
        config = read_json(checkpoint.parent / "config.json")
        history = [json.loads(line) for line in (run_dir / trial["history"]).read_text(encoding="utf-8").splitlines()]
        if (trial["model_id"] != model_id or config["model_id"] != model_id
                or [row["epoch"] for row in history] != list(range(1, EPOCHS + 1))
                or not checkpoint.is_file() or not (run_dir / trial["learning_curves"]).is_file()
                or config["split_manifest"] != plan["split_manifest"]
                or config["initialization"] != "imagenet_pretrained"
                or config["fine_tuning"] != "all_layers"
                or config["parameters"] != config["trainable_parameters"]
                or any(trial[key] != value for key, value in max(history, key=lambda row: row["val_accuracy"]).items())):
            raise ValueError(f"Inconsistent completed trial: {trial['trial_id']}")

    output_dir.mkdir(parents=True, exist_ok=True)
    figure = output_dir / f"{model_id.lower()}_best_learning_curves.png"
    shutil.copyfile(run_dir / best["learning_curves"], figure)

    def link(path):
        return Path(os.path.relpath(path, output_dir)).as_posix()

    hours = sum(row["elapsed_seconds"] for row in trials) / 3600
    lines = [
        f"# E3 {model_id} {architecture} Random Search 結果",
        "",
        f"使用 `{plan['split_manifest']}`、ImageNet-1K V1 預訓練權重、all-layer fine-tuning、seed {plan['training_seed']}。",
        f"全部 {len(trials)} 組、{len(trials) * EPOCHS} 個 epochs 已完成，訓練與驗證合計 {hours:.2f} 小時。",
        "所有結果均為 validation 指標，依最高 val accuracy 選 checkpoint，macro-F1 取自同一輪。",
        "",
        "## 最佳模型設定",
        "",
        "| Trial | Batch size | Optimizer | LR | Scheduler | Label smoothing | Weight decay | 最佳 epoch | Val accuracy | Val macro-F1 |",
        "| --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
        f"| **{best['trial_id']}** | {best['batch_size']} | {best['optimizer']} | {best['lr']:g} | {best['scheduler']} | {best['label_smoothing']:g} | {best['weight_decay']:g} | **{best['epoch']}** | **{best['val_accuracy']:.2%}** | **{best['val_macro_f1']:.4f}** |",
        "",
        f"最佳 trial 的完整 20 epochs 耗時 {best['elapsed_seconds']/60:.1f} 分鐘，峰值 PyTorch allocated 顯存 {best['peak_gpu_allocated_bytes']/2**20:.0f} MiB；可訓練參數量為 {best['parameters']:,}。",
        "",
        f"![{model_id} 最佳 trial 的 learning curves]({figure.name})",
        "",
        "## 全部試驗結果",
        "",
        "| Trial | Batch size | Optimizer | LR | Scheduler | Label smoothing | Weight decay | 最佳 epoch | Val accuracy | Macro-F1 | 時間 (min) | 峰值顯存 (MiB) | Learning curves |",
        "| --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for trial in trials:
        accuracy = f"{trial['val_accuracy']:.2%}"
        f1 = f"{trial['val_macro_f1']:.4f}"
        if trial is best:
            accuracy, f1 = f"**{accuracy}**", f"**{f1}**"
        lines.append(
            f"| {trial['trial_id']} | {trial['batch_size']} | {trial['optimizer']} | {trial['lr']:g} | "
            f"{trial['scheduler']} | {trial['label_smoothing']:g} | {trial['weight_decay']:g} | "
            f"{trial['epoch']} | {accuracy} | {f1} | {trial['elapsed_seconds']/60:.1f} | "
            f"{trial['peak_gpu_allocated_bytes']/2**20:.0f} | [圖]({link(run_dir / trial['learning_curves'])}) |"
        )
    lines.extend([
        "", "## 實驗產物", "",
        f"- Run ID `{run_dir.name}`。", f"- [搜尋設定]({link(run_dir / 'plan.json')})。",
        f"- [完整結果 JSON]({link(run_dir / 'summary.json')})。",
        f"- [最佳模型權重]({link(run_dir / best['checkpoint'])})。",
        f"- [最佳 trial 逐輪紀錄]({link(run_dir / best['history'])})。",
        "- 所有權重保存在原 run 目錄；未執行 heldout 評估。", "",
    ])
    output = output_dir / f"{model_id.lower()}_random_search_results.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"{best['trial_id']} / epoch {best['epoch']} / val accuracy {best['val_accuracy']:.2%} / macro-F1 {best['val_macro_f1']:.4f}")
    print(f"Report: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "experiments/e3")
    args = parser.parse_args()
    report(args.run_dir.resolve(), args.output_dir.resolve())


if __name__ == "__main__":
    main()
