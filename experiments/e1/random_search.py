"""Evaluate the same ten pre-selected hyperparameter sets for M1, M2 and M3."""

import argparse
import json
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import file_digest
from pathlib import Path
from types import SimpleNamespace

import torch
import torchvision

from experiments.e1.custom_cnn import ARCHITECTURES, CustomCNN
from experiments.e1.train_resnet34 import build_resnet34
from experiments.e1.training import fit_classifier, resolve_device, write_json
from experiments.e1.vgg16 import build_vgg16
from src.dataset import PlantDiseaseDataset


SEED = 42
EPOCHS = 20
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = "data/manifests/split_v1.csv"

# Frozen draw from Random(42).sample over the 324 previously agreed combinations.
# Order: batch size, optimizer, learning rate, scheduler, smoothing, weight decay.
TRIALS = (
    (8, "AdamW", 3e-4, "Fixed LR", 0.1, 0.0),
    (8, "Adam", 1e-4, "Exponential Decay", 0.0, 0.0),
    (16, "Adam", 3e-4, "Exponential Decay", 0.0, 1e-2),
    (16, "Adam", 1e-4, "Exponential Decay", 0.1, 1e-2),
    (16, "Adam", 1e-4, "Cyclical LR", 0.0, 0.0),
    (8, "AdamW", 3e-4, "Exponential Decay", 0.1, 1e-2),
    (8, "AdamW", 1e-4, "Exponential Decay", 0.1, 1e-3),
    (32, "AdamW", 3e-4, "Cyclical LR", 0.1, 0.0),
    (8, "AdamW", 1e-4, "Cyclical LR", 0.0, 1e-2),
    (32, "SGD", 1e-2, "Exponential Decay", 0.0, 1e-2),
)

MODEL_METADATA = {
    "M1": {
        "architecture": "CustomCNN",
        "architecture_id": "C",
        "architecture_spec": asdict(ARCHITECTURES["C"]),
    },
    "M2": {"architecture": "VGG-16", "architecture_id": "vgg16"},
    "M3": {"architecture": "ResNet-34", "architecture_id": "resnet34"},
}


def build_m1(num_classes):
    return CustomCNN(num_classes, architecture="C")


MODEL_FACTORIES = {"M1": build_m1, "M2": build_vgg16, "M3": build_resnet34}


def search_plan(models=None, split_manifest=DEFAULT_MANIFEST, *, model_metadata=MODEL_METADATA):
    models = tuple(model_metadata) if models is None else models
    return {
        "sampling_seed": SEED,
        "training_seed": SEED,
        "epochs_per_trial": EPOCHS,
        "split_manifest": split_manifest,
        "splits": ["train", "val"],
        "selection_metric": "val_accuracy",
        "models": {model: model_metadata[model] for model in models},
        "trials": [
            {
                "trial_id": f"trial-{index:02d}",
                "batch_size": batch_size,
                "optimizer": optimizer,
                "lr": lr,
                "scheduler": scheduler,
                "label_smoothing": smoothing,
                "weight_decay": weight_decay,
            }
            for index, (batch_size, optimizer, lr, scheduler, smoothing, weight_decay)
            in enumerate(TRIALS, start=1)
        ],
        "total_training_runs": len(models) * len(TRIALS),
        "scheduler_rules": {
            "Fixed LR": {"step_interval": None},
            "Cyclical LR": {
                "step_interval": "batch", "base_lr_factor": 1 / 3,
                "max_lr_factor": 10 / 3, "cycle_epochs": 4,
                "mode": "triangular", "cycle_momentum": False,
            },
            "Exponential Decay": {"step_interval": "epoch", "gamma": 0.95},
        },
        "sgd_momentum": 0.9,
    }


def plot_learning_curves(trial_dir, history, best):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    figure.suptitle(f"{trial_dir.parent.parent.name} / {trial_dir.parent.name}")
    loss, accuracy, macro_f1, lr = axes.flat
    loss.plot(epochs, [row["train_loss"] for row in history], label="Train loss")
    loss.plot(epochs, [row["val_loss"] for row in history], label="Validation loss")
    loss.set_title("Cross-entropy loss")
    loss.legend()

    for ax, metric, title in (
        (accuracy, "val_accuracy", "Validation accuracy"),
        (macro_f1, "val_macro_f1", "Validation macro-F1"),
    ):
        ax.plot(epochs, [row[metric] for row in history])
        ax.scatter(best["epoch"], best[metric], color="#D55E00", zorder=3, label="Best accuracy epoch")
        ax.set_title(title)
    accuracy.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    lr.plot(epochs, [row["lr_start"] for row in history], label="Start of epoch")
    lr.fill_between(epochs, [row["lr_min"] for row in history],
                    [row["lr_max"] for row in history], alpha=0.2, label="Batch LR range")
    lr.set_yscale("log")
    lr.set_title("Learning rate")
    lr.legend()
    for ax in axes.flat:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.25)
    temporary = trial_dir / "learning_curves.png.tmp"
    figure.savefig(temporary, dpi=160, format="png")
    plt.close(figure)
    temporary.replace(trial_dir / "learning_curves.png")


def completed_attempt(trial_dir):
    for attempt in sorted(trial_dir.glob("attempt-*"), reverse=True):
        summary_path = attempt / "summary.json"
        if not summary_path.is_file():
            continue
        result = json.loads(summary_path.read_text(encoding="utf-8"))
        history = [json.loads(line) for line in (attempt / "history.jsonl").read_text().splitlines()]
        best = max(history, key=lambda row: row["val_accuracy"])
        if (len(history) != EPOCHS or not (attempt / result["checkpoint"]).is_file()
                or any(result[key] != value for key, value in best.items())):
            raise ValueError(f"Incomplete or inconsistent saved result: {attempt}")
        return attempt, result, history
    return None


def run_trial(run_dir, model_id, trial, train_data, val_data, args, device, *,
              model_factory, model_metadata):
    trial_dir = run_dir / model_id / trial["trial_id"]
    completed = completed_attempt(trial_dir)
    if completed is None:
        # Keep partial attempts available for inspection and restart them from scratch.
        attempt_number = 1 + max(
            (int(path.name.removeprefix("attempt-")) for path in trial_dir.glob("attempt-*")),
            default=0,
        )
        attempt = trial_dir / f"attempt-{attempt_number:02d}"
        training_args = SimpleNamespace(
            epochs=EPOCHS, seed=SEED, batch_size=trial["batch_size"],
            num_workers=args.num_workers, output_dir=run_dir,
        )
        metadata = {
            **model_metadata,
            "model_id": model_id,
            "trial_id": trial["trial_id"],
            "torchvision_version": torchvision.__version__,
        }
        print(f"Training {model_id} / {trial['trial_id']}", flush=True)
        result = fit_classifier(
            model_factory, train_data, val_data, training_args, device, attempt,
            model_metadata=metadata, lr=trial["lr"], label_smoothing=trial["label_smoothing"],
            weight_decay=trial["weight_decay"], optimizer_name=trial["optimizer"],
            scheduler_name=trial["scheduler"],
        )
        history = [json.loads(line) for line in (attempt / "history.jsonl").read_text().splitlines()]
    else:
        attempt, result, history = completed
        print(f"Reusing completed {model_id} / {trial['trial_id']}", flush=True)

    if not (attempt / "learning_curves.png").is_file():
        plot_learning_curves(attempt, history, result)
    return {
        **result, "model_id": model_id, "trial_id": trial["trial_id"],
        "checkpoint": (attempt / result["checkpoint"]).relative_to(run_dir).as_posix(),
        "history": (attempt / "history.jsonl").relative_to(run_dir).as_posix(),
        "learning_curves": (attempt / "learning_curves.png").relative_to(run_dir).as_posix(),
    }


def run_search(args, device, run_dir, *, model_factories=MODEL_FACTORIES, model_metadata=MODEL_METADATA):
    # Check plotting dependencies before committing to a long training run.
    import matplotlib

    plan = search_plan(args.models, args.split_manifest, model_metadata=model_metadata)
    if args.split_manifest != DEFAULT_MANIFEST:
        with (PROJECT_ROOT / args.split_manifest).open("rb") as file:
            plan["split_manifest_sha256"] = file_digest(file, "sha256").hexdigest()
    plan["runtime"] = {
        "device": str(device), "num_workers": args.num_workers,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch_version": torch.__version__, "torchvision_version": torchvision.__version__,
        "matplotlib_version": matplotlib.__version__,
    }
    plan = json.loads(json.dumps(plan))  # Normalize tuples for resume comparisons.
    plan_path = run_dir / "plan.json"
    if run_dir.exists():
        if not plan_path.is_file() or json.loads(plan_path.read_text(encoding="utf-8")) != plan:
            raise ValueError(f"Existing run has a different or missing plan: {run_dir}")
    else:
        run_dir.mkdir(parents=True)
        write_json(plan_path, plan)

    train_data = PlantDiseaseDataset("train", split_manifest=plan["split_manifest"])
    val_data = PlantDiseaseDataset("val", split_manifest=plan["split_manifest"])
    results = []
    best_by_model = {}
    for model_id in plan["models"]:
        for trial in plan["trials"]:
            result = run_trial(run_dir, model_id, trial, train_data, val_data, args, device,
                               model_factory=model_factories[model_id], model_metadata=plan["models"][model_id])
            results.append(result)
            previous = best_by_model.get(model_id)
            if previous is None or result["val_accuracy"] > previous["val_accuracy"]:
                best_by_model[model_id] = result
            write_json(run_dir / "summary.json", {
                "selection_metric": "val_accuracy",
                "completed_trials": len(results),
                "total_trials": plan["total_training_runs"],
                "trials": results,
                "best_by_model": best_by_model,
            })
    return best_by_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without loading data")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--run-dir", type=Path, help="Output directory or existing search to resume")
    parser.add_argument("--models", nargs="+", choices=tuple(MODEL_FACTORIES), default=list(MODEL_FACTORIES))
    parser.add_argument("--split-manifest", type=Path, default=Path(DEFAULT_MANIFEST))
    args = parser.parse_args()
    if args.num_workers < 0:
        parser.error("num-workers must be nonnegative")
    if len(args.models) != len(set(args.models)):
        parser.error("models must be unique")
    args.split_manifest = (PROJECT_ROOT / args.split_manifest).resolve().relative_to(PROJECT_ROOT).as_posix()
    if args.dry_run:
        print(json.dumps(search_plan(args.models, args.split_manifest), indent=2))
        return

    device = resolve_device(parser, args)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = args.run_dir or PROJECT_ROOT / "runs" / f"e1-random-search-s{SEED}-{timestamp}"
    run_dir = run_dir.resolve()
    print(f"Search output: {run_dir}", flush=True)
    winners = run_search(args, device, run_dir)
    for model_id, result in winners.items():
        print(f"{model_id}: {result['trial_id']} / epoch {result['epoch']} / "
              f"val accuracy={result['val_accuracy']:.4f} / macro-F1={result['val_macro_f1']:.4f}")


if __name__ == "__main__":
    main()
