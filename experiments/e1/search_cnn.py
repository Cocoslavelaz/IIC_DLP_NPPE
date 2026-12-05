"""Search M1 architectures, then tune learning rate and label smoothing on the top two."""

import argparse
import json
from dataclasses import asdict
from datetime import datetime, timezone
from itertools import product

from experiments.e1.custom_cnn import ARCHITECTURES
from experiments.e1.train_cnn import (
    add_training_arguments,
    resolve_device,
    train_trial,
    validate_training_arguments,
)
from experiments.e1.training import write_json
from src.dataset import PlantDiseaseDataset


BASE_LR = 3e-4
BASE_SMOOTHING = 0.0
WEIGHT_DECAY = 1e-2
LEARNING_RATES = (1e-4, BASE_LR)
LABEL_SMOOTHING = (BASE_SMOOTHING, 0.1)


def val_accuracy(result):
    return result["val_accuracy"]


def run_search(args, device, run_dir):
    train_data = PlantDiseaseDataset("train")
    val_data = PlantDiseaseDataset("val")
    run_dir.mkdir(parents=True)

    def run_trial(stage, architecture, lr, smoothing):
        trial_dir = run_dir / stage / f"{architecture}-lr{lr:g}-ls{smoothing:g}"
        result = train_trial(
            train_data, val_data, args, device, trial_dir, architecture=architecture,
            lr=lr, label_smoothing=smoothing, weight_decay=WEIGHT_DECAY,
        )
        result["checkpoint"] = (trial_dir / result["checkpoint"]).relative_to(run_dir).as_posix()
        return result

    stage1 = [run_trial("stage1", name, BASE_LR, BASE_SMOOTHING) for name in ARCHITECTURES]
    # Stable ranking keeps A–G order when validation accuracy ties.
    finalists = sorted(stage1, key=val_accuracy, reverse=True)[:2]
    write_json(run_dir / "stage1.json", {"trials": stage1, "finalists": finalists})

    stage2 = []
    for finalist in finalists:
        for lr, smoothing in product(LEARNING_RATES, LABEL_SMOOTHING):
            reused = (lr, smoothing) == (BASE_LR, BASE_SMOOTHING)
            result = finalist if reused else run_trial(
                "stage2", finalist["architecture_id"], lr, smoothing
            )
            stage2.append({**result, "reused_stage1": reused})

    winner = max(stage2, key=val_accuracy)
    write_json(run_dir / "summary.json", {
        "split_manifest": "data/manifests/split_v1.csv",
        "selection_metric": "val_accuracy",
        "stage1": stage1,
        "finalists": [trial["architecture_id"] for trial in finalists],
        "stage2": stage2,
        "best_trial": winner,
    })
    return winner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_arguments(parser)
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without loading data")
    args = parser.parse_args()
    validate_training_arguments(parser, args)
    plan = {
        "architectures": {name: asdict(spec) for name, spec in ARCHITECTURES.items()},
        "stage1": {"lr": BASE_LR, "label_smoothing": BASE_SMOOTHING},
        "stage2": {
            "top_architectures": 2,
            "learning_rates": LEARNING_RATES,
            "label_smoothing": LABEL_SMOOTHING,
            "reuse_stage1_baseline": True,
        },
        "weight_decay": WEIGHT_DECAY,
        "epochs_per_trial": args.epochs,
        "total_training_runs": (
            len(ARCHITECTURES) + 2 * (len(LEARNING_RATES) * len(LABEL_SMOOTHING) - 1)
        ),
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return

    device = resolve_device(parser, args)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = args.output_dir / f"e1-m1-search-s{args.seed}-{timestamp}"
    winner = run_search(args, device, run_dir)
    print(f"Best trial: {winner['architecture_id']} (lr={winner['lr']:g}, "
          f"label smoothing={winner['label_smoothing']:g}, "
          f"val accuracy={winner['val_accuracy']:.4f}, macro-F1={winner['val_macro_f1']:.4f})")
    print(f"Results: {run_dir}")


if __name__ == "__main__":
    main()
