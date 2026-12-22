"""Evaluate a validation-selected E3 checkpoint on the split_v2 heldout set."""

import argparse
import csv
from datetime import datetime, timezone
from hashlib import file_digest
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from experiments.e1.evaluate_heldout import predict, read_json, save_confusion_matrix
from experiments.e1.random_search import PROJECT_ROOT, TRIALS
from experiments.e1.training import resolve_device, write_json
from experiments.e3.random_search import MODEL_FACTORIES, MODEL_METADATA
from src.dataset import PlantDiseaseDataset


DEFAULT_SEARCH = PROJECT_ROOT / "runs/e3-m6-v2-random-search-s42"
MANIFEST = "data/manifests/split_v2.csv"


def sha256(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def selected_checkpoint(search_dir, split_manifest, class_to_idx, *, model_id="M6"):
    plan = read_json(search_dir / "plan.json")
    summary = read_json(search_dir / "summary.json")
    trials = summary["trials"]
    if (summary["completed_trials"] != len(TRIALS) or summary["total_trials"] != len(TRIALS)
            or len(trials) != len(TRIALS) or list(plan["models"]) != [model_id]
            or any(row["model_id"] != model_id for row in trials)
            or [row["trial_id"] for row in trials] != [row["trial_id"] for row in plan["trials"]]):
        raise ValueError(f"All {model_id} search trials must be complete before heldout evaluation")
    if (plan["split_manifest"] != split_manifest
            or plan["split_manifest_sha256"] != sha256(PROJECT_ROOT / split_manifest)):
        raise ValueError("The heldout manifest disagrees with the training search plan")

    best = max(trials, key=lambda row: row["val_accuracy"])
    if summary["best_by_model"][model_id] != best:
        raise ValueError("Search winner disagrees with validation accuracy")
    checkpoint = search_dir / best["checkpoint"]
    config = read_json(checkpoint.parent / "config.json")
    if (config["model_id"] != model_id or config["architecture_id"] != MODEL_METADATA[model_id]["architecture_id"]
            or config["split_manifest"] != split_manifest or config["class_to_idx"] != class_to_idx
            or config["initialization"] != "imagenet_pretrained" or config["fine_tuning"] != "all_layers"
            or config["parameters"] != config["trainable_parameters"]):
        raise ValueError("Checkpoint training configuration disagrees with the evaluation dataset or model")
    return checkpoint, best, plan


def load_model(checkpoint_path, selected, num_classes, device, *, model_id="M6"):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if (checkpoint["architecture_id"] != MODEL_METADATA[model_id]["architecture_id"] or checkpoint["num_classes"] != num_classes
            or any(checkpoint["metrics"][key] != selected[key]
                   for key in ("epoch", "val_accuracy", "val_macro_f1"))):
        raise ValueError(f"Checkpoint does not match the validation-selected {model_id} model")
    model = MODEL_FACTORIES[model_id](num_classes, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.to(device).eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(MODEL_FACTORIES), default="M6")
    parser.add_argument("--search-dir", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "runs")
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("batch-size must be positive and num-workers must be nonnegative")
    device = resolve_device(parser, args)
    dataset = PlantDiseaseDataset("heldout", split_manifest=MANIFEST)
    classes = sorted(dataset.class_to_idx, key=dataset.class_to_idx.get)
    manifest = PROJECT_ROOT / MANIFEST
    with manifest.open(encoding="utf-8", newline="") as file:
        group_ids = {row["relative_path"]: row["group_id"] for row in csv.DictReader(file) if row["split"] == "heldout"}
    if len(group_ids) != len(dataset):
        raise ValueError("Duplicate or missing heldout paths")

    model_id = args.model
    search_dir = args.search_dir or PROJECT_ROOT / "runs" / f"e3-{model_id.lower()}-v2-random-search-s42"
    checkpoint, selection, plan = selected_checkpoint(search_dir.resolve(), dataset.split_manifest, dataset.class_to_idx, model_id=model_id)
    checkpoint_hash = sha256(checkpoint)
    model = load_model(checkpoint, selection, len(classes), device, model_id=model_id)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = args.output_dir / f"e3-{model_id.lower()}-heldout-v2-{timestamp}"
    directory = run_dir / model_id
    directory.mkdir(parents=True)
    write_json(run_dir / "class_to_idx.json", dataset.class_to_idx)
    print(f"Evaluating {selection['trial_id']} epoch {selection['epoch']} on {len(dataset)} heldout images", flush=True)
    print(f"Outputs: {run_dir}", flush=True)

    confusion = predict(model, loader, group_ids, classes, device, directory / "predictions.csv")
    result = save_confusion_matrix(confusion, classes, f"{model_id} {MODEL_METADATA[model_id]['architecture']} (split_v2)", directory)
    result.update({
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_hash,
        "validation_trial": selection["trial_id"],
        "validation_epoch": selection["epoch"],
        "val_accuracy": selection["val_accuracy"],
        "val_macro_f1": selection["val_macro_f1"],
    })
    write_json(directory / "metrics.json", result)
    write_json(run_dir / "summary.json", {
        "split": "heldout", "split_manifest": MANIFEST, "split_manifest_sha256": plan["split_manifest_sha256"],
        "device": str(device), "batch_size": args.batch_size, "models": {model_id: result},
    })
    print(f"{model_id}: accuracy={result['accuracy']:.4%}, macro-F1={result['macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
