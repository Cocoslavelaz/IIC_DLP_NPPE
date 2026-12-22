"""Evaluate validation-selected E1 checkpoints exactly on split_v1 heldout."""

import argparse
import csv
import json
from datetime import datetime, timezone
from hashlib import file_digest
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from experiments.e1.mlp import PlantDiseaseMLP
from experiments.e1.random_search import MODEL_FACTORIES, MODEL_METADATA
from experiments.e1.training import resolve_device, write_json
from src.dataset import PlantDiseaseDataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SEARCH = PROJECT_ROOT / "runs/e1-random-search-s42-20261218T092751070131Z"
DEFAULT_MLP = PROJECT_ROOT / "runs/e1-mlp-s42-20261217T070155168696Z"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def selected_checkpoints(search_dir, mlp_dir=None):
    summary = read_json(search_dir / "summary.json")
    if summary["completed_trials"] != summary["total_trials"]:
        raise ValueError("Random search must be complete before heldout evaluation")
    selected = {}
    for model_id in MODEL_FACTORIES:
        rows = [row for row in summary["trials"] if row["model_id"] == model_id]
        best = max(rows, key=lambda row: row["val_accuracy"])
        if summary["best_by_model"][model_id] != best:
            raise ValueError(f"Inconsistent validation selection for {model_id}")
        checkpoint = search_dir / best["checkpoint"]
        selected[model_id] = (checkpoint, best, read_json(checkpoint.parent / "config.json"))
    if mlp_dir is None:
        return selected
    mlp_summary = read_json(mlp_dir / "summary.json")
    best = max(mlp_summary["trials"], key=lambda row: row["val_accuracy"])
    if mlp_summary["best_trial"] != best:
        raise ValueError("Inconsistent validation selection for MLP")
    selected["MLP"] = (mlp_dir / best["checkpoint"], best, read_json(mlp_dir / "config.json"))
    return selected


def load_model(model_id, checkpoint_path, selected, num_classes, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["num_classes"] != num_classes or any(
        checkpoint["metrics"][key] != selected[key]
        for key in ("epoch", "val_accuracy", "val_macro_f1")
    ):
        raise ValueError(f"Checkpoint disagrees with validation selection: {checkpoint_path}")
    if model_id == "MLP":
        model = PlantDiseaseMLP(checkpoint["hidden_sizes"], checkpoint["activation"], num_classes)
    else:
        if checkpoint["architecture_id"] != MODEL_METADATA[model_id]["architecture_id"]:
            raise ValueError(f"Unexpected architecture for {model_id}")
        model = MODEL_FACTORIES[model_id](num_classes)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def predict(model, loader, group_ids, classes, device, output):
    confusion = torch.zeros((len(classes), len(classes)), dtype=torch.long)
    dataset = loader.dataset
    offset = 0
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "relative_path", "group_id", "true_class_idx", "true_class", "pred_class_idx",
            "pred_class", "correct", "pred_confidence", "true_class_probability",
            *[f"prob_{index}" for index in range(len(classes))],
        ])
        for images, labels in loader:
            logits = model(images.to(device))
            probabilities = logits.softmax(dim=1).cpu()
            predicted = logits.argmax(dim=1).cpu()
            if not torch.isfinite(probabilities).all():
                raise ValueError("Non-finite prediction probabilities")
            indices = labels * len(classes) + predicted
            confusion += torch.bincount(indices, minlength=len(classes)**2).reshape_as(confusion)
            for label, prediction, distribution in zip(labels.tolist(), predicted.tolist(), probabilities.tolist(), strict=True):
                path, expected_label = dataset.samples[offset]
                if label != expected_label:
                    raise ValueError(f"Unexpected dataset ordering for {path}")
                relative_path = path.relative_to(dataset.project_root).as_posix()
                writer.writerow([
                    relative_path, group_ids[relative_path], label, classes[label], prediction,
                    classes[prediction], int(label == prediction), distribution[prediction],
                    distribution[label], *distribution,
                ])
                offset += 1
    if offset != len(dataset) or confusion.sum().item() != len(dataset):
        raise ValueError("Prediction count does not match heldout size")
    return confusion.numpy()


def save_confusion_matrix(confusion, classes, model_id, directory):
    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    correct = confusion.diagonal()
    precision = correct / np.maximum(predicted, 1)
    recall = correct / np.maximum(support, 1)
    f1 = 2 * correct / np.maximum(support + predicted, 1)

    with (directory / "confusion_matrix.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["true_class / predicted_class", *classes])
        writer.writerows([name, *row.tolist()] for name, row in zip(classes, confusion, strict=True))
    with (directory / "class_metrics.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["class_idx", "class", "support", "precision", "recall", "f1"])
        writer.writerows((index, name, int(support[index]), precision[index], recall[index], f1[index])
                         for index, name in enumerate(classes))

    figure, ax = plt.subplots(figsize=(15, 13), layout="constrained")
    normalized = confusion / np.maximum(support[:, None], 1)
    colors = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    labels = [f"{index:02d} {name.replace('_', ' ')}" for index, name in enumerate(classes)]
    ax.set_xticks(range(len(classes)), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(classes)), labels, fontsize=7)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(f"{model_id} | Heldout confusion matrix (row-normalized, counts annotated)", fontweight="bold")
    for row, column in zip(*np.nonzero(confusion), strict=True):
        ax.text(column, row, str(confusion[row, column]), ha="center", va="center", fontsize=6,
                color="white" if normalized[row, column] > 0.55 else "#222222")
    figure.colorbar(colors, ax=ax, label="Share of true class", shrink=0.8)
    figure.savefig(directory / "confusion_matrix.png", dpi=160)
    plt.close(figure)

    return {
        "samples": int(confusion.sum()),
        "correct": int(correct.sum()),
        "accuracy": float(correct.sum() / confusion.sum()),
        "macro_f1": float(f1.mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search-dir", type=Path, default=DEFAULT_SEARCH)
    parser.add_argument("--mlp-dir", type=Path, default=DEFAULT_MLP)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "runs")
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("batch-size must be positive and num-workers must be nonnegative")
    device = resolve_device(parser, args)
    selected = selected_checkpoints(args.search_dir.resolve(), args.mlp_dir.resolve())
    dataset = PlantDiseaseDataset("heldout")
    classes = sorted(dataset.class_to_idx, key=dataset.class_to_idx.get)
    manifest = PROJECT_ROOT / "data/manifests/split_v1.csv"
    with manifest.open(encoding="utf-8", newline="") as file:
        group_ids = {row["relative_path"]: row["group_id"] for row in csv.DictReader(file) if row["split"] == "heldout"}
    if len(group_ids) != len(dataset):
        raise ValueError("Duplicate or missing paths in heldout manifest")
    for _, _, config in selected.values():
        if (config["split_manifest"] != "data/manifests/split_v1.csv"
                or config["class_to_idx"] != dataset.class_to_idx):
            raise ValueError("Training configuration uses a different split or class mapping")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = args.output_dir / f"e1-heldout-{timestamp}"
    run_dir.mkdir(parents=True)
    write_json(run_dir / "class_to_idx.json", dataset.class_to_idx)
    summary = {"split": "heldout", "split_manifest": "data/manifests/split_v1.csv", "models": {}}
    print(f"Outputs: {run_dir}", flush=True)
    for model_id, (checkpoint, selection, _) in selected.items():
        print(f"Evaluating {model_id}", flush=True)
        directory = run_dir / model_id
        directory.mkdir()
        model = load_model(model_id, checkpoint, selection, len(classes), device)
        confusion = predict(model, loader, group_ids, classes, device, directory / "predictions.csv")
        del model
        result = save_confusion_matrix(confusion, classes, model_id, directory)
        with checkpoint.open("rb") as file:
            checkpoint_sha256 = file_digest(file, "sha256").hexdigest()
        result.update({
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": checkpoint_sha256,
            "validation_epoch": selection["epoch"],
            "val_accuracy": selection["val_accuracy"],
            "val_macro_f1": selection["val_macro_f1"],
        })
        write_json(directory / "metrics.json", result)
        summary["models"][model_id] = result
        write_json(run_dir / "summary.json", summary)
        print(f"{model_id}: accuracy={result['accuracy']:.4%}, macro-F1={result['macro_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
