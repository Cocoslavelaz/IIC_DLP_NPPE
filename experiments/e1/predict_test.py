"""Generate Kaggle submissions and an optional soft-voting ensemble for E1 CNNs."""

import argparse
import csv
from datetime import datetime, timezone
from hashlib import file_digest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from experiments.e1.evaluate_heldout import (
    DEFAULT_SEARCH, PROJECT_ROOT, load_model, read_json, selected_checkpoints,
)
from experiments.e1.training import resolve_device, write_json
from src.dataset import preprocess_image


class SubmissionDataset(Dataset):
    """Read test images in the exact order of sample_submission.csv."""

    def __init__(self, test_dir, sample_path):
        with sample_path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames != ["Image_ID", "Label"]:
                raise ValueError("Unexpected sample submission columns")
            image_ids = [row["Image_ID"] for row in reader]

        images = {}
        for path in test_dir.iterdir():
            if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg", ".png"):
                if path.stem in images:
                    raise ValueError(f"Duplicate test image ID: {path.stem}")
                images[path.stem] = path

        if not image_ids or len(image_ids) != len(set(image_ids)):
            raise ValueError("Empty template or duplicate Image_ID values")
        missing = set(image_ids) - images.keys()
        extra = images.keys() - set(image_ids)
        if missing or extra:
            raise ValueError(f"Template/test ID mismatch: {len(missing)} missing, {len(extra)} extra")
        self.samples = [(image_id, images[image_id]) for image_id in image_ids]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_id, path = self.samples[index]
        with Image.open(path) as image:
            return preprocess_image(image, training=False), image_id


@torch.inference_mode()
def predict_probabilities(model, loader, device, num_classes):
    ids = []
    batches = []
    for images, image_ids in loader:
        logits = model(images.to(device))
        if logits.shape != (len(image_ids), num_classes) or not torch.isfinite(logits).all():
            raise ValueError("Invalid test prediction logits")
        ids.extend(image_ids)
        batches.append(logits.softmax(dim=1).cpu())

    if ids != [image_id for image_id, _ in loader.dataset.samples]:
        raise ValueError("Submission IDs are missing or out of order")
    return ids, torch.cat(batches)


def write_submission(image_ids, labels, output):
    temporary = output.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Image_ID", "Label"])
        writer.writerows(zip(image_ids, labels.tolist(), strict=True))
    temporary.replace(output)


def verify_previous_submission(path, image_ids, labels):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["Image_ID", "Label"]:
            raise ValueError(f"Unexpected columns in {path}")
        previous = [(row["Image_ID"], int(row["Label"])) for row in reader]
    if previous != list(zip(image_ids, labels.tolist(), strict=True)):
        raise ValueError(f"Reproduced predictions disagree with {path}")


def save_soft_voting(run_dir, summary, image_ids, model_probabilities):
    mean_probabilities = torch.stack(list(model_probabilities.values())).mean(dim=0)
    labels = mean_probabilities.argmax(dim=1)
    output = run_dir / "submission_ensemble_soft_voting.csv"
    write_submission(image_ids, labels, output)

    probabilities_path = run_dir / "soft_voting_probabilities.npz"
    temporary = probabilities_path.with_suffix(".npz.tmp")
    with temporary.open("wb") as file:
        np.savez_compressed(file, image_ids=np.asarray(image_ids),
                            ensemble=mean_probabilities.numpy(),
                            **{model: values.numpy() for model, values in model_probabilities.items()})
    temporary.replace(probabilities_path)
    summary["ensemble"] = {
        "method": "equal_weight_mean_softmax",
        "weights": {model: 1 / len(model_probabilities) for model in model_probabilities},
        "submission": output.name,
        "probabilities": probabilities_path.name,
        "samples": len(image_ids),
    }
    write_json(run_dir / "summary.json", summary)
    print(f"Soft voting: wrote {len(image_ids)} predictions to {output.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search-dir", type=Path, default=DEFAULT_SEARCH)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "runs")
    parser.add_argument("--ensemble-from-run", type=Path,
                        help="Add a soft-voting submission to an existing Kaggle run")
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("batch-size must be positive and num-workers must be nonnegative")

    device = resolve_device(parser, args)
    class_to_idx = read_json(PROJECT_ROOT / "data/manifests/class_to_idx.json")
    if sorted(class_to_idx.values()) != list(range(len(class_to_idx))):
        raise ValueError("Class indices must be consecutive, starting at zero")
    selected = selected_checkpoints(args.search_dir.resolve())
    for _, _, config in selected.values():
        if config["class_to_idx"] != class_to_idx:
            raise ValueError("Training configuration uses a different class mapping")

    dataset = SubmissionDataset(PROJECT_ROOT / "test", PROJECT_ROOT / "sample_submission.csv")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    if args.ensemble_from_run:
        run_dir = args.ensemble_from_run.resolve()
        summary = read_json(run_dir / "summary.json")
        if (summary["samples"] != len(dataset) or set(summary["models"]) != set(selected)
                or read_json(run_dir / "class_to_idx.json") != class_to_idx):
            raise ValueError("Existing run uses different test data, models, or class mapping")
    else:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        run_dir = args.output_dir / f"e1-kaggle-{timestamp}"
        run_dir.mkdir(parents=True)
        summary = {"samples": len(dataset), "device": str(device), "models": {}}
        write_json(run_dir / "class_to_idx.json", class_to_idx)
    print(f"Predicting {len(dataset)} test images. Outputs: {run_dir}", flush=True)

    model_probabilities = {}
    for model_id, (checkpoint, selection, _) in selected.items():
        output = run_dir / f"submission_{model_id}.csv"
        with checkpoint.open("rb") as file:
            checkpoint_sha256 = file_digest(file, "sha256").hexdigest()
        if args.ensemble_from_run:
            previous = summary["models"][model_id]
            if previous["checkpoint_sha256"] != checkpoint_sha256:
                raise ValueError(f"Checkpoint has changed for {model_id}")

        model = load_model(model_id, checkpoint, selection, len(class_to_idx), device)
        image_ids, probabilities = predict_probabilities(model, loader, device, len(class_to_idx))
        del model
        labels = probabilities.argmax(dim=1)
        if args.ensemble_from_run:
            verify_previous_submission(run_dir / previous["submission"], image_ids, labels)
            model_probabilities[model_id] = probabilities
            print(f"{model_id}: verified {len(image_ids)} predictions and collected probabilities", flush=True)
            continue

        write_submission(image_ids, labels, output)
        count = len(image_ids)
        summary["models"][model_id] = {
            "submission": output.name,
            "samples": count,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": checkpoint_sha256,
            "validation_epoch": selection["epoch"],
            "val_accuracy": selection["val_accuracy"],
            "val_macro_f1": selection["val_macro_f1"],
        }
        write_json(run_dir / "summary.json", summary)
        print(f"{model_id}: wrote {count} predictions to {output.name}", flush=True)

    if args.ensemble_from_run:
        save_soft_voting(run_dir, summary, image_ids, model_probabilities)


if __name__ == "__main__":
    main()
