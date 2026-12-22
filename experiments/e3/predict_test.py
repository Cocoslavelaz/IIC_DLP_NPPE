"""Generate a Kaggle submission from a validation-selected E3 model."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from experiments.e1.predict_test import SubmissionDataset, predict_probabilities, write_submission
from experiments.e1.training import resolve_device, write_json
from experiments.e3.evaluate_heldout import (
    MANIFEST, PROJECT_ROOT, load_model, read_json, selected_checkpoint, sha256,
)
from experiments.e3.random_search import MODEL_FACTORIES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(MODEL_FACTORIES), default="M6")
    parser.add_argument("--search-dir", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "runs")
    parser.add_argument("--submission-mapping", type=Path,
                        help="Optional official class-to-index JSON; default uses case-sensitive class order")
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("batch-size must be positive and num-workers must be nonnegative")
    device = resolve_device(parser, args)
    local_mapping = read_json(PROJECT_ROOT / "data/manifests/class_to_idx.json")
    num_classes = len(local_mapping)
    if sorted(local_mapping.values()) != list(range(num_classes)):
        raise ValueError("Invalid training class indices")
    if args.submission_mapping:
        submission_mapping = read_json(args.submission_mapping)
        mapping_source = str(args.submission_mapping.resolve())
    else:
        submission_mapping = {name: index for index, name in enumerate(sorted(local_mapping))}
        mapping_source = "case_sensitive_class_order"
    if (set(submission_mapping) != set(local_mapping)
            or sorted(submission_mapping.values()) != list(range(num_classes))):
        raise ValueError("Submission mapping must be a bijection over the training class names")

    model_id = args.model
    search_dir = args.search_dir or PROJECT_ROOT / "runs" / f"e3-{model_id.lower()}-v2-random-search-s42"
    checkpoint, selection, _ = selected_checkpoint(search_dir.resolve(), MANIFEST, local_mapping, model_id=model_id)
    model = load_model(checkpoint, selection, num_classes, device, model_id=model_id)
    dataset = SubmissionDataset(PROJECT_ROOT / "test", PROJECT_ROOT / "sample_submission.csv")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = args.output_dir / f"e3-{model_id.lower()}-kaggle-{timestamp}"
    run_dir.mkdir(parents=True)
    print(f"Predicting {len(dataset)} test images. Outputs: {run_dir}", flush=True)

    image_ids, probabilities = predict_probabilities(model, loader, device, num_classes)
    local_labels = probabilities.argmax(dim=1)
    local_classes = sorted(local_mapping, key=local_mapping.get)
    conversion = torch.tensor([submission_mapping[name] for name in local_classes], dtype=torch.long)
    submission_labels = conversion[local_labels]
    submission_file = f"submission_{model_id}.csv"
    local_file = f"submission_{model_id}_local_mapping.csv"
    probabilities_file = f"{model_id.lower()}_probabilities.npz"
    write_submission(image_ids, submission_labels, run_dir / submission_file)
    write_submission(image_ids, local_labels, run_dir / local_file)
    write_json(run_dir / "class_to_idx.json", local_mapping)
    write_json(run_dir / "submission_class_to_idx.json", submission_mapping)
    np.savez_compressed(run_dir / probabilities_file, image_ids=np.asarray(image_ids), **{model_id: probabilities.numpy()})
    write_json(run_dir / "summary.json", {
        "model": model_id, "samples": len(image_ids), "device": str(device),
        "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
        "validation_trial": selection["trial_id"], "validation_epoch": selection["epoch"],
        "val_accuracy": selection["val_accuracy"], "val_macro_f1": selection["val_macro_f1"],
        "submission_mapping_source": mapping_source,
        "submission": submission_file, "local_mapping_submission": local_file,
        "probabilities": probabilities_file, "probability_mapping": "class_to_idx.json",
        "changed_labels": int((local_labels != submission_labels).sum()),
    })
    print(f"Wrote {len(image_ids)} predictions to {submission_file}", flush=True)


if __name__ == "__main__":
    main()
