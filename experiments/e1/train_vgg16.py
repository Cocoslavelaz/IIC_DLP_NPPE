"""Train M2 from scratch on split_v1 and select by validation accuracy."""

import argparse
from datetime import datetime, timezone

import torchvision

from experiments.e1.training import (
    add_training_arguments,
    fit_classifier,
    resolve_device,
    validate_training_arguments,
)
from experiments.e1.vgg16 import build_vgg16
from src.dataset import PlantDiseaseDataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_arguments(parser, batch_size=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    args = parser.parse_args()
    validate_training_arguments(parser, args)
    if not (0 < args.lr < float("inf") and 0 <= args.weight_decay < float("inf")):
        parser.error("lr must be positive and weight-decay must be nonnegative, both finite")
    if not 0 <= args.label_smoothing <= 1:
        parser.error("label-smoothing must be between 0 and 1")

    device = resolve_device(parser, args)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = args.output_dir / f"e1-m2-s{args.seed}-{timestamp}"
    best = fit_classifier(
        build_vgg16,
        PlantDiseaseDataset("train"),
        PlantDiseaseDataset("val"),
        args,
        device,
        run_dir,
        model_metadata={
            "model_id": "M2",
            "architecture": "VGG-16",
            "architecture_id": "vgg16",
            "torchvision_version": torchvision.__version__,
        },
        lr=args.lr,
        label_smoothing=args.label_smoothing,
        weight_decay=args.weight_decay,
    )
    print(f"Best epoch: {best['epoch']} (val accuracy {best['val_accuracy']:.4f}, "
          f"macro-F1 {best['val_macro_f1']:.4f})")
    print(f"Results: {run_dir}")


if __name__ == "__main__":
    main()
