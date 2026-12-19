"""Train M3 from scratch on split_v1 and select by validation accuracy."""

import argparse
from datetime import datetime, timezone

import torchvision
from torchvision.models import resnet34

from experiments.e1.training import (
    add_training_arguments,
    fit_classifier,
    resolve_device,
    validate_training_arguments,
)
from src.dataset import PlantDiseaseDataset


def build_resnet34(num_classes):
    return resnet34(weights=None, num_classes=num_classes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_arguments(parser)
    parser.set_defaults(epochs=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    args = parser.parse_args()
    validate_training_arguments(parser, args)
    if not (0 < args.lr < float("inf") and 0 <= args.weight_decay < float("inf")):
        parser.error("lr must be positive and weight-decay must be nonnegative, both finite")

    device = resolve_device(parser, args)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = args.output_dir / f"e1-m3-s{args.seed}-{timestamp}"
    best = fit_classifier(
        build_resnet34,
        PlantDiseaseDataset("train"),
        PlantDiseaseDataset("val"),
        args,
        device,
        run_dir,
        model_metadata={
            "model_id": "M3",
            "architecture": "ResNet-34",
            "architecture_id": "resnet34",
            "torchvision_version": torchvision.__version__,
        },
        lr=args.lr,
        label_smoothing=0.0,
        weight_decay=args.weight_decay,
    )
    print(f"Best epoch: {best['epoch']} (val accuracy {best['val_accuracy']:.4f}, "
          f"macro-F1 {best['val_macro_f1']:.4f})")
    print(f"Results: {run_dir}")


if __name__ == "__main__":
    main()
