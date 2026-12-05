"""Train M1 on split_v1 and select a checkpoint by validation accuracy."""

import argparse
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader

from experiments.e1.custom_cnn import ARCHITECTURES, CustomCNN
from experiments.e1.training import evaluate, train_epoch, write_json
from src.dataset import PlantDiseaseDataset


def add_training_arguments(parser):
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[2] / "runs")


def validate_training_arguments(parser, args):
    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0:
        parser.error("epochs and batch-size must be positive, and num-workers must be nonnegative")


def resolve_device(parser, args):
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    return torch.device(device_name)


def train_trial(train_data, val_data, args, device, run_dir, *, architecture, lr,
                label_smoothing, weight_decay):
    run_dir.mkdir(parents=True)
    torch.manual_seed(args.seed)
    num_classes = len(train_data.class_to_idx)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = CustomCNN(num_classes, architecture=architecture).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    train_loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    loss_fn = nn.CrossEntropyLoss()

    # Keep augmentation and shuffle RNG starting points independent of architecture.
    torch.manual_seed(args.seed)
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(
        val_data, batch_size=args.batch_size, num_workers=args.num_workers,
        generator=torch.Generator().manual_seed(args.seed),
    )

    parameters = sum(p.numel() for p in model.parameters())
    write_json(run_dir / "config.json", {
        **vars(args),
        "output_dir": str(args.output_dir.resolve()),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch_version": torch.__version__,
        "split_manifest": "data/manifests/split_v1.csv",
        "class_to_idx": train_data.class_to_idx,
        "model_id": "M1",
        "architecture": "CustomCNN",
        "architecture_id": architecture,
        "architecture_spec": asdict(ARCHITECTURES[architecture]),
        "initialization": "random",
        "optimizer": "AdamW",
        "parameters": parameters,
        "lr": lr,
        "label_smoothing": label_smoothing,
        "weight_decay": weight_decay,
    })

    best = None
    checkpoint = run_dir / "best.pt"
    started = perf_counter()
    with (run_dir / "history.jsonl").open("w", encoding="utf-8") as history:
        for epoch in range(1, args.epochs + 1):
            metrics = {
                "epoch": epoch,
                "train_loss": train_epoch(model, train_loader, optimizer, train_loss_fn, device),
                **evaluate(model, val_loader, loss_fn, device, num_classes),
            }
            line = json.dumps(metrics)
            print(f"{run_dir.name} {line}", flush=True)
            history.write(line + "\n")
            history.flush()
            if best is None or metrics["val_accuracy"] > best["val_accuracy"]:
                best = metrics
                temporary_checkpoint = checkpoint.with_suffix(".tmp")
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "num_classes": num_classes,
                    "architecture_id": architecture,
                    "metrics": best,
                }, temporary_checkpoint)
                temporary_checkpoint.replace(checkpoint)

    result = {
        "checkpoint": checkpoint.name,
        "architecture_id": architecture,
        "lr": lr,
        "label_smoothing": label_smoothing,
        "parameters": parameters,
        "elapsed_seconds": perf_counter() - started,
        "peak_gpu_allocated_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
        **best,
    }
    write_json(run_dir / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_training_arguments(parser)
    parser.add_argument("--architecture", choices=ARCHITECTURES, default="A")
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
    run_dir = args.output_dir / f"e1-m1-s{args.seed}-{timestamp}"
    best = train_trial(
        PlantDiseaseDataset("train"), PlantDiseaseDataset("val"), args, device, run_dir,
        architecture=args.architecture, lr=args.lr, label_smoothing=args.label_smoothing,
        weight_decay=args.weight_decay,
    )
    print(f"Best epoch: {best['epoch']} (val accuracy {best['val_accuracy']:.4f}, "
          f"macro-F1 {best['val_macro_f1']:.4f})")
    print(f"Results: {run_dir}")


if __name__ == "__main__":
    main()
