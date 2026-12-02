"""Train one E1 MLP or compare all four architectures on validation accuracy."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from experiments.e1.mlp import PlantDiseaseMLP
from src.dataset import PlantDiseaseDataset


ARCHITECTURES = {
    "64": (64,),
    "128": (128,),
    "64-32": (64, 32),
    "128-64": (128, 64),
}
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def train_epoch(model, loader, optimizer, loss_fn, device):
    model.train()
    loss_sum = torch.zeros((), device=device)
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(images), labels)
        loss.backward()
        optimizer.step()
        loss_sum += loss.detach() * labels.numel()
    return loss_sum.item() / len(loader.dataset)


@torch.inference_mode()
def evaluate(model, loader, loss_fn, device, num_classes):
    model.eval()
    loss_sum = torch.zeros((), device=device)
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.long)
    for images, labels in loader:
        logits = model(images.to(device))
        loss_sum += loss_fn(logits, labels.to(device)) * labels.numel()
        predicted = logits.argmax(dim=1).cpu()
        indices = labels * num_classes + predicted
        confusion += torch.bincount(indices, minlength=num_classes**2).reshape_as(confusion)

    true_positives = confusion.diag()
    # F1 = 2 TP / (number of true examples + number of predicted examples).
    class_totals = confusion.sum(dim=1) + confusion.sum(dim=0)
    return {
        "val_loss": loss_sum.item() / len(loader.dataset),
        "val_accuracy": true_positives.sum().item() / len(loader.dataset),
        "val_macro_f1": (2 * true_positives / class_totals.clamp_min(1)).mean().item(),
    }


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def train_trial(name, widths, train_data, val_data, args, device, run_dir):
    trial_dir = run_dir / name
    trial_dir.mkdir()
    torch.manual_seed(args.seed)
    num_classes = len(train_data.class_to_idx)
    model = PlantDiseaseMLP(widths, activation="relu", num_classes=num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    # Keep the shuffle and augmentation RNG starting points independent of model size.
    torch.manual_seed(args.seed)
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(
        val_data,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        generator=torch.Generator().manual_seed(args.seed),
    )

    best = None
    checkpoint = trial_dir / "best.pt"
    with (trial_dir / "history.jsonl").open("w", encoding="utf-8") as history:
        for epoch in range(1, args.epochs + 1):
            train_loss = train_epoch(model, train_loader, optimizer, loss_fn, device)
            metrics = {
                "epoch": epoch,
                "train_loss": train_loss,
                **evaluate(model, val_loader, loss_fn, device, num_classes),
            }
            print(f"{name} {json.dumps(metrics)}", flush=True)
            history.write(json.dumps(metrics) + "\n")
            history.flush()
            if best is None or metrics["val_accuracy"] > best["val_accuracy"]:
                best = metrics
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "hidden_sizes": widths,
                        "activation": "relu",
                        "num_classes": num_classes,
                        "metrics": best,
                    },
                    checkpoint,
                )

    return {
        "architecture": name,
        "hidden_sizes": widths,
        "checkpoint": checkpoint.relative_to(run_dir).as_posix(),
        **best,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=ARCHITECTURES, help="Run only this architecture")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "runs")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0:
        parser.error("epochs and batch-size must be positive, and num-workers must be nonnegative")
    if not (0 < args.lr < float("inf") and 0 <= args.weight_decay < float("inf")):
        parser.error("lr must be positive and weight-decay must be nonnegative, both finite")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    train_data = PlantDiseaseDataset("train")
    val_data = PlantDiseaseDataset("val")
    names = [args.architecture] if args.architecture else list(ARCHITECTURES)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = args.output_dir / f"e1-mlp-s{args.seed}-{timestamp}"
    run_dir.mkdir(parents=True)
    write_json(
        run_dir / "config.json",
        {
            **vars(args),
            "output_dir": str(args.output_dir.resolve()),
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "torch_version": torch.__version__,
            "split_manifest": "data/manifests/split_v1.csv",
            "class_to_idx": train_data.class_to_idx,
            "activation": "relu",
            "optimizer": "AdamW",
            "architectures": {name: ARCHITECTURES[name] for name in names},
        },
    )

    trials = []
    for name in names:
        trials.append(train_trial(name, ARCHITECTURES[name], train_data, val_data, args, device, run_dir))
    # max() preserves architecture order on a tie. Each trial keeps its earliest best epoch.
    winner = max(trials, key=lambda trial: trial["val_accuracy"])
    write_json(run_dir / "summary.json", {"best_trial": winner, "trials": trials})
    print(f"Best architecture: {winner['architecture']} (val accuracy {winner['val_accuracy']:.4f})")
    print(f"Results: {run_dir}")


if __name__ == "__main__":
    main()
