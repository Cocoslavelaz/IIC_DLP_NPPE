"""Shared E1 training and validation metrics."""

import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader


def train_epoch(model, loader, optimizer, loss_fn, device, *, batch_scheduler=None, lr_history=None):
    model.train()
    loss_sum = torch.zeros((), device=device)
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        if lr_history is not None:
            lr_history.append(optimizer.param_groups[0]["lr"])
        loss = loss_fn(model(images), labels)
        loss.backward()
        optimizer.step()
        if batch_scheduler is not None:
            batch_scheduler.step()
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
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def add_training_arguments(parser, *, batch_size=32):
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=batch_size)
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


def build_optimizer(model, name, lr, weight_decay):
    kwargs = {"lr": lr, "weight_decay": weight_decay}
    if name == "SGD":
        return torch.optim.SGD(model.parameters(), momentum=0.9, **kwargs)
    optimizers = {"Adam": torch.optim.Adam, "AdamW": torch.optim.AdamW}
    return optimizers[name](model.parameters(), **kwargs)


def build_scheduler(optimizer, name, lr, batches_per_epoch):
    """Return a scheduler, its step interval, and its recorded settings."""
    if name == "Fixed LR":
        return None, None, {}
    if name == "Cyclical LR":
        settings = {
            "base_lr": lr / 3,
            "max_lr": lr * 10 / 3,
            "step_size_up": 2 * batches_per_epoch,
            "step_size_down": 2 * batches_per_epoch,
            "mode": "triangular",
            "cycle_momentum": False,
        }
        scheduler = torch.optim.lr_scheduler.CyclicLR(optimizer, **settings)
        return scheduler, "batch", settings
    if name == "Exponential Decay":
        settings = {"gamma": 0.95}
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, **settings)
        return scheduler, "epoch", settings
    raise ValueError(f"Unknown scheduler: {name}")


def fit_classifier(model_factory, train_data, val_data, args, device, run_dir, *,
                   model_metadata, lr, label_smoothing, weight_decay,
                   optimizer_name="AdamW", scheduler_name="Fixed LR"):
    run_dir.mkdir(parents=True)
    torch.manual_seed(args.seed)
    num_classes = len(train_data.class_to_idx)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = model_factory(num_classes).to(device)
    architecture = model_metadata["architecture_id"]
    optimizer = build_optimizer(model, optimizer_name, lr, weight_decay)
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
    scheduler, step_interval, scheduler_settings = build_scheduler(
        optimizer, scheduler_name, lr, len(train_loader)
    )

    parameters = sum(p.numel() for p in model.parameters())
    trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    write_json(run_dir / "config.json", {
        **vars(args),
        "output_dir": str(args.output_dir.resolve()),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch_version": torch.__version__,
        "split_manifest": train_data.split_manifest,
        "class_to_idx": train_data.class_to_idx,
        **model_metadata,
        "initialization": model_metadata.get("initialization", "random"),
        "optimizer": optimizer_name,
        "momentum": 0.9 if optimizer_name == "SGD" else None,
        "scheduler": scheduler_name,
        "scheduler_settings": scheduler_settings,
        "scheduler_step_interval": step_interval,
        "parameters": parameters,
        "trainable_parameters": trainable_parameters,
        "lr": lr,
        "label_smoothing": label_smoothing,
        "weight_decay": weight_decay,
    })

    best = None
    checkpoint = run_dir / "best.pt"
    started = perf_counter()
    with (run_dir / "history.jsonl").open("w", encoding="utf-8") as history:
        for epoch in range(1, args.epochs + 1):
            lr_history = []
            train_loss = train_epoch(
                model, train_loader, optimizer, train_loss_fn, device,
                batch_scheduler=scheduler if step_interval == "batch" else None,
                lr_history=lr_history,
            )
            metrics = {
                "epoch": epoch,
                "train_loss": train_loss,
                **evaluate(model, val_loader, loss_fn, device, num_classes),
                "lr_start": lr_history[0],
                "lr_end": lr_history[-1],
                "lr_min": min(lr_history),
                "lr_max": max(lr_history),
            }
            if step_interval == "epoch":
                scheduler.step()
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
        "optimizer": optimizer_name,
        "scheduler": scheduler_name,
        "scheduler_settings": scheduler_settings,
        "batch_size": args.batch_size,
        "weight_decay": weight_decay,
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
