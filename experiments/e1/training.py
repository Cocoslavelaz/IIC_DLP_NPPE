"""Shared E1 training and validation metrics."""

import json

import torch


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
