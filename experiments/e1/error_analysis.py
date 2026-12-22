"""Analyze saved heldout errors and explain the same images with each E1 model."""

import argparse
import csv
from collections import Counter
from hashlib import file_digest
from itertools import combinations
from pathlib import Path
from textwrap import fill

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image

from experiments.e1.evaluate_heldout import (
    DEFAULT_MLP, DEFAULT_SEARCH, PROJECT_ROOT, load_model, read_json, selected_checkpoints,
)
from experiments.e1.training import resolve_device, write_json
from src.dataset import IMAGENET_MEAN, IMAGENET_STD, preprocess_image


MODELS = ("M1", "M2", "M3", "MLP")
DEFAULT_HELDOUT = PROJECT_ROOT / "runs/e1-heldout-20261219T114229303093Z"
PATCH_SIZE = 32
PATCH_STRIDE = 16


def read_predictions(heldout_dir):
    predictions = {}
    for model_id in MODELS:
        with (heldout_dir / model_id / "predictions.csv").open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        predictions[model_id] = {row["relative_path"]: row for row in rows}
        if len(predictions[model_id]) != len(rows):
            raise ValueError(f"Duplicate prediction paths for {model_id}")
    reference = predictions["M1"]
    for model_id, rows in predictions.items():
        if rows.keys() != reference.keys() or any(
            (row["true_class_idx"], row["group_id"]) != (reference[path]["true_class_idx"], reference[path]["group_id"])
            for path, row in rows.items()
        ):
            raise ValueError(f"Prediction labels or paths disagree for {model_id}")
    return predictions


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def analyze_errors(predictions, classes, output_dir):
    reference = predictions["M1"]
    support = Counter(row["true_class_idx"] for row in reference.values())
    error_sets = {model: {path for path, row in rows.items() if row["correct"] == "0"}
                  for model, rows in predictions.items()}
    class_rows, pair_rows = [], []
    for model, errors in error_sets.items():
        pairs = Counter((int(reference[path]["true_class_idx"]), int(predictions[model][path]["pred_class_idx"]))
                        for path in errors)
        by_true = Counter()
        for (true_idx, pred_idx), count in sorted(pairs.items(), key=lambda item: (-item[1], item[0])):
            by_true[true_idx] += count
            pair_rows.append({"model": model, "true_class_idx": true_idx, "true_class": classes[true_idx],
                              "pred_class_idx": pred_idx, "pred_class": classes[pred_idx], "count": count})
        for index in sorted(range(len(classes)), key=lambda i: (-by_true[i], i)):
            count = support[str(index)]
            class_rows.append({"model": model, "class_idx": index, "class": classes[index],
                               "support": count, "errors": by_true[index],
                               "error_rate": by_true[index] / count if count else None})

    write_csv(output_dir / "per_class_errors.csv", class_rows,
              ("model", "class_idx", "class", "support", "errors", "error_rate"))
    write_csv(output_dir / "confusion_pairs.csv", pair_rows,
              ("model", "true_class_idx", "true_class", "pred_class_idx", "pred_class", "count"))

    overlap = [{"model_a": a, "model_b": b, "both_wrong": len(error_sets[a] & error_sets[b])}
               for a, b in combinations(MODELS, 2)]
    write_csv(output_dir / "pairwise_overlap.csv", overlap, ("model_a", "model_b", "both_wrong"))

    def shared_row(path):
        ref = reference[path]
        wrong = [model for model in MODELS if path in error_sets[model]]
        row = {"relative_path": path, "group_id": ref["group_id"], "true_class_idx": int(ref["true_class_idx"]),
               "true_class": ref["true_class"], "num_wrong": len(wrong), "wrong_models": ";".join(wrong)}
        for model in MODELS:
            row[f"{model}_prediction"] = predictions[model][path]["pred_class"]
            row[f"{model}_confidence"] = float(predictions[model][path]["pred_confidence"])
        return row

    shared = [shared_row(path) for path in reference if sum(path in errors for errors in error_sets.values()) >= 2]
    shared.sort(key=lambda row: (-row["num_wrong"], row["relative_path"]))
    shared_fields = ["relative_path", "group_id", "true_class_idx", "true_class", "num_wrong", "wrong_models"]
    shared_fields += [field for model in MODELS for field in (f"{model}_prediction", f"{model}_confidence")]
    write_csv(output_dir / "shared_errors.csv", shared, shared_fields)

    cnn_wrong = sorted(set.intersection(*(error_sets[model] for model in MODELS[:3])))
    all_wrong = set.intersection(*error_sets.values())
    cases = []
    for path in cnn_wrong:
        target = Counter(int(predictions[model][path]["pred_class_idx"]) for model in MODELS[:3]).most_common(1)[0][0]
        cases.append({**shared_row(path), "kind": "all_four_wrong" if path in all_wrong else "three_cnn_wrong",
                      "target_class_idx": target})
    if cnn_wrong:
        # Pick a correct control from the most frequent shared-error class at median confidence.
        common_class = Counter(reference[path]["true_class_idx"] for path in cnn_wrong).most_common(1)[0][0]
        groups = {reference[path]["group_id"] for path in cnn_wrong}
        controls = [path for path, row in reference.items() if row["true_class_idx"] == common_class
                    and row["group_id"] not in groups and all(path not in e for e in error_sets.values())]
        controls.sort(key=lambda path: (sum(float(predictions[m][path]["pred_confidence"]) for m in MODELS), path))
        if controls:
            path = controls[len(controls) // 2]
            cases.append({**shared_row(path), "kind": "correct_control", "target_class_idx": int(common_class)})
    summary = {
        "samples": len(reference), "errors": {model: len(paths) for model, paths in error_sets.items()},
        "shared_two_or_more": len(shared), "all_cnn_wrong": len(cnn_wrong), "all_four_wrong": len(all_wrong),
        "all_four_correct": len(reference) - len(set.union(*error_sets.values())), "pairwise_overlap": overlap,
        "top_true_classes": {model: [row for row in class_rows if row["model"] == model][:5] for model in MODELS},
        "top_confusion_pairs": {model: [row for row in pair_rows if row["model"] == model][:5] for model in MODELS},
    }
    for index, case in enumerate(cases, start=1):
        case["case_id"] = f"case-{index:02d}"
    write_csv(output_dir / "case_index.csv", cases, ["case_id", "kind", "target_class_idx", *shared_fields])
    write_json(output_dir / "summary.json", summary)
    return cases, summary


def target_layer(model_id, model):
    # Last spatial feature maps before the final pooling operation.
    if model_id == "M1":
        return model.features[-1]
    if model_id == "M2":
        return model.features[-2]
    return model.layer4[-1]


def grad_cam(model, layer, image, targets):
    activation = []
    hook = layer.register_forward_hook(lambda _module, _inputs, output: activation.append(output))
    try:
        logits = model(image.unsqueeze(0).requires_grad_(True))
        feature = activation[0]
        maps = {}
        for index, target in enumerate(targets):
            gradient, = torch.autograd.grad(logits[0, target], feature, retain_graph=index < len(targets) - 1)
            weights = gradient.mean(dim=(2, 3), keepdim=True)
            cam = (weights * feature).sum(dim=1, keepdim=True).relu()
            resized = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)
            maps[target] = resized[0, 0].detach().cpu().numpy()
        return maps, logits.detach().softmax(dim=1)[0].cpu().numpy()
    finally:
        hook.remove()


@torch.inference_mode()
def occlusion_sensitivity(model, image, targets):
    base = model(image.unsqueeze(0))[0]
    height, width = image.shape[-2:]
    positions = [(y, x) for y in range(0, height - PATCH_SIZE + 1, PATCH_STRIDE)
                 for x in range(0, width - PATCH_SIZE + 1, PATCH_STRIDE)]
    totals = np.zeros((len(targets), height, width), dtype=np.float32)
    coverage = np.zeros((height, width), dtype=np.float32)
    for start in range(0, len(positions), 32):
        batch_positions = positions[start:start + 32]
        masked = image.unsqueeze(0).repeat(len(batch_positions), 1, 1, 1)
        for index, (y, x) in enumerate(batch_positions):
            # Zero in normalized coordinates corresponds to the ImageNet mean color.
            masked[index, :, y:y + PATCH_SIZE, x:x + PATCH_SIZE] = 0
        drops = (base[targets] - model(masked)[:, targets]).cpu().numpy()
        for (y, x), drop in zip(batch_positions, drops, strict=True):
            totals[:, y:y + PATCH_SIZE, x:x + PATCH_SIZE] += drop[:, None, None]
            coverage[y:y + PATCH_SIZE, x:x + PATCH_SIZE] += 1
    maps = {target: totals[index] / coverage for index, target in enumerate(targets)}
    return maps, base.softmax(dim=0).cpu().numpy()


def positive_normalize(array):
    positive = np.maximum(array, 0)
    maximum = positive.max()
    return positive / maximum if maximum > 0 else positive


def short_name(name):
    return name.replace("Corn_maize_", "Corn ").replace("Tomato_Tomato_", "Tomato ").replace("_", " ").strip()


def make_case_figure(case, image, maps, predictions, classes, directory):
    targets = list(dict.fromkeys([case["target_class_idx"], case["true_class_idx"]]))
    figure, axes = plt.subplots(len(targets), 5, figsize=(15, 4.2 * len(targets) + 0.8),
                               layout="constrained", squeeze=False)
    figure.suptitle(f"{case['case_id']} | {case['kind'].replace('_', ' ')} | "
                    f"True: {short_name(case['true_class'])}", fontsize=14, fontweight="bold")
    for row, target in enumerate(targets):
        axes[row, 0].imshow(image)
        axes[row, 0].set_title(fill(f"Target: {short_name(classes[target])}", 27), fontsize=10, fontweight="bold")
        for column, model in enumerate(MODELS, start=1):
            ax = axes[row, column]
            ax.imshow(image)
            explanation = positive_normalize(maps[model][target])
            ax.imshow(explanation, cmap="inferno", vmin=0, vmax=1, alpha=0.62 * explanation)
            prediction = predictions[model][case["relative_path"]]
            method = "Occlusion" if model == "MLP" else "Grad-CAM"
            suffix = "\nNo positive response" if explanation.max() == 0 else ""
            ax.set_title(f"{model} | {method}\n{fill(short_name(prediction['pred_class']), 26)}\n"
                         f"Pred. confidence {float(prediction['pred_confidence']):.1%}\n"
                         f"Target probability {float(prediction[f'prob_{target}']):.1%}{suffix}", fontsize=9)
        for ax in axes[row]:
            ax.axis("off")
    figure.savefig(directory / f"{case['case_id']}.png", dpi=155)
    plt.close(figure)


def explain_cases(cases, predictions, classes, args, device, output_dir):
    selected = selected_checkpoints(args.search_dir.resolve(), args.mlp_dir.resolve())
    evaluation = read_json(args.heldout_dir / "summary.json")
    images = {}
    for case in cases:
        with Image.open(PROJECT_ROOT / case["relative_path"]) as raw:
            images[case["case_id"]] = preprocess_image(raw, training=False)
    results = {case["case_id"]: {} for case in cases}
    rechecks = []
    for model_id, (checkpoint, selection, _) in selected.items():
        with checkpoint.open("rb") as file:
            if file_digest(file, "sha256").hexdigest() != evaluation["models"][model_id]["checkpoint_sha256"]:
                raise ValueError(f"Different checkpoint from formal heldout evaluation: {model_id}")
        model = load_model(model_id, checkpoint, selection, len(classes), device).requires_grad_(False)
        for case in cases:
            targets = list(dict.fromkeys([case["target_class_idx"], case["true_class_idx"]]))
            # Explain the MLP's own prediction as well if it differs from the common targets.
            row = predictions[model_id][case["relative_path"]]
            if model_id == "MLP" and int(row["pred_class_idx"]) not in targets:
                targets.append(int(row["pred_class_idx"]))
            image = images[case["case_id"]].to(device)
            if model_id == "MLP":
                maps, probabilities = occlusion_sensitivity(model, image, targets)
            else:
                maps, probabilities = grad_cam(model, target_layer(model_id, model), image, targets)
            saved_probabilities = np.array([float(row[f"prob_{index}"]) for index in range(len(classes))])
            max_difference = float(np.abs(probabilities - saved_probabilities).max())
            # Singleton inference can use a different CUDA kernel from batch-32 evaluation.
            if int(probabilities.argmax()) != int(row["pred_class_idx"]) or max_difference > 0.002:
                raise ValueError(f"Reproduced prediction differs from saved heldout output: {model_id}, {case['case_id']}")
            rechecks.append({"case_id": case["case_id"], "model": model_id,
                             "pred_class_idx": int(probabilities.argmax()), "max_abs_probability_difference": max_difference})
            if not all(np.isfinite(values).all() for values in maps.values()):
                raise ValueError("Non-finite attribution map")
            results[case["case_id"]][model_id] = maps
        del model
        print(f"Explained {len(cases)} cases for {model_id}", flush=True)
    write_csv(output_dir / "prediction_recheck.csv", rechecks,
              ("case_id", "model", "pred_class_idx", "max_abs_probability_difference"))
    for case in cases:
        case_id = case["case_id"]
        image = (images[case_id] * IMAGENET_STD + IMAGENET_MEAN).permute(1, 2, 0).clamp(0, 1).numpy()
        maps = results[case_id]
        np.savez_compressed(output_dir / f"{case_id}_maps.npz",
                            **{f"{model}_class_{target}": values for model, targets in maps.items() for target, values in targets.items()})
        make_case_figure(case, image, maps, predictions, classes, output_dir)
        # A distinct MLP decision requires its own attribution target.
        extra = set(maps["MLP"]) - {case["target_class_idx"], case["true_class_idx"]}
        for target in extra:
            normalized = positive_normalize(maps["MLP"][target])
            figure, ax = plt.subplots(figsize=(6, 6), layout="constrained")
            ax.imshow(image)
            ax.imshow(normalized, cmap="inferno", vmin=0, vmax=1, alpha=0.62 * normalized)
            ax.set_title(fill(f"{case_id} | MLP occlusion | predicted: {short_name(classes[target])}", 40))
            ax.axis("off")
            figure.savefig(output_dir / f"{case_id}_mlp_prediction.png", dpi=150)
            plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heldout-dir", type=Path, default=DEFAULT_HELDOUT)
    parser.add_argument("--search-dir", type=Path, default=DEFAULT_SEARCH)
    parser.add_argument("--mlp-dir", type=Path, default=DEFAULT_MLP)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    device = resolve_device(parser, args)
    predictions = read_predictions(args.heldout_dir)
    classes = sorted(read_json(args.heldout_dir / "class_to_idx.json").items(), key=lambda item: item[1])
    classes = [name for name, _ in classes]
    output = args.output_dir or args.heldout_dir / "error_analysis"
    output.mkdir(parents=True, exist_ok=True)
    cases, summary = analyze_errors(predictions, classes, output)
    explain_cases(cases, predictions, classes, args, device, output)
    print(f"Analyzed {summary['samples']} images and explained {len(cases)} cases. Outputs: {output}", flush=True)


if __name__ == "__main__":
    main()
