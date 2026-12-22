"""Run the ten frozen E1 hyperparameter sets on an ImageNet-pretrained E3 model."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from experiments.e1.random_search import PROJECT_ROOT, SEED, run_search, search_plan
from experiments.e1.training import resolve_device
from experiments.e3.convnext_tiny import IMAGENET_WEIGHTS as CONVNEXT_WEIGHTS, build_convnext_tiny
from experiments.e3.resnet34 import IMAGENET_WEIGHTS as RESNET_WEIGHTS, build_resnet34
from experiments.e3.vgg16 import IMAGENET_WEIGHTS as VGG_WEIGHTS, build_vgg16


DEFAULT_MANIFEST = Path("data/manifests/split_v2.csv")
MODEL_FACTORIES = {"M4": build_resnet34, "M5": build_vgg16, "M6": build_convnext_tiny}
MODEL_METADATA = {
    "M4": {
        "architecture": "ResNet-34",
        "architecture_id": "resnet34",
        "initialization": "imagenet_pretrained",
        "pretrained_weights": f"ResNet34_Weights.{RESNET_WEIGHTS.name}",
        "fine_tuning": "all_layers",
        "classifier_initialization": "random",
    },
    "M5": {
        "architecture": "VGG-16",
        "architecture_id": "vgg16",
        "initialization": "imagenet_pretrained",
        "pretrained_weights": f"VGG16_Weights.{VGG_WEIGHTS.name}",
        "fine_tuning": "all_layers",
        "classifier_initialization": "random",
    },
    "M6": {
        "architecture": "ConvNeXt-Tiny",
        "architecture_id": "convnext_tiny",
        "initialization": "imagenet_pretrained",
        "pretrained_weights": f"ConvNeXt_Tiny_Weights.{CONVNEXT_WEIGHTS.name}",
        "fine_tuning": "all_layers",
        "classifier_initialization": "random",
    }
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without loading data or weights")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--model", choices=tuple(MODEL_FACTORIES), default="M6")
    parser.add_argument("--run-dir", type=Path, help="Output directory or existing search to resume")
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()
    if args.num_workers < 0:
        parser.error("num-workers must be nonnegative")
    args.models = [args.model]
    args.split_manifest = (PROJECT_ROOT / args.split_manifest).resolve().relative_to(PROJECT_ROOT).as_posix()
    if args.dry_run:
        print(json.dumps(search_plan(args.models, args.split_manifest, model_metadata=MODEL_METADATA), indent=2))
        return

    device = resolve_device(parser, args)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = args.run_dir or PROJECT_ROOT / "runs" / f"e3-{args.model.lower()}-random-search-s{SEED}-{timestamp}"
    run_dir = run_dir.resolve()
    print(f"Search output: {run_dir}", flush=True)
    winners = run_search(args, device, run_dir, model_factories=MODEL_FACTORIES, model_metadata=MODEL_METADATA)
    best = winners[args.model]
    print(f"{args.model}: {best['trial_id']} / epoch {best['epoch']} / "
          f"val accuracy={best['val_accuracy']:.4f} / macro-F1={best['val_macro_f1']:.4f}")


if __name__ == "__main__":
    main()
