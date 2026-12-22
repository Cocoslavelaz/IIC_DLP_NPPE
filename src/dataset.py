"""Shared image dataset for the three labeled subsets in a split manifest."""

import csv
import json
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset


IMAGE_SIZE = (224, 224)
IMAGENET_MEAN = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32).view(3, 1, 1)
IMAGENET_STD = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32).view(3, 1, 1)
# Padding near the ImageNet mean becomes nearly zero after normalization.
PADDING_COLOR = (124, 116, 104)
SPLITS = ("train", "val", "heldout")


def preprocess_image(image: Image.Image, *, training: bool = False) -> torch.Tensor:
    """Return a normalized RGB tensor in CHW layout."""
    image = image.convert("RGB")
    if training:
        flip_horizontal, flip_vertical, rotate, angle_fraction = torch.rand(4).tolist()
        if flip_horizontal < 0.5:
            image = ImageOps.mirror(image)
        if flip_vertical < 0.5:
            image = ImageOps.flip(image)
        if rotate < 0.3:
            image = image.rotate(
                20 * angle_fraction - 10,
                resample=Image.Resampling.BILINEAR,
                expand=True,
                fillcolor=PADDING_COLOR,
            )
            image = ImageOps.pad(
                image, IMAGE_SIZE, method=Image.Resampling.BILINEAR, color=PADDING_COLOR
            )

    if image.size != IMAGE_SIZE:
        image = image.resize(IMAGE_SIZE, resample=Image.Resampling.BILINEAR)

    pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
    pixels = pixels.reshape(image.height, image.width, 3).permute(2, 0, 1)
    pixels = pixels.to(dtype=torch.float32, memory_format=torch.contiguous_format)
    return pixels.div_(255).sub_(IMAGENET_MEAN).div_(IMAGENET_STD)


class PlantDiseaseDataset(Dataset):
    """Load (image, class_idx) pairs for train, val, or heldout.

    By default paths are resolved from the project root, independent of the
    working directory. Pass project_root when the dataset lives elsewhere.
    """

    def __init__(self, split: str, project_root: str | Path | None = None, *,
                 split_manifest: str | Path = "data/manifests/split_v1.csv"):
        if split not in SPLITS:
            raise ValueError(f"Unknown split {split!r}. Choose from {SPLITS}.")

        self.split = split
        self.project_root = (
            Path(__file__).resolve().parents[1] if project_root is None else Path(project_root).resolve()
        )
        manifests = self.project_root / "data" / "manifests"
        manifest_path = (self.project_root / split_manifest).resolve()
        self.split_manifest = manifest_path.relative_to(self.project_root).as_posix()
        with (manifests / "class_to_idx.json").open(encoding="utf-8") as file:
            self.class_to_idx = json.load(file)

        self.samples: list[tuple[Path, int]] = []
        with manifest_path.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                if row["split"] != split:
                    continue
                relative_path = Path(row["relative_path"])
                class_idx = int(row["class_idx"])
                if self.class_to_idx.get(relative_path.parent.name) != class_idx:
                    raise ValueError(f"Class mapping disagrees with {self.split_manifest} for {relative_path}")
                self.samples.append((self.project_root / relative_path, class_idx))

        if not self.samples:
            raise ValueError(f"{self.split_manifest} contains no samples for {split!r}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, class_idx = self.samples[index]
        with Image.open(path) as image:
            pixels = preprocess_image(image, training=self.split == "train")
        return pixels, class_idx
