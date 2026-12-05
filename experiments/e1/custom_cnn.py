"""M1, a compact CNN trained from scratch for plant disease classification."""

from dataclasses import dataclass

from torch import Tensor, nn


@dataclass(frozen=True)
class CNNArchitecture:
    channels: tuple[int, ...] = (32, 64, 128, 256)
    first_kernel: int = 3
    pooling: str = "max"
    pool_after: tuple[int, ...] = (1, 2, 3)


ARCHITECTURES = {
    "A": CNNArchitecture(),
    "B": CNNArchitecture(channels=(32, 64, 128)),
    "C": CNNArchitecture(channels=(32, 64, 128, 256, 256)),
    "D": CNNArchitecture(first_kernel=5),
    "E": CNNArchitecture(pooling="avg"),
    "F": CNNArchitecture(pool_after=(2, 3)),
    "G": CNNArchitecture(channels=(16, 32, 64, 128)),
}


class CustomCNN(nn.Module):
    """Map batches of RGB leaf images to class logits."""

    def __init__(self, num_classes: int = 38, *, architecture: str = "A") -> None:
        super().__init__()
        spec = ARCHITECTURES[architecture]
        pool = nn.MaxPool2d if spec.pooling == "max" else nn.AvgPool2d
        layers: list[nn.Module] = []
        in_channels = 3
        for index, out_channels in enumerate(spec.channels, start=1):
            kernel = spec.first_kernel if index == 1 else 3
            layers.extend((
                nn.Conv2d(in_channels, out_channels, kernel, stride=2 if index == 1 else 1,
                          padding=kernel // 2, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ))
            if index in spec.pool_after:
                layers.append(pool(2, stride=2))
            in_channels = out_channels
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(1), nn.Linear(in_channels, num_classes)
        )

    def forward(self, images: Tensor) -> Tensor:
        return self.classifier(self.features(images))
