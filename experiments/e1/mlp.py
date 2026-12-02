"""Configurable E1 MLP for images from the shared PlantDiseaseDataset."""

from collections.abc import Sequence
from math import prod

from torch import Tensor, nn

from src.dataset import IMAGE_SIZE


_ACTIVATIONS = {"relu": nn.ReLU, "gelu": nn.GELU}


class PlantDiseaseMLP(nn.Module):
    """Map a batch of RGB images to class logits.

    Each entry in hidden_sizes sets the width of one hidden layer. The
    selected activation is applied after every hidden layer.
    """

    def __init__(
        self,
        hidden_sizes: Sequence[int] = (64,),
        activation: str = "relu",
        num_classes: int = 38,
    ) -> None:
        super().__init__()
        if not hidden_sizes or any(type(width) is not int or width < 1 for width in hidden_sizes):
            raise ValueError("hidden_sizes must contain one or more positive integers")
        if type(num_classes) is not int or num_classes < 1:
            raise ValueError("num_classes must be a positive integer")

        activation_type = _ACTIVATIONS.get(activation.lower())
        if activation_type is None:
            raise ValueError(f"Unknown activation {activation!r}. Choose relu or gelu.")

        layers: list[nn.Module] = [nn.Flatten(start_dim=1)]
        input_features = 3 * prod(IMAGE_SIZE)
        for width in hidden_sizes:
            layers.extend((nn.Linear(input_features, width), activation_type()))
            input_features = width
        layers.append(nn.Linear(input_features, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, images: Tensor) -> Tensor:
        return self.network(images)
