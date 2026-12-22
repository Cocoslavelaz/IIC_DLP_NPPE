"""M4 ResNet-34 initialized with ImageNet-1K weights for full fine-tuning."""

from torch import nn
from torchvision.models import ResNet34_Weights, resnet34


IMAGENET_WEIGHTS = ResNet34_Weights.IMAGENET1K_V1


def build_resnet34(num_classes: int = 38, *, pretrained: bool = True):
    """Replace the final classification layer and make every parameter trainable."""
    model = resnet34(weights=IMAGENET_WEIGHTS if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.requires_grad_(True)
