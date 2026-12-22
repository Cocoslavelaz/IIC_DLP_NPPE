"""M5 VGG-16 initialized with ImageNet-1K weights for full fine-tuning."""

from torch import nn
from torchvision.models import VGG16_Weights, vgg16


IMAGENET_WEIGHTS = VGG16_Weights.IMAGENET1K_V1


def build_vgg16(num_classes: int = 38, *, pretrained: bool = True):
    """Replace the last classification layer and make all parameters trainable."""
    model = vgg16(weights=IMAGENET_WEIGHTS if pretrained else None)
    classifier = model.classifier[-1]
    model.classifier[-1] = nn.Linear(classifier.in_features, num_classes)
    return model.requires_grad_(True)
