"""M6 ConvNeXt-Tiny initialized with ImageNet-1K weights for full fine-tuning."""

from torch import nn
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny


IMAGENET_WEIGHTS = ConvNeXt_Tiny_Weights.IMAGENET1K_V1


def build_convnext_tiny(num_classes: int = 38, *, pretrained: bool = True):
    """Replace the classification head and make every parameter trainable.

    Use pretrained=False when reconstructing a model from a saved checkpoint.
    """
    model = convnext_tiny(weights=IMAGENET_WEIGHTS if pretrained else None)
    classifier = model.classifier[-1]
    model.classifier[-1] = nn.Linear(classifier.in_features, num_classes)
    return model.requires_grad_(True)
