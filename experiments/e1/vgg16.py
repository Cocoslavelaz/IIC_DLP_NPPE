"""M2, standard VGG-16 with a randomly initialized classifier and backbone."""

from torchvision.models import VGG, vgg16


def build_vgg16(num_classes: int = 38) -> VGG:
    """Build VGG-16 with a task-specific output layer and no pretrained weights."""
    return vgg16(weights=None, num_classes=num_classes)
