"""Shared, frozen image features for all active experts (Table IV)."""

from typing import Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class _FrozenFeatures(nn.Module):
    """Accept raw [0, 1] NCHW batches and return a single feature vector per image."""

    def __init__(self, extractor: nn.Module, resize: bool) -> None:
        super().__init__()
        self.extractor = extractor
        self.resize = resize
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> "_FrozenFeatures":
        # A client's training pass must never change shared BatchNorm statistics.
        return super().train(False)

    @torch.no_grad()
    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.size(1) not in (1, 3) or not x.is_floating_point():
            raise ValueError("Expected floating-point [batch, 1 or 3, height, width] images")
        if x.size(1) == 1:
            x = x.expand(-1, 3, -1, -1)
        if self.resize and x.shape[-2:] != (64, 64):
            x = F.interpolate(x, size=(64, 64), mode="bilinear", align_corners=False)
        return self.extractor((x - self.mean) / self.std)


def build_backbone(name: str, pretrained: bool) -> Tuple[nn.Module, int]:
    """Build one feature extractor per simulation and return its feature width.

    Freezing, resizing to 64 x 64 and ImageNet channel normalization are
    reference choices. The tiny test extractor skips the resize and downloads.
    """
    if name == "tiny":
        if pretrained:
            raise ValueError("The tiny test backbone requires pretrained=False")
        extractor = nn.Sequential(nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten())
        return _FrozenFeatures(extractor, resize=False), 12

    weight_enums = {
        "resnet18": "ResNet18_Weights",
        "resnet50": "ResNet50_Weights",
        "mobilenet_v2": "MobileNet_V2_Weights",
    }
    if name not in weight_enums:
        raise ValueError(f"Unknown backbone {name!r}. Choose resnet18, resnet50, mobilenet_v2 or tiny")

    from torchvision import models

    factory = getattr(models, name)
    weights = getattr(models, weight_enums[name], None)
    if weights is None:  # torchvision 0.10, paired with PyTorch 1.9
        network = factory(pretrained=pretrained)
    else:
        network = factory(weights=weights.IMAGENET1K_V1 if pretrained else None)

    if name == "mobilenet_v2":
        features = network.last_channel
        network.classifier = nn.Identity()
    else:
        features = network.fc.in_features
        network.fc = nn.Identity()
    return _FrozenFeatures(network, resize=True), features
