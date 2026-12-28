"""Image datasets. All transforms yield CHW images with pixels in [0, 1]."""

from __future__ import annotations


# Channels, image side length, number of labels, torchvision constructor.
_DATASETS = {
    "mnist": (1, 28, 10, "MNIST"),
    "fashion_mnist": (1, 28, 10, "FashionMNIST"),
    "cifar10": (3, 32, 10, "CIFAR10"),
    "cifar100": (3, 32, 100, "CIFAR100"),
    "toy": (1, 28, 3, None),
}


def dataset_spec(name: str) -> tuple[int, int, int]:
    """Return (input channels, side length, classes) without importing PyTorch."""
    if name not in _DATASETS:
        raise ValueError(f"Unknown dataset {name!r}. Choose from {', '.join(_DATASETS)}.")
    return _DATASETS[name][:3]


def load_data(name: str, root: str, download: bool, seed: int) -> tuple:
    """Return the official train and test splits, or a tiny offline test fixture.

    The client's gate sees the original channel count and spatial dimensions.
    Grayscale conversion for the shared backbone and ImageNet normalization are
    handled by the backbone. The data loader introduces no random augmentation.
    """
    dataset_spec(name)
    if name == "toy":
        from .toy import ToyImages

        return ToyImages(48, seed), ToyImages(24, seed + 1)

    from torchvision import datasets, transforms

    constructor = getattr(datasets, _DATASETS[name][3])
    options = dict(root=str(root), download=download, transform=transforms.ToTensor())
    return constructor(train=True, **options), constructor(train=False, **options)
