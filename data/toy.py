"""Small, balanced images for offline protocol and gradient tests."""

import torch
from torch.utils.data import Dataset


class ToyImages(Dataset):
    """Three easily distinguished line patterns with independent pixel noise."""

    def __init__(self, size: int, seed: int):
        rng = torch.Generator().manual_seed(seed)
        self.targets = torch.randperm(size, generator=rng).remainder(3)
        self.images = torch.rand(size, 1, 28, 28, dtype=torch.float32, generator=rng) * 0.12
        self.images[self.targets == 0, :, 3:10, :] += 0.85
        self.images[self.targets == 1, :, :, 11:18] += 0.85
        self.images[self.targets == 2, :, 19:26, :] += 0.85

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> tuple:
        return self.images[index], int(self.targets[index])
