"""Classification heads sharing a single image representation."""

from torch import nn


def make_head(features: int, classes: int) -> nn.Linear:
    """Return a head with exactly classes x features weights (Table IV)."""
    if features <= 0 or classes <= 0:
        raise ValueError("Head dimensions must be positive")
    return nn.Linear(features, classes, bias=False)
