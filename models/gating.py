"""Per-client gate producing raw global affinity scores (Eqs. 8 and 9)."""

from typing import Sequence

from torch import Tensor, nn


class Gate(nn.Module):
    """Two convolutions and two linear layers operating on native-size images.

    Both convolutions use 3 x 3 kernels, stride 2 and padding 1. A ReLU follows
    each convolution and the hidden linear layer. These are reference choices
    for the configurable stages in Table IV.
    """

    def __init__(
        self,
        in_channels: int,
        image_size: int,
        num_experts: int,
        channels: Sequence[int],
        hidden: int,
    ) -> None:
        super().__init__()
        if len(channels) != 2 or min(in_channels, image_size, num_experts, hidden, *channels) <= 0:
            raise ValueError("Gate requires two convolution widths and positive dimensions")
        c1, c2 = channels
        side = (image_size + 3) // 4
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(c2 * side * side, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_experts),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Return [batch, M] logits. Only the selected columns enter the mixture."""
        return self.layers(x)
