from collections.abc import Sequence

import torch
from torch import nn


class CNN(nn.Module):
    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        hidden_channels: Sequence[int] = (32, 64),
    ) -> None:
        super().__init__()

        layers = []
        prev_channels = input_channels

        for channels in hidden_channels:
            layers.extend([
                nn.Conv2d(
                    prev_channels,
                    channels,
                    kernel_size=3,
                    padding=1,
                ),
                nn.SiLU(),
            ])

            prev_channels = channels

        layers.append(
            nn.Conv2d(
                prev_channels,
                output_channels,
                kernel_size=1,
            )
        )

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)
