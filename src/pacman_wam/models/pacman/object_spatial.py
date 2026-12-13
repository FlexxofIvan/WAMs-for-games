from collections.abc import Sequence

import torch
from torch import nn

from pacman_wam.modules.cnn import CNN
from pacman_wam.modules.mlp import MLP
from pacman_wam.modules.residual_mlp import ResidualMLP

from .utils import (
    encode_objects,
    encode_object_maps,
    get_object_input_dim,
    ghost_action_logits,
)


class ObjectSpatialModel(nn.Module):
    def __init__(
        self,
        height: int,
        width: int,
        hidden_dim: int = 256,
        num_blocks: int = 2,
        map_channels: int = 3,
        cnn_hidden_channels: Sequence[int] = (32, 64),
        cnn_output_channels: int = 16,
        num_ghosts: int = 4,
        num_actions: int = 5,
        max_scared_timer: int = 40,
        dropout: float = 0.1,
        pool_size: int = 8,
        map_dim: int = 128,
        object_dim: int = 128,
    ) -> None:
        super().__init__()

        self.height = height
        self.width = width
        self.num_ghosts = num_ghosts
        self.num_actions = num_actions

        self.map_encoder = nn.Sequential(
            CNN(
                input_channels=map_channels + num_ghosts + 1,
                output_channels=cnn_output_channels,
                hidden_channels=cnn_hidden_channels,
            ),
            nn.Dropout2d(dropout),
            nn.AdaptiveAvgPool2d((pool_size, pool_size)),
            nn.Flatten(start_dim=1),
            MLP(
                input_dim=cnn_output_channels * pool_size**2,
                output_dim=map_dim,
                hidden_dims=(64,),
            ),
            nn.Dropout(dropout),
        )

        self.object_encoder = nn.Sequential(
            MLP(
                input_dim=get_object_input_dim(
                    num_ghosts,
                    num_actions,
                ),
                output_dim=object_dim,
                hidden_dims=(64,),
            ),
            nn.Dropout(dropout),
        )

        self.predictor = ResidualMLP(
            input_dim=map_dim + object_dim,
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
        )
        self.action_heads = nn.ModuleList([
            MLP(input_dim=hidden_dim + 2, output_dim=1, hidden_dims=(64,))
            for _ in range(num_ghosts)
        ])

    def forward(
        self,
        intermediate: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Joint ghost logits from the post-Pac-Man state; no dynamics here."""

        object_maps = encode_object_maps(
            positions=intermediate["positions"],
            height=self.height,
            width=self.width,
        )

        spatial_features = torch.cat(
            [
                intermediate["map"].float(),
                object_maps,
            ],
            dim=1,
        )

        map_features = self.map_encoder(spatial_features)

        object_features = encode_objects(
            observation=intermediate,
            height=self.height,
            width=self.width,
            num_actions=self.num_actions,
        )

        object_features = self.object_encoder(object_features)

        features = torch.cat([map_features, object_features], dim=-1)

        context = self.predictor(features)
        return ghost_action_logits(context, intermediate, self.action_heads)


# Legacy Hydra target; identical parameter layout.
ObjectSpatialWorldModel = ObjectSpatialModel
