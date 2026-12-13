from collections.abc import Sequence

import torch
from torch import nn

from pacman_wam.modules.mlp import MLP

from .utils import encode_objects, get_object_input_dim


class BaselineModel(nn.Module):
    def __init__(
        self,
        height: int,
        width: int,
        hidden_dims: Sequence[int] = (256, 256),
        num_ghosts: int = 4,
        num_actions: int = 5,
        max_scared_timer: int = 40,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.height = height
        self.width = width
        self.num_ghosts = num_ghosts
        self.num_actions = num_actions

        input_dim = (
            3 * height * width
            + get_object_input_dim(num_ghosts, num_actions)
        )

        self.network = nn.Sequential(
            nn.Dropout(dropout),
            MLP(
                input_dim=input_dim,
                output_dim=num_ghosts * num_actions,
                hidden_dims=hidden_dims,
            ),
        )

    def forward(
        self,
        intermediate: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        map_features = intermediate["map"].flatten(1)

        object_features = encode_objects(
            observation=intermediate,
            height=self.height,
            width=self.width,
            num_actions=self.num_actions,
        )

        features = torch.cat([map_features, object_features], dim=-1)

        logits = self.network(features)

        return logits.reshape(-1, self.num_ghosts, self.num_actions)


# Legacy Hydra target; identical parameter layout.
BaselineWorldModel = BaselineModel
