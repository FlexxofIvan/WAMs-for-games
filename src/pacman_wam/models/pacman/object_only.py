import torch
from torch import nn

from pacman_wam.modules.mlp import MLP
from pacman_wam.modules.residual_mlp import ResidualMLP

from .utils import encode_objects, get_object_input_dim, ghost_action_logits


class ObjectOnlyModel(nn.Module):
    """Predict ghost actions from object features, without a map encoder."""

    def __init__(
        self,
        height: int,
        width: int,
        hidden_dim: int = 256,
        num_blocks: int = 2,
        num_ghosts: int = 4,
        num_actions: int = 5,
        max_scared_timer: int = 40,
        dropout: float = 0.1,
        object_dim: int = 128,
        object_hidden_dim: int = 64,
        action_head_hidden_dim: int = 64,
        use_backbone: bool = True,
    ) -> None:
        super().__init__()
        self.height = height
        self.width = width
        self.num_ghosts = num_ghosts
        self.num_actions = num_actions

        self.object_encoder = nn.Sequential(
            MLP(
                input_dim=get_object_input_dim(num_ghosts, num_actions),
                output_dim=object_dim,
                hidden_dims=(object_hidden_dim,),
            ),
            nn.Dropout(dropout),
        )
        if use_backbone:
            self.predictor = ResidualMLP(
                input_dim=object_dim,
                hidden_dim=hidden_dim,
                num_blocks=num_blocks,
            )
            context_dim = hidden_dim
        else:
            self.predictor = nn.Identity()
            context_dim = object_dim
        self.action_heads = nn.ModuleList([
            MLP(
                input_dim=context_dim + 2,
                output_dim=1,
                hidden_dims=(action_head_hidden_dim,),
            )
            for _ in range(num_ghosts)
        ])

    def forward(self, intermediate: dict[str, torch.Tensor]) -> torch.Tensor:
        features = encode_objects(
            intermediate, self.height, self.width, self.num_actions,
        )
        context = self.predictor(self.object_encoder(features))
        return ghost_action_logits(context, intermediate, self.action_heads)


# Legacy Hydra target; identical parameter layout.
ObjectOnlyWorldModel = ObjectOnlyModel
