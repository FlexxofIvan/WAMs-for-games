import torch
from torch.nn import functional as F

from pacman_wam.world_models.pacman.dynamics import ghost_candidate_positions


def ghost_action_logits(
    context: torch.Tensor,
    intermediate: dict[str, torch.Tensor],
    action_heads: torch.nn.ModuleList,
) -> torch.Tensor:
    """Score all candidate actions using one shared scorer per ghost."""
    candidates = ghost_candidate_positions(
        intermediate["positions"][:, 1:], intermediate["scared_timers"],
    )
    relative = (intermediate["positions"][:, :1, None, :] - candidates).abs()
    context = context[:, None, :].expand(-1, candidates.shape[2], -1)
    return torch.stack([
        head(torch.cat([context, relative[:, ghost]], dim=-1)).squeeze(-1)
        for ghost, head in enumerate(action_heads)
    ], dim=1)


def encode_objects(
    observation: dict[str, torch.Tensor],
    height: int,
    width: int,
    num_actions: int,
    max_scared_timer: int | None = None,
) -> torch.Tensor:
    """Encode post-Pac-Man state; feature order is checkpoint-sensitive."""
    positions = observation["positions"]

    relative_positions = (positions[:, :1] - positions[:, 1:]).flatten(1)
    # Category order for each coordinate: negative, zero, positive.
    relative_signs = F.one_hot(
        relative_positions.sign().long() + 1,
        num_classes=3,
    ).float().flatten(1)

    scale = positions.new_tensor([
        max(width - 1, 1),
        max(height - 1, 1),
    ])

    normalized_positions = (positions / scale).flatten(1)

    directions = F.one_hot(
        observation["directions"],
        num_classes=num_actions,
    ).float().flatten(1)

    scared = (observation["scared_timers"] > 0).float()

    return torch.cat(
        [
            normalized_positions,
            relative_positions,
            relative_signs,
            directions,
            scared,
        ],
        dim=-1,
    )


def get_object_input_dim(
    num_ghosts: int,
    num_actions: int,
) -> int:
    num_objects = num_ghosts + 1

    return (
        num_objects * 2
        + num_ghosts * 2  # unnormalized relative coordinates
        + num_ghosts * 2 * 3  # categorical signs (negative / zero / positive)
        + num_objects * num_actions
        + num_ghosts
    )


def encode_object_maps(
    positions: torch.Tensor,
    height: int,
    width: int,
) -> torch.Tensor:
    x, y = positions.unbind(dim=-1)

    x0 = x.floor().long()
    y0 = y.floor().long()

    dx = x - x0
    dy = y - y0

    maps = positions.new_zeros(
        (*positions.shape[:2], height * width)
    )

    for ox, wx in ((0, 1 - dx), (1, dx)):
        for oy, wy in ((0, 1 - dy), (1, dy)):
            xi = (x0 + ox).clamp(0, width - 1)
            yi = (y0 + oy).clamp(0, height - 1)

            indices = yi * width + xi
            weights = wx * wy

            maps.scatter_add_(
                dim=-1,
                index=indices.unsqueeze(-1),
                src=weights.unsqueeze(-1),
            )

    return maps.reshape(
        *positions.shape[:2],
        height,
        width,
    )
