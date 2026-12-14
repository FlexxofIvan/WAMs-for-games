"""Observation adapter: PacmanEnv dict-observation -> image tensor (B, C, H, W) uint8.

WHY THIS FILE EXISTS
--------------------
The WAM env does NOT return RGB frames. It returns a dict:
    map           (B, 3, H, W) float32 in {0, 1}: walls / food / capsules
    positions     (B, 5, 2)    float32 (x, y); index 0 = Pac-Man, 1..4 = ghosts
    directions    (B, 5)       int64
    scared_timers (B, 4)       float32

The static ``map`` contains NO agents, so a CNN fed only with ``map`` could not
see Pac-Man or the ghosts. We rasterise the agents into extra planes so the
CNN gets a proper "frame" with the Nature-CNN input contract (C, H, W):

    ch 0 walls | ch 1 food | ch 2 capsules |
    ch 3 Pac-Man | ch 4 ghosts | ch 5 scared ghosts

The result is uint8 {0, 1}: 4x smaller than float32 in the rollout buffer.
"""

from __future__ import annotations

import torch

NUM_CHANNELS = 6
NUM_ACTIONS = 5  # STOP, NORTH, SOUTH, EAST, WEST


@torch.no_grad()
def encode_obs(obs: dict[str, torch.Tensor], ghost_features: bool = False) -> torch.Tensor:
    """Encode six base planes and optionally five additional ghost feature planes."""
    static = obs["map"].to(torch.uint8)  # (B, 3, H, W)
    batch, _, height, width = static.shape
    device = static.device

    # Map is indexed [y, x] (see ``capsules[y, x]`` in PacmanObservation).
    pos = obs["positions"].round().long()
    xs = pos[..., 0].clamp_(0, width - 1)
    ys = pos[..., 1].clamp_(0, height - 1)

    agents = torch.zeros(batch, 9 if ghost_features else 3, height, width, dtype=torch.uint8, device=device)
    rows = torch.arange(batch, device=device)

    agents[rows, 0, ys[:, 0], xs[:, 0]] = 1  # Pac-Man

    scared = (obs["scared_timers"] > 0).long()  # (B, 4)
    ghost_rows = rows[:, None].expand_as(scared)
    ghost_x, ghost_y = xs[:, 1:], ys[:, 1:]
    agents[ghost_rows, 1 + scared, ghost_y, ghost_x] = 1

    if ghost_features:
        # Route absent features to a spare plane. Fixed-size indexing avoids
        # synchronizing CUDA to discover the size of a boolean selection.
        directions = obs["directions"][:, 1:]
        motion_plane = torch.where(directions > 0, 2 + directions, 8)
        agents[ghost_rows, motion_plane, ghost_y, ghost_x] = 1
        timers = obs["scared_timers"]
        timer_plane = torch.where((timers > 0) & (timers <= 5), 7, 8)
        agents[ghost_rows, timer_plane, ghost_y, ghost_x] = 1
        agents = agents[:, :8]

    return torch.cat([static, agents], dim=1)
