"""Shared Nature-CNN encoder with a masked categorical actor and scalar critic."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Categorical

MASK_VALUE = -1e9


def prediction_horizon(config: dict) -> int:
    """Checkpoints written before future_horizon used two offsets when enabled."""
    return config.get("future_horizon", 2 if config.get("future_actions") else 0)


def _init(layer: nn.Module, gain: float = np.sqrt(2), bias: float = 0.0) -> nn.Module:
    """Orthogonal init (standard for PPO)."""
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.constant_(layer.bias, bias)
    return layer


class ActorCritic(nn.Module):
    def __init__(
        self,
        in_channels: int,
        height: int,
        width: int,
        num_actions: int,
        upscale: int = 3,
        hidden: int = 512,
        future_actions: bool = False,
        future_horizon: int | None = None,
    ) -> None:
        super().__init__()
        self.num_actions = num_actions
        self.upscale = upscale

        self.conv = nn.Sequential(
            _init(nn.Conv2d(in_channels, 32, kernel_size=8, stride=4)), nn.ReLU(),
            _init(nn.Conv2d(32, 64, kernel_size=4, stride=2)), nn.ReLU(),
            _init(nn.Conv2d(64, 64, kernel_size=3, stride=1)), nn.ReLU(),
            nn.Flatten(),
        )
        # hidden_dim of the first Linear is inferred with a dummy forward pass,
        # because it depends on (H, W, upscale).
        with torch.no_grad():
            flat_dim = self.conv(self._prepare(torch.zeros(1, in_channels, height, width))).shape[1]
        self.flat_dim = flat_dim

        self.fc = nn.Sequential(_init(nn.Linear(flat_dim, hidden)), nn.ReLU())
        self.actor = _init(nn.Linear(hidden, num_actions), gain=0.01)  # near-uniform initial policy
        self.critic = _init(nn.Linear(hidden, 1), gain=1.0)

        self.future_horizon = (2 if future_actions else 0) if future_horizon is None else future_horizon
        self.future_actor = None
        if self.future_horizon:
            self.future_actor = _init(nn.Linear(hidden, self.future_horizon * num_actions), gain=0.01)

    # ------------------------------------------------------------------ utils
    def _prepare(self, obs: torch.Tensor) -> torch.Tensor:
        """uint8 {0,1} planes -> float. The Pac-Man map is only 27x28 cells: Nature-CNN
        (stride 4 + stride 2 + 3x3) would collapse it to zero size, so every cell is
        enlarged ``upscale`` times (nearest neighbour). Planes are already in {0,1}, so no /255."""
        x = obs.float()
        if self.upscale > 1:
            x = F.interpolate(x, scale_factor=self.upscale, mode="nearest")
        return x

    def _features(self, obs: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(self._prepare(obs)))

    @staticmethod
    def _mask_logits(logits: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        return logits if mask is None else logits.masked_fill(~mask, MASK_VALUE)

    # ---------------------------------------------------------------- forward
    def forward(
        self, obs: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[Categorical, torch.Tensor]:
        h = self._features(obs)
        dist = Categorical(logits=self._mask_logits(self.actor(h), mask))  # DISCRETE policy
        value = self.critic(h).squeeze(-1)  # V(s), shape (B,)
        return dist, value

    @torch.no_grad()
    def act(self, obs, mask=None, deterministic: bool = False):
        """Used during rollout. Returns (action[long], log_prob, value)."""
        dist, value = self(obs, mask)
        action = dist.probs.argmax(-1) if deterministic else dist.sample()
        return action, dist.log_prob(action), value

    @torch.no_grad()
    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(self._features(obs)).squeeze(-1)

    def evaluate(self, obs, mask, actions):
        """Used in the PPO update: new log-prob, entropy and value for stored actions."""
        dist, value = self(obs, mask)
        return dist.log_prob(actions), dist.entropy(), value

    def evaluate_with_future(self, obs, mask, actions):
        h = self._features(obs)
        dist = Categorical(logits=self._mask_logits(self.actor(h), mask))
        future_logits = self.future_actor(h).reshape(-1, self.future_horizon, self.num_actions)
        return dist.log_prob(actions), dist.entropy(), self.critic(h).squeeze(-1), future_logits
