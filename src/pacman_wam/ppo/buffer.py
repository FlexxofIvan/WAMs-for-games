"""Time-major on-policy rollout buffer with GAE and advantage normalization."""

from __future__ import annotations

from typing import Iterator

import torch


class RolloutBuffer:
    def __init__(self, steps: int, num_envs: int, obs_shape: tuple[int, ...],
                 num_actions: int, device: torch.device) -> None:
        self.T, self.N, self.device = steps, num_envs, device
        self.obs = torch.zeros(steps, num_envs, *obs_shape, dtype=torch.uint8, device=device)
        self.masks = torch.ones(steps, num_envs, num_actions, dtype=torch.bool, device=device)
        self.actions = torch.zeros(steps, num_envs, dtype=torch.long, device=device)
        self.logprobs = torch.zeros(steps, num_envs, device=device)
        self.rewards = torch.zeros(steps, num_envs, device=device)
        self.dones = torch.zeros(steps, num_envs, device=device)  # 1.0 if episode ended AT step t
        self.values = torch.zeros(steps, num_envs, device=device)
        self.advantages = torch.zeros(steps, num_envs, device=device)
        self.returns = torch.zeros(steps, num_envs, device=device)

    def compute_gae(self, last_value: torch.Tensor, gamma: float, lam: float) -> None:
        """delta_t = r_t + gamma * V(s_{t+1}) * (1-done_t) - V(s_t)
        A_t     = delta_t + gamma * lam * (1-done_t) * A_{t+1};   R_t = A_t + V(s_t)"""
        gae = torch.zeros(self.N, device=self.device)
        for t in reversed(range(self.T)):
            next_value = last_value if t == self.T - 1 else self.values[t + 1]
            nonterminal = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_value * nonterminal - self.values[t]
            gae = delta + gamma * lam * nonterminal * gae
            self.advantages[t] = gae
        self.returns = self.advantages + self.values

    def minibatches(self, batch_size: int, normalize_adv: bool = True,
                    future_actions: bool = False, future_horizon: int | None = None) -> Iterator[dict[str, torch.Tensor]]:
        total = self.T * self.N
        adv = self.advantages.reshape(total)
        if normalize_adv:
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        flat = {
            "obs": self.obs.reshape(total, *self.obs.shape[2:]),
            "masks": self.masks.reshape(total, -1),
            "actions": self.actions.reshape(total),
            "logprobs": self.logprobs.reshape(total),
            "returns": self.returns.reshape(total),
            "values": self.values.reshape(total),
            "advantages": adv,
        }
        horizon = (2 if future_actions else 0) if future_horizon is None else future_horizon
        if horizon:
            # An action belongs to the episode that was active before its transition.
            episode = self.dones.long().cumsum(0) - self.dones.long()
            targets = self.actions.new_full((self.T, self.N, horizon), -100)
            for offset in range(1, min(self.T, horizon + 1)):
                crossed_reset = episode[offset:] != episode[:-offset]
                targets[:-offset, :, offset - 1] = self.actions[offset:].masked_fill(crossed_reset, -100)
            flat["future_actions"] = targets.reshape(total, horizon)
        perm = torch.randperm(total, device=self.device)
        for start in range(0, total, batch_size):
            idx = perm[start:start + batch_size]
            yield {k: v[idx] for k, v in flat.items()}
