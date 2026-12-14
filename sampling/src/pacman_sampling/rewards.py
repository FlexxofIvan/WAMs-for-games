"""Optional experimental planning rewards. Real game scores remain native."""

from functools import partial

import torch
from torch import Tensor

from .rollout import Reward, State


def exploration_reward(
    state: State,
    actions: Tensor,
    next_state: State,
    events: dict[str, Tensor],
    terminated: Tensor,
    truncated: Tensor,
    dt: int,
    *,
    food_reward: float = 20.0,
    ghost_reward: float = 400.0,
    win_reward: float = 500.0,
    inactivity_penalty: float = 2.0,
    death_penalty: float = 50.0,
    early_death_penalty: float = 1000.0,
    turn_penalty: float = 1.0,
    reversal_only: bool = False,
) -> Tensor:
    """Penalize inactivity, direction changes and earlier predicted death.

    dt counts turns from the current planning root, starting at 1.
    A loss costs death_penalty + early_death_penalty / dt.
    """
    food_before = state["map"][:, 1].bool().flatten(1).sum(dim=1)
    food_after = next_state["map"][:, 1].bool().flatten(1).sum(dim=1)
    food_eaten = food_before - food_after
    won = terminated & (food_after == 0)
    lost = terminated & ~won

    stationary = (
        next_state["positions"][:, 0] == state["positions"][:, 0]
    ).all(dim=-1)
    # STOP preserves the WAM heading and only incurs the inactivity cost.
    before = state["directions"][:, 0]
    after = next_state["directions"][:, 0]
    turned = after != before
    if reversal_only:
        # WAM direction 0 is STOP. Opposite pairs are (1, 2) and (3, 4).
        opposite = before.new_tensor([0, 2, 1, 4, 3])
        turned = (before != 0) & (after == opposite[before.long()])

    loss_cost = death_penalty + early_death_penalty / dt
    return (
        food_reward * food_eaten
        + ghost_reward * events["ghosts_eaten"]
        + win_reward * won
        - inactivity_penalty * stationary
        - turn_penalty * turned
        - loss_cost * lost
    )


class VisitationReward:
    """Add a linear real-position revisit cost to exploration_reward."""

    def __init__(
        self,
        penalty: float = 1.0,
        decay: float = 1.0,
        *,
        base_reward: Reward = partial(exploration_reward, turn_penalty=0.0),
    ):
        self.base_reward = base_reward
        self.penalty = penalty
        self.decay = decay
        self.visit_counts = None

    def observe(self, state: State) -> None:
        """Record the real position once before each planning decision."""
        if self.visit_counts is None:
            self.visit_counts = torch.zeros_like(state["map"][0, 0], dtype=torch.float32)
        # Only real turns age the memory. Rollouts leave it unchanged.
        self.visit_counts *= self.decay
        row, col = state["positions"][0, 0].long()
        self.visit_counts[row, col] += 1

    def __call__(
        self, state, actions, next_state, events, terminated, truncated, dt
    ) -> Tensor:
        reward = self.base_reward(
            state, actions, next_state, events, terminated, truncated, dt
        )
        row, col = next_state["positions"][:, 0].long().T
        counts = self.visit_counts.to(row.device)
        return reward - self.penalty * counts[row, col]


REWARDS = {
    "native": None,
    "exploration": exploration_reward,
    "half_turn_cost": partial(exploration_reward, turn_penalty=0.5),
    "reversal_only": partial(exploration_reward, reversal_only=True),
    "visitation": VisitationReward(),
    "visitation_decay": VisitationReward(penalty=0.5, decay=1.0),
}
