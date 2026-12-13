"""Optional experimental planning rewards. Real game scores remain native."""

from math import sqrt

from torch import Tensor

from .rollout import State


def exploration_reward(
    state: State,
    actions: Tensor,
    next_state: State,
    events: dict[str, Tensor],
    terminated: Tensor,
    truncated: Tensor,
    dt: int,
) -> Tensor:
    """Penalize inactivity, direction changes and earlier predicted death.

    dt counts turns from the current planning root, starting at 1.
    Keep food, ghost-eating and win bonuses in native score units.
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
    turned = next_state["directions"][:, 0] != state["directions"][:, 0]

    food_bonus = 20.0 * food_eaten
    ghost_bonus = 400.0 * events["ghosts_eaten"]
    win_bonus = 500.0 * won
    inactivity_cost = 2.0 * stationary
    turn_cost = 1.0 * turned
    death_cost = ((1000.0 / dt)+50) * lost

    return (
        food_bonus + ghost_bonus + win_bonus
        - inactivity_cost - turn_cost - death_cost
    )


REWARDS = {"native": None, "exploration": exploration_reward}
