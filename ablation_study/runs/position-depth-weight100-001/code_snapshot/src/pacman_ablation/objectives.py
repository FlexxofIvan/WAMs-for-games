"""Explicit diagnostic reward and positional-value choices for first checks."""
from functools import partial
import torch
from pacman_sampling.position_value import (
    PositionValue, PositionAndFoodValue, PositionAndNearestFoodValue, trajectory_counts,
)
from pacman_sampling.rewards import REWARDS, exploration_reward


def native_control(state, actions, next_state, events, terminated, truncated, dt, *, turn_cost=0.):
    """Native scoring with a separately labeled per-turn coefficient.

    Berkeley native coefficients are food=10, capture=200, win=500, loss=-500,
    turn=-1. This control defaults to removing only the turn cost.
    """
    before = state["map"][:, 1].bool().flatten(1).sum(-1)
    after = next_state["map"][:, 1].bool().flatten(1).sum(-1)
    won = terminated & (after == 0)
    lost = terminated & ~won
    return 10*(before-after) + 200*events["ghosts_eaten"] + 500*won - 500*lost - turn_cost


class NormalizedPosition:
    """Static normalized log walk count in [0, coefficient], excluding STOP."""
    def __init__(self, depth, coefficient=10.):
        if depth not in (3, 4, 5):
            raise ValueError("supported positional depths are 3, 4, 5")
        self.depth = depth
        self.coefficient = coefficient
        self.values = None

    def __call__(self, states):
        if self.values is None:
            import numpy as np
            walls = states["map"][0, 0].bool().cpu().numpy()
            counts = trajectory_counts(walls, self.depth)
            values = self.coefficient * np.log1p(counts) / np.log1p(4**self.depth)
            self.values = torch.as_tensor(values, dtype=torch.float32, device=states["positions"].device)
        x, y = states["positions"][:, 0].long().T
        return self.values[y, x]


def reward(settings):
    name = settings.get("reward", "native")
    if name == "native_no_turn":
        return native_control
    parameters = settings.get("reward_parameters", {})
    if parameters:
        if name != "exploration":
            raise ValueError("reward_parameters currently require exploration")
        return partial(exploration_reward, **parameters)
    return REWARDS[name]


def value(settings, ppo):
    from pacman_sampling.rollout import zero_value
    name = settings.get("value", "zero")
    if name == "zero":
        return zero_value
    if name == "critic":
        if settings.get("reward", "native") != "native":
            raise ValueError("native critic requires native rewards")
        return ppo.value
    if name == "position":
        return PositionValue(penalty=settings.get("position_weight", 10.))
    if name == "nearest":
        return PositionAndNearestFoodValue(food_weight=settings.get("food_weight", 1.))
    if name == "median":
        return PositionAndFoodValue(food_weight=settings.get("food_weight", 1.))
    if name == "normalized_position":
        return NormalizedPosition(settings["position_depth"], settings.get("position_weight", 10.))
    raise ValueError(name)
