"""Batched WAM rollout contracts. B = candidates * repeats, H = horizon."""

from collections.abc import Callable
from dataclasses import dataclass

from pacman_wam.envs.pacman import PacmanEnv
from torch import Tensor

type State = dict[str, Tensor]
type Policy = Callable[[State, Tensor], Tensor]
type Value = Callable[[State], Tensor]


@dataclass(frozen=True)
class Config:
    horizon: int = 5
    budget: int = 12  # Total trajectories across all iterations and repeats.
    repeats: int = 1
    gamma: float = 1.0
    device: str = "cpu"
    seed: int = 42
    iterations: int = 2
    elite_fraction: float = 1 / 3
    smoothing: float = 0.7


@dataclass
class RolloutResult:
    returns: Tensor  # [B], before averaging repeats
    actions: Tensor  # [B, H], executed actions, -1 after stopping
    active_transitions: int
    allocated_transitions: int


def uniform_policy(states: State, action_mask: Tensor) -> Tensor:
    """Return [B, A] probabilities over legal actions."""
    raise NotImplementedError


def zero_value(states: State) -> Tensor:
    """Return [B] continuation values in score units."""
    raise NotImplementedError


def rollout(
    wam: PacmanEnv,
    state: State,
    action_mask: Tensor,
    config: Config,
    *,
    rollout_policy: Policy = uniform_policy,
    terminal_value: Value = zero_value,
    first_actions: Tensor | None = None,
    proposal: Tensor | None = None,
    remaining_steps: int | None = None,
) -> RolloutResult:
    """Reset B rows from one root and simulate at most min(H, remaining_steps).

    Optional [B] first actions fix the MC root. A [H, A] CEM proposal
    replaces the policy. Share legal actions across consecutive repeats.
    Bootstrap at truncation or horizon, never after genuine termination.
    """
    raise NotImplementedError
