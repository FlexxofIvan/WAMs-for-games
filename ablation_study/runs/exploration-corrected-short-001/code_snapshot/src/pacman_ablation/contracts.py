"""Study boundaries. Torch is only needed when running simulations."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Literal, Protocol, TypedDict

if TYPE_CHECKING:
    from torch import Tensor
    from pacman_sampling.rollout import State


@dataclass(frozen=True)
class Root:
    episode_id: str
    source: Literal["ppo", "random"]
    turn: int
    remaining_steps: int
    state: State
    action_mask: Tensor
    chosen_action: int
    snapshot_ref: str


class Info(TypedDict):
    action_mask: Tensor  # [B, A]
    events: dict[str, Tensor]  # per-row counts including ghosts_eaten
    won: Tensor
    lost: Tensor


class Backend(Protocol):
    """Match sampling.rollout. Bind remaining time and replica seeds at creation."""
    num_envs: int
    device: str

    def set_state(self, state: State) -> tuple[State, dict]: ...
    def step(self, actions: Tensor) -> tuple[State, Tensor, Tensor, Tensor, Info]:
        """Next state, native increment, termination, timeout and transition data."""
        ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class Episode:
    task_id: str
    seed: int
    execution: str
    controller: str
    backend: str | None
    continuation: str | None
    settings: dict
    initial_food: int
    remaining_food: int
    native_score: float
    turns: int
    outcome: Literal["win", "loss", "truncation"]
    capsules: int
    captures: int
    latency_s: float
    active_transitions: int
    allocated_transitions: int
    trace_ref: str

    def record(self) -> dict:
        return dict(asdict(self), collected_food=self.initial_food - self.remaining_food,
                    food_fraction=self.food_fraction)

    @property
    def food_fraction(self) -> float:
        return (self.initial_food - self.remaining_food) / self.initial_food


@dataclass(frozen=True)
class Decision:
    turn: int
    state_ref: str  # lossless observation including positions, headings and timers
    legal_mask: tuple[bool, ...]
    action: int
    score_delta: float
    score: float
    events: tuple[dict, ...]
    latency_s: float
    active_transitions: int
    allocated_transitions: int
    target_xy: tuple[int, int] | None = None
    position_value: float | None = None


@dataclass(frozen=True)
class RiskTask:
    root: Root
    first_action: int
    continuation: Literal["uniform", "stochastic", "greedy"]
    backend: Literal["wam", "berkeley"]
    horizons: tuple[int, ...]
    replicas: int
    seed: int


@dataclass(frozen=True)
class Sample:
    """One simulated trajectory. Prefix arrays include return, food and native score."""
    task_id: str
    replica: int
    turns: int
    outcome: Literal["win", "loss", "truncation", "horizon"]
    death_step: int | None
    native_score: float
    collected_food: int
    prefix_ref: str
    candidate_id: int | None = None
