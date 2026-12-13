"""Receding-horizon planners. Only the caller steps the real environment."""

import torch
from pacman_wam.envs.pacman import PacmanEnv
from torch import Tensor

from .rollout import Config, Policy, State, Value, rollout, uniform_policy, zero_value


class Planner:
    def __init__(
        self,
        config: Config,
        rollout_policy: Policy = uniform_policy,
        terminal_value: Value = zero_value,
    ):
        self.config = config
        self.rollout_policy = rollout_policy
        self.terminal_value = terminal_value
        self.active_transitions = 0
        self.allocated_transitions = 0

    def plan(
        self, state: State, action_mask: Tensor, *, remaining_steps: int | None = None
    ) -> int:
        """Return one native legal action and refresh both decision counters."""
        raise NotImplementedError(type(self).__name__)


class RandomBaseline(Planner):
    """Sample a legal action independently of Berkeley's ghost RNG."""

    def __init__(
        self,
        config: Config,
        rollout_policy: Policy = uniform_policy,
        terminal_value: Value = zero_value,
    ):
        super().__init__(config, rollout_policy, terminal_value)
        self.generator = torch.Generator(device=config.device).manual_seed(config.seed)

    def plan(
        self, state: State, action_mask: Tensor, *, remaining_steps: int | None = None
    ) -> int:
        probabilities = action_mask.to(device=self.config.device, dtype=torch.float32).reshape(-1)
        self.active_transitions = 0
        self.allocated_transitions = 0
        return int(torch.multinomial(probabilities, 1, generator=self.generator).item())


class RandomShooting(Planner):
    """Evaluate budget / repeats candidates, each with repeats realizations."""

    def __init__(
        self,
        config: Config,
        rollout_policy: Policy = uniform_policy,
        terminal_value: Value = zero_value,
    ):
        super().__init__(config, rollout_policy, terminal_value)
        self.wam = PacmanEnv(num_envs=config.budget, device=config.device)
        self.wam.reset(seed=config.seed)
        self.generator = torch.Generator(device=config.device).manual_seed(config.seed)

    def plan(
        self, state: State, action_mask: Tensor, *, remaining_steps: int | None = None
    ) -> int:
        result = rollout(
            self.wam,
            state,
            action_mask,
            self.config,
            rollout_policy=self.rollout_policy,
            terminal_value=self.terminal_value,
            remaining_steps=remaining_steps,
            generator=self.generator,
        )
        self.active_transitions = result.active_transitions
        self.allocated_transitions = result.allocated_transitions
        candidate = best_sequence(result.returns, self.config.repeats)
        return int(result.actions[candidate * self.config.repeats, 0].item())


class MonteCarlo(Planner):
    """Compare mean returns under balanced legal initial actions, repeats=1."""


class CEM(Planner):
    """Fit categorical proposals and return the best evaluated first action."""


def best_sequence(returns: Tensor, repeats: int) -> int:
    """Return candidate index after averaging contiguous groups of repeats."""
    mean_returns = returns.reshape(-1, repeats).mean(dim=1)
    return int(mean_returns.argmax().item())


def initial_actions(action_mask: Tensor, budget: int) -> Tensor:
    """Allocate [budget] legal MC starts with counts differing by at most one."""
    raise NotImplementedError


def update_proposal(proposal: Tensor, elites: Tensor, smoothing: float) -> Tensor:
    """Blend [H, A] proposal with [K, H] elite frequencies, ignoring -1 padding."""
    raise NotImplementedError


PLANNERS = {
    "random": RandomBaseline,
    "shooting": RandomShooting,
    "mc": MonteCarlo,
    "cem": CEM,
}
