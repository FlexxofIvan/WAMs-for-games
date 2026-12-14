"""Receding-horizon planners. Only the caller steps the real environment."""

from copy import deepcopy
from dataclasses import replace
from math import ceil

import torch
from torch import Tensor

from .simulator import RolloutEnv
from .rollout import Config, Policy, Reward, State, Value, rollout, uniform_policy, zero_value


class Planner:
    def __init__(
        self,
        config: Config,
        rollout_policy: Policy = uniform_policy,
        terminal_value: Value = zero_value,
        reward_fn: Reward | None = None,
    ):
        self.collect_diagnostics = False
        self.diagnostics = []
        self.config = config
        self.rollout_policy = rollout_policy
        self.terminal_value = terminal_value
        self.reward_fn = deepcopy(reward_fn)
        self.generator = torch.Generator(device=config.device).manual_seed(config.seed)
        self.active_transitions = 0
        self.allocated_transitions = 0

    def plan(
        self, state: State, action_mask: Tensor, *, remaining_steps: int | None = None
    ) -> int:
        """Return one native legal action and refresh both decision counters."""
        raise NotImplementedError(type(self).__name__)


class RandomBaseline(Planner):
    """Sample a legal action independently of Berkeley's ghost RNG."""

    def plan(
        self, state: State, action_mask: Tensor, *, remaining_steps: int | None = None
    ) -> int:
        if hasattr(self.reward_fn, "observe"):
            self.reward_fn.observe(state)

        weights = action_mask.flatten().to(self.config.device, dtype=torch.float32)
        self.active_transitions = 0
        self.allocated_transitions = 0
        return int(torch.multinomial(weights, 1, generator=self.generator).item())


class RandomShooting(Planner):
    """Evaluate budget / repeats candidates, each with repeats realizations."""

    def __init__(
        self,
        config: Config,
        rollout_policy: Policy = uniform_policy,
        terminal_value: Value = zero_value,
        reward_fn: Reward | None = None,
    ):
        super().__init__(config, rollout_policy, terminal_value, reward_fn)
        self.wam = RolloutEnv(
            num_envs=config.budget, device=config.device, track_events=reward_fn is not None
        )
        self.wam.reset(seed=config.seed)

    def plan(
        self, state: State, action_mask: Tensor, *, remaining_steps: int | None = None
    ) -> int:
        if hasattr(self.reward_fn, "observe"):
            self.reward_fn.observe(state)

        result = rollout(
            self.wam,
            state,
            action_mask,
            self.config,
            rollout_policy=self.rollout_policy,
            terminal_value=self.terminal_value,
            reward_fn=self.reward_fn,
            remaining_steps=remaining_steps,
            generator=self.generator,
        )
        self.active_transitions = result.active_transitions
        self.allocated_transitions = result.allocated_transitions
        candidate = best_sequence(result.returns, self.config.repeats)
        return int(result.actions[candidate * self.config.repeats, 0].item())


class MonteCarlo(Planner):
    """Compare legal starts using independent policy continuations, repeats=1."""

    def __init__(
        self,
        config: Config,
        rollout_policy: Policy = uniform_policy,
        terminal_value: Value = zero_value,
        reward_fn: Reward | None = None,
    ):
        # Each trajectory is an independent continuation of its initial action.
        super().__init__(replace(config, repeats=1), rollout_policy, terminal_value, reward_fn)
        self.wam = RolloutEnv(
            num_envs=config.budget, device=config.device, track_events=reward_fn is not None
        )
        self.wam.reset(seed=config.seed)

    def plan(
        self, state: State, action_mask: Tensor, *, remaining_steps: int | None = None
    ) -> int:
        if hasattr(self.reward_fn, "observe"):
            self.reward_fn.observe(state)

        mask = action_mask.to(device=self.config.device).reshape(-1)
        starts = initial_actions(mask, self.config.budget)
        result = rollout(
            self.wam,
            state,
            action_mask,
            self.config,
            rollout_policy=self.rollout_policy,
            terminal_value=self.terminal_value,
            reward_fn=self.reward_fn,
            first_actions=starts,
            collect_diagnostics=self.collect_diagnostics,
            remaining_steps=remaining_steps,
            generator=self.generator,
        )
        self.active_transitions = result.active_transitions
        self.allocated_transitions = result.allocated_transitions

        legal = mask.nonzero().flatten()
        counts = torch.bincount(starts, minlength=mask.numel())
        totals = torch.zeros(mask.numel(), device=result.returns.device)
        totals.scatter_add_(0, starts, result.returns)
        mean_returns = totals[legal] / counts[legal]
        if self.collect_diagnostics:
            self.diagnostics = []
            for action, mean_return in zip(legal.tolist(), mean_returns.tolist()):
                rows = starts == action
                times = result.death_steps[rows]
                deaths = times > 0
                self.diagnostics.append({
                    "action": action,
                    "samples": int(rows.sum().item()),
                    "deaths": int(deaths.sum().item()),
                    "death_probability": deaths.float().mean().item(),
                    "mean_death_step": times[deaths].float().mean().item()
                    if deaths.any() else None,
                    "mean_return": mean_return,
                })
        return int(legal[mean_returns.argmax()].item())


class CEM(Planner):
    """Split the trajectory budget equally across CEM iterations and repeats."""

    def __init__(
        self,
        config: Config,
        rollout_policy: Policy = uniform_policy,
        terminal_value: Value = zero_value,
        reward_fn: Reward | None = None,
    ):
        super().__init__(config, rollout_policy, terminal_value, reward_fn)
        self.wam = RolloutEnv(
            num_envs=config.budget // config.iterations, device=config.device,
            track_events=reward_fn is not None,
        )
        self.wam.reset(seed=config.seed)

    @torch.inference_mode()
    def plan(
        self, state: State, action_mask: Tensor, *, remaining_steps: int | None = None
    ) -> int:
        if hasattr(self.reward_fn, "observe"):
            self.reward_fn.observe(state)

        config = self.config
        num_actions = action_mask.numel()
        proposal = torch.full(
            (config.horizon, num_actions), 1 / num_actions, device=config.device
        )
        candidates = self.wam.num_envs // config.repeats
        num_elites = max(1, ceil(candidates * config.elite_fraction))
        best_return = -float("inf")
        best_action = 0
        self.active_transitions = 0
        self.allocated_transitions = 0

        for _ in range(config.iterations):
            result = rollout(
                self.wam,
                state,
                action_mask,
                config,
                terminal_value=self.terminal_value,
                reward_fn=self.reward_fn,
                proposal=proposal,
                remaining_steps=remaining_steps,
                generator=self.generator,
            )
            self.active_transitions += result.active_transitions
            self.allocated_transitions += result.allocated_transitions

            means = result.returns.reshape(candidates, config.repeats).mean(dim=1)
            # Shared actions agree in active replicas. Recover later actions
            # from survivors if another replica terminated earlier (-1 padding).
            actions = result.actions.reshape(
                candidates, config.repeats, config.horizon
            ).max(dim=1).values

            candidate = int(means.argmax().item())
            score = float(means[candidate].item())
            if score > best_return:
                best_return = score
                best_action = int(actions[candidate, 0].item())

            elite_indices = means.topk(num_elites).indices
            proposal = update_proposal(
                proposal, actions[elite_indices], config.smoothing
            )

        self.proposal = proposal
        return best_action


def best_sequence(returns: Tensor, repeats: int) -> int:
    """Return candidate index after averaging contiguous groups of repeats."""
    mean_returns = returns.reshape(-1, repeats).mean(dim=1)
    return int(mean_returns.argmax().item())


def initial_actions(action_mask: Tensor, budget: int) -> Tensor:
    """Cycle legal starts in native order; assume budget covers all legal actions."""
    legal = action_mask.reshape(-1).nonzero().flatten()
    indices = torch.arange(budget, device=legal.device) % legal.numel()
    return legal[indices]


def update_proposal(proposal: Tensor, elites: Tensor, smoothing: float) -> Tensor:
    """Blend [H, A] proposal with [K, H] elite frequencies, ignoring -1 padding."""
    valid = elites >= 0
    counts = torch.zeros_like(proposal)
    counts.scatter_add_(1, elites.clamp_min(0).T, valid.T.to(proposal.dtype))
    totals = counts.sum(dim=1, keepdim=True)
    frequencies = counts / totals.clamp_min(1)
    frequencies = torch.where(totals > 0, frequencies, proposal)
    updated = (1 - smoothing) * proposal + smoothing * frequencies
    return updated / updated.sum(dim=1, keepdim=True)


PLANNERS = {
    "random": RandomBaseline,
    "shooting": RandomShooting,
    "mc": MonteCarlo,
    "cem": CEM,
}
