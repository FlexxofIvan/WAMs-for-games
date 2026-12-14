"""Batched WAM rollout contracts. B = candidates * repeats, H = horizon."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from pacman_wam.envs.pacman import PacmanEnv
from torch import Tensor

type State = dict[str, Tensor]
type Policy = Callable[[State, Tensor], Tensor]
type Value = Callable[[State], Tensor]
# Previous state, action, next state, event counts, termination, truncation, dt.
type Reward = Callable[[State, Tensor, State, dict[str, Tensor], Tensor, Tensor, int], Tensor]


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
    death_steps: Tensor | None = None  # [B], zero if no death observed


def uniform_policy(states: State, action_mask: Tensor) -> Tensor:
    """Return [B, A] probabilities over legal actions."""
    probabilities = action_mask.to(dtype=torch.float32)
    counts = probabilities.sum(dim=-1, keepdim=True)
    return probabilities / counts


def zero_value(states: State) -> Tensor:
    """Return [B] continuation values in score units."""
    reference = next(iter(states.values()))
    return torch.zeros(reference.shape[0], device=reference.device)


@torch.inference_mode()
def rollout(
    wam: PacmanEnv,
    state: State,
    action_mask: Tensor,
    config: Config,
    *,
    rollout_policy: Policy = uniform_policy,
    terminal_value: Value = zero_value,
    reward_fn: Reward | None = None,
    first_actions: Tensor | None = None,
    proposal: Tensor | None = None,
    remaining_steps: int | None = None,
    generator: torch.Generator | None = None,
    collect_diagnostics: bool = False,
) -> RolloutResult:
    """Reset B rows from one root and simulate at most min(H, remaining_steps).

    Optional [B] first actions fix the MC root. A [H, A] CEM proposal
    replaces the policy. Share legal actions across consecutive repeats.
    Bootstrap at truncation or horizon, never after genuine termination.
    reward_fn calculates one value per row from states and event counts before
    masking and discounting. Its final argument is dt=t+1 from the root.
    Treat its batched inputs as read-only.
    The planner allocates wam.num_envs rows from its budget.
    Pass a persistent generator to advance action sampling between calls.
    Simulator randomness uses PyTorch's global RNG; seed it once per run.
    With repeats, the first surviving state guides the shared candidate actions.
    Assume valid shapes, devices and parameters, positive legal probability
    mass, and equal fixed first actions within each group of repeats.
    """

    batch_size = wam.num_envs
    repeats = config.repeats
    device = torch.device(wam.device)
    if generator is None:
        generator = torch.Generator(device=device).manual_seed(config.seed)

    # Clone the root so adapters and simulator initialization cannot alias it.
    current, _ = wam.set_state({k: v.clone() for k, v in state.items()})
    current = {k: v.expand(batch_size, *v.shape[1:]) for k, v in current.items()}
    mask = action_mask.to(device=device, dtype=torch.bool).expand(batch_size, -1)

    if proposal is not None:
        proposal = proposal.to(device=device)
    if first_actions is not None:
        first_actions = torch.as_tensor(first_actions, device=device)

    returns = torch.zeros(batch_size, device=device)
    history = torch.full((batch_size, config.horizon), -1, device=device, dtype=torch.long)
    lengths = torch.zeros(batch_size, device=device, dtype=torch.long)
    terminated = torch.zeros(batch_size, device=device, dtype=torch.bool)
    active = torch.ones_like(terminated)
    death_steps = torch.zeros_like(lengths) if collect_diagnostics else None
    allocated_transitions = 0
    horizon = config.horizon if remaining_steps is None else min(config.horizon, remaining_steps)

    group_starts = torch.arange(0, batch_size, repeats, device=device)

    for t in range(horizon):
        if not active.any():
            break

        grouped_active = active.reshape(-1, repeats)
        # Use the first surviving realization to guide each shared sequence.
        representative = grouped_active.long().argmax(dim=1)
        rows = group_starts + representative
        group_mask = mask[rows]
        grouped_masks = mask.reshape(-1, repeats, mask.shape[1])
        mismatch = (grouped_masks != group_mask[:, None]).any(dim=-1)
        if (mismatch & grouped_active).any():
            raise ValueError("Active repeats have different legal masks")

        if t == 0 and first_actions is not None:
            actions = first_actions
        else:
            if proposal is None:
                representative_state = {k: v[rows] for k, v in current.items()}
                weights = rollout_policy(representative_state, group_mask)
            else:
                weights = proposal[t].expand_as(group_mask)
            weights = weights.to(device=device).masked_fill(~group_mask, 0)
            # Finished candidates still occupy rows in the simulator batch.
            surviving = grouped_active.any(dim=1, keepdim=True)
            weights = torch.where(surviving, weights, group_mask.float())
            sampled = torch.multinomial(weights, 1, generator=generator)
            actions = sampled.flatten().repeat_interleave(repeats)

        # Frozen rows use their simulator mask, while histories retain -1.
        actions = torch.where(active, actions, mask.long().argmax(dim=1))
        history[:, t] = torch.where(active, actions, -1)

        next_state, reward, done, truncated, info = wam.step(actions)
        if reward_fn is not None:
            reward = reward_fn(current, actions, next_state, info["events"], done, truncated, t + 1)

        if death_steps is not None:
            food_remaining = next_state["map"][:, 1].bool().flatten(1).any(dim=1)
            died = active & done & food_remaining
            death_steps[died] = t + 1

        current = next_state
        allocated_transitions += batch_size
        returns += config.gamma ** t * torch.where(active, reward, 0)
        lengths += active.long()
        terminated |= active & done
        active &= ~(done | truncated)
        mask = info["action_mask"].to(device=device, dtype=torch.bool)

    continuing = ~terminated
    if continuing.any():
        final_state = {k: v[continuing] for k, v in current.items()}
        values = terminal_value(final_state)
        returns[continuing] += config.gamma ** lengths[continuing] * values

    return RolloutResult(returns, history, int(lengths.sum().item()), allocated_transitions, death_steps)
