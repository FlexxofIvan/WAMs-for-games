"""Batched WAM rollout contracts. B = candidates * repeats, H = horizon."""

from collections.abc import Callable
from dataclasses import dataclass

from pacman_wam.envs.pacman import PacmanEnv
import torch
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
    first_actions: Tensor | None = None,
    proposal: Tensor | None = None,
    remaining_steps: int | None = None,
    generator: torch.Generator | None = None,
) -> RolloutResult:
    """Reset B rows from one root and simulate at most min(H, remaining_steps).

    Optional [B] first actions fix the MC root. A [H, A] CEM proposal
    replaces the policy. Share legal actions across consecutive repeats.
    Bootstrap at truncation or horizon, never after genuine termination.
    B comes from wam.num_envs; budget is allocated by the planner.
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
    current, info = wam.set_state({k: v.clone() for k, v in state.items()})
    current = {k: v.expand(batch_size, *v.shape[1:]) for k, v in current.items()}
    mask = info["action_mask"].to(device=device, dtype=torch.bool)
    root_mask = torch.as_tensor(action_mask, device=device, dtype=torch.bool)
    if root_mask.ndim == 1:
        root_mask = root_mask.unsqueeze(0)
    mask = root_mask.expand_as(mask)

    if proposal is not None:
        proposal = proposal.to(device=device)
    if first_actions is not None:
        first_actions = torch.as_tensor(first_actions, device=device)

    returns = torch.zeros(batch_size, device=device)
    history = torch.full((batch_size, config.horizon), -1, device=device, dtype=torch.long)
    lengths = torch.zeros(batch_size, device=device, dtype=torch.long)
    terminated = torch.zeros(batch_size, device=device, dtype=torch.bool)
    active = torch.ones_like(terminated)
    active_transitions = 0
    allocated_transitions = 0
    horizon = config.horizon if remaining_steps is None else min(config.horizon, remaining_steps)

    for t in range(horizon):
        if not active.any():
            break
        grouped_active = active.reshape(-1, repeats)
        # Use the first surviving realization to guide each shared sequence.
        representative = grouped_active.long().argmax(dim=1)
        rows = torch.arange(batch_size // repeats, device=device) * repeats + representative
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
            weights = torch.where(grouped_active.any(dim=1)[:, None], weights, group_mask.float())
            actions = torch.multinomial(weights, 1, generator=generator).flatten().repeat_interleave(repeats)

        # Frozen rows use their simulator mask, while histories retain -1.
        actions = torch.where(active, actions, mask.long().argmax(dim=1))
        history[:, t] = torch.where(active, actions, -1)
        active_transitions += int(active.sum().item())
        allocated_transitions += batch_size
        current, reward, done, truncated, info = wam.step(actions)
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

    return RolloutResult(returns, history, active_transitions, allocated_transitions)
