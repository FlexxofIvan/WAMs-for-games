import torch
from torch import nn

from pacman_wam.data.pacman.action import PacmanAction

from .dynamics import PacmanDynamics


def mask_logits(
    logits: torch.Tensor,
    legal_mask: torch.Tensor,
) -> torch.Tensor:
    return logits.masked_fill(
        ~legal_mask,
        float("-inf"),
    )


def sample_actions(
    logits: torch.Tensor,
    legal_mask: torch.Tensor,
    deterministic: bool = False,
) -> torch.Tensor:
    logits = mask_logits(logits, legal_mask)

    if deterministic:
        return logits.argmax(dim=-1)

    distribution = torch.distributions.Categorical(
        logits=logits,
    )

    return distribution.sample()


@torch.no_grad()
def _step(
    model: nn.Module,
    dynamics: PacmanDynamics,
    observation: dict[str, torch.Tensor],
    action: torch.Tensor,
    deterministic: bool = False,
    *,
    active: torch.Tensor | None = None,
    validate_actions: bool = True,
    compute_reward: bool = True,
) -> tuple[dict[str, torch.Tensor], torch.Tensor | None, torch.Tensor]:
    """One Berkeley round. Inactive rows are frozen and receive zero reward."""
    if active is not None:
        action = torch.where(active, action, PacmanAction.STOP)
    if validate_actions:
        if ((action < 0) | (action >= 5)).any():
            raise ValueError("Invalid Pac-Man action index")
        legal = dynamics.pacman_legal_actions(observation)
        valid = legal.gather(1, action[:, None]).squeeze(1)
        if active is not None:
            valid = valid | ~active
        if not valid.all():
            raise ValueError("Illegal Pac-Man action")

    reward = observation["positions"].new_zeros(action.shape) if compute_reward else None
    next_observation, won, lost = dynamics.pacman_step(
        observation, action, reward=reward,
    )
    if active is not None:
        lost = lost | ~active

    # One neural call, with the same intermediate state as in training.
    logits = model(next_observation)
    for ghost_index in range(logits.shape[1]):
        moving = ~(won | lost)
        legal = dynamics.ghost_legal_actions(next_observation, ghost_index)
        legal = legal & moving[:, None]
        legal[:, PacmanAction.STOP] |= ~moving
        ghost_action = sample_actions(logits[:, ghost_index], legal, deterministic)
        next_observation, lost = dynamics.ghost_step(
            next_observation, ghost_index, ghost_action, won, lost, reward=reward,
        )

    if active is not None:
        # Keep a fixed batch shape for batched planning, without advancing done rows.
        next_observation = {
            key: torch.where(active.reshape(-1, *([1] * (value.ndim - 1))),
                             value, observation[key])
            for key, value in next_observation.items()
        }
        if reward is not None:
            reward = torch.where(active, reward, 0.0)
    return next_observation, reward, won | lost


def sample_transition(
    model: nn.Module,
    dynamics: PacmanDynamics,
    observation: dict[str, torch.Tensor],
    action: torch.Tensor,
    deterministic: bool = False,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Legacy two-result interface; input rows must all be active."""
    state, _, terminated = _step(
        model, dynamics, observation, action, deterministic, compute_reward=False,
    )
    return state, terminated


class PacmanWorldModel(nn.Module):
    """Batched learned simulator: a ghost predictor plus deterministic dynamics.

    Use eval() for inference. Pass active=~terminated on later rollout steps.
    validate_actions=False is intended only for previously validated actions.
    """

    def __init__(self, predictor: nn.Module, dynamics: PacmanDynamics) -> None:
        super().__init__()
        self.predictor = predictor
        self.dynamics = dynamics

    def forward(
        self,
        observation: dict[str, torch.Tensor],
        action: torch.Tensor,
        *,
        active: torch.Tensor | None = None,
        deterministic: bool = False,
        validate_actions: bool = True,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        return self.step(observation, action, active=active,
                         deterministic=deterministic, validate_actions=validate_actions)

    def step(
        self,
        observation: dict[str, torch.Tensor],
        action: torch.Tensor,
        *,
        active: torch.Tensor | None = None,
        deterministic: bool = False,
        validate_actions: bool = True,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        state, reward, terminated = _step(
            self.predictor, self.dynamics, observation, action, deterministic,
            active=active, validate_actions=validate_actions,
        )
        assert reward is not None
        return state, reward, terminated
