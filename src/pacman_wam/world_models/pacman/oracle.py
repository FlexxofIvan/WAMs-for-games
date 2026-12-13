import torch

from .dynamics import ghost_candidate_positions


def directional_ghost_probs(
    pacman_positions: torch.Tensor,
    ghost_positions: torch.Tensor,
    scared_timers: torch.Tensor,
    legal_mask: torch.Tensor,
    prob_attack: float = 0.8,
    prob_scared_flee: float = 0.8,
) -> torch.Tensor:
    scared = scared_timers > 0
    candidate_positions = ghost_candidate_positions(ghost_positions, scared_timers)

    distances = (
        candidate_positions
        - pacman_positions[:, None, None, :]
    ).abs().sum(dim=-1)

    scores = torch.where(
        scared[:, :, None],
        distances,
        -distances,
    )

    scores = scores.masked_fill(
        ~legal_mask,
        -torch.inf,
    )

    best_mask = (
        (scores == scores.amax(dim=-1, keepdim=True))
        & legal_mask
    )

    best_probs = (
        best_mask.float()
        / best_mask.sum(dim=-1, keepdim=True).clamp_min(1)
    )

    uniform_probs = (
        legal_mask.float()
        / legal_mask.sum(dim=-1, keepdim=True).clamp_min(1)
    )

    prob_best = torch.where(
        scared,
        prob_scared_flee,
        prob_attack,
    ).unsqueeze(-1)

    return (
        prob_best * best_probs
        + (1.0 - prob_best) * uniform_probs
    )
