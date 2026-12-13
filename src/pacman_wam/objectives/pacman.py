import torch
from torch import nn
from torch.nn import functional as F

from pacman_wam.world_models.pacman.dynamics import PacmanDynamics, prepare_ghost_targets
from pacman_wam.world_models.pacman.oracle import directional_ghost_probs


class GhostDirectionObjective(nn.Module):
    def __init__(
        self,
        dynamics: PacmanDynamics,
        prob_attack: float = 0.8,
        prob_scared_flee: float = 0.8,
    ) -> None:
        super().__init__()

        self.dynamics = dynamics
        self.prob_attack = prob_attack
        self.prob_scared_flee = prob_scared_flee
        self.clear_validation_cache()

    def clear_validation_cache(self) -> None:
        """Release the one-batch cache shared with the domain metric callback."""
        self._validation_batch = None
        self._validation_context = None
        self._validation_logits = None
        self._validation_model_id = None

    def _prepare(self, batch: dict) -> tuple:
        if not self.training and self._validation_batch is batch:
            return self._validation_context
        self.clear_validation_cache()
        prepared = prepare_ghost_targets(
            batch["observation"],
            batch["action"],
            batch["ghost_actions"],
            batch["ghost_action_mask"],
            self.dynamics,
        )
        if not self.training:
            self._validation_batch = batch
            self._validation_context = prepared
        return prepared

    def forward(
        self,
        model: nn.Module,
        batch: dict,
    ) -> tuple[torch.Tensor, int]:
        """Return mean decision loss and its aggregation weight (decision count)."""
        intermediate, legal_mask, valid_mask, targets = self._prepare(batch)
        logits = model(intermediate)
        if not self.training:
            self._validation_logits = logits.detach()
            self._validation_model_id = id(model)

        return ghost_direction_loss(
            logits=logits,
            legal_mask=legal_mask,
            valid_mask=valid_mask,
            targets=targets,
        )

    @torch.no_grad()
    def metrics(
        self,
        model: nn.Module,
        batch: dict,
    ) -> tuple[dict[str, torch.Tensor], int]:

        intermediate, legal_mask, valid_mask, targets = self._prepare(batch)

        return ghost_direction_metrics(
            intermediate=intermediate,
            legal_mask=legal_mask,
            valid_mask=valid_mask,
            targets=targets,
            prob_attack=self.prob_attack,
            prob_scared_flee=self.prob_scared_flee,
        )

    @torch.no_grad()
    def kl(
        self,
        model: nn.Module,
        batch: dict,
    ) -> tuple[torch.Tensor, int]:

        intermediate, legal_mask, valid_mask, _ = self._prepare(batch)
        if self._validation_logits is not None and self._validation_model_id == id(model):
            logits = self._validation_logits
        else:
            logits = model(intermediate)

        return ghost_direction_kl(
            logits=logits,
            intermediate=intermediate,
            legal_mask=legal_mask,
            valid_mask=valid_mask,
            prob_attack=self.prob_attack,
            prob_scared_flee=self.prob_scared_flee,
        )


def ghost_direction_loss(
    logits: torch.Tensor,
    legal_mask: torch.Tensor,
    valid_mask: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """Mean cross entropy over non-forced executed decisions, and their count."""

    valid_logits = logits[valid_mask]
    valid_targets = targets[valid_mask]
    valid_legal_mask = legal_mask[valid_mask]

    if valid_targets.numel() == 0:
        return logits.sum() * 0.0, 0

    masked_logits = valid_logits.masked_fill(
        ~valid_legal_mask,
        -torch.inf,
    )

    return F.cross_entropy(
        masked_logits,
        valid_targets,
    ), valid_targets.numel()


@torch.no_grad()
def ghost_direction_metrics(
    intermediate: dict[str, torch.Tensor],
    legal_mask: torch.Tensor,
    valid_mask: torch.Tensor,
    targets: torch.Tensor,
    prob_attack: float = 0.8,
    prob_scared_flee: float = 0.8,
) -> tuple[dict[str, torch.Tensor], int]:
    """Static oracle baselines on exactly the same decisions as CE and KL."""

    oracle_probs = directional_ghost_probs(
        pacman_positions=intermediate["positions"][:, 0],
        ghost_positions=intermediate["positions"][:, 1:],
        scared_timers=intermediate["scared_timers"],
        legal_mask=legal_mask,
        prob_attack=prob_attack,
        prob_scared_flee=prob_scared_flee,
    )

    oracle_probs = oracle_probs[valid_mask]
    targets = targets[valid_mask]
    legal_mask = legal_mask[valid_mask]

    if targets.numel() == 0:
        return {}, 0

    target_probs = oracle_probs.gather(
        dim=-1,
        index=targets.unsqueeze(-1),
    ).squeeze(-1)

    oracle_loss = -target_probs.log().mean()

    oracle_entropy = -torch.special.xlogy(
        oracle_probs,
        oracle_probs,
    ).sum(dim=-1).mean()

    uniform_loss = (
        legal_mask.sum(dim=-1)
        .float()
        .log()
        .mean()
    )

    return {
        "oracle_loss": oracle_loss,
        "oracle_entropy": oracle_entropy,
        "uniform_loss": uniform_loss,
    }, targets.numel()


@torch.no_grad()
def ghost_direction_kl(
    logits: torch.Tensor,
    intermediate: dict[str, torch.Tensor],
    legal_mask: torch.Tensor,
    valid_mask: torch.Tensor,
    prob_attack: float = 0.8,
    prob_scared_flee: float = 0.8,
) -> tuple[torch.Tensor, int]:

    oracle_probs = directional_ghost_probs(
        pacman_positions=intermediate["positions"][:, 0],
        ghost_positions=intermediate["positions"][:, 1:],
        scared_timers=intermediate["scared_timers"],
        legal_mask=legal_mask,
        prob_attack=prob_attack,
        prob_scared_flee=prob_scared_flee,
    )[valid_mask]

    valid_logits = logits[valid_mask]
    valid_legal_mask = legal_mask[valid_mask]

    count = valid_logits.shape[0]

    if count == 0:
        return logits.new_zeros(()), 0

    masked_logits = valid_logits.masked_fill(
        ~valid_legal_mask,
        -torch.inf,
    )

    log_probs = F.log_softmax(
        masked_logits,
        dim=-1,
    )

    log_probs = log_probs.masked_fill(
        oracle_probs == 0,
        0.0,
    )

    kl = (
        torch.special.xlogy(oracle_probs, oracle_probs)
        - oracle_probs * log_probs
    ).sum(dim=-1)

    return kl.mean(), count
