import torch
from torch import nn
from torch.nn import functional as F

from pacman_wam.data.pacman.action import PacmanAction


_MOVEMENT_VECTORS = (
    (0.0, 0.0),  # STOP
    (0.0, 1.0),  # NORTH
    (0.0, -1.0),  # SOUTH
    (1.0, 0.0),  # EAST
    (-1.0, 0.0),  # WEST
)


def ghost_candidate_positions(
    positions: torch.Tensor,
    scared_timers: torch.Tensor,
) -> torch.Tensor:
    """All five translations, before timer decrement, snapping and collisions.

    This is also the candidate geometry used by Berkeley's DirectionalGhost.
    Inputs have shape (B, G, 2) and (B, G); output is (B, G, 5, 2).
    """
    moves = positions.new_tensor(_MOVEMENT_VECTORS)
    speed = torch.where(scared_timers > 0, 0.5, 1.0)
    return positions[:, :, None, :] + speed[:, :, None, None] * moves


class PacmanDynamics(nn.Module):
    def __init__(
        self,
        ghost_spawn_positions: torch.Tensor,
        scared_time: int = 40,
        collision_tolerance: float = 0.7,
    ) -> None:
        super().__init__()

        self.scared_time = scared_time
        self.collision_tolerance = collision_tolerance

        self.register_buffer(
            "ghost_spawn_positions",
            ghost_spawn_positions.float().clone(),
        )

        self.register_buffer(
            "movement_vectors",
            torch.tensor(_MOVEMENT_VECTORS),
        )

        self.register_buffer(
            "reverse_directions",
            torch.tensor([0, 2, 1, 4, 3]),
        )

    @staticmethod
    def clone_observation(
        observation: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        return {
            key: value.clone()
            for key, value in observation.items()
        }

    @staticmethod
    def nearest_cell(
        positions: torch.Tensor,
    ) -> torch.Tensor:
        return torch.floor(positions + 0.5).long()

    def legal_actions(
        self,
        walls: torch.Tensor,
        positions: torch.Tensor,
        directions: torch.Tensor,
        is_ghost: bool,
    ) -> torch.Tensor:
        batch_size, height, width = walls.shape

        cells = self.nearest_cell(positions)

        candidates = (
            cells[:, None, :]
            + self.movement_vectors[None, :, :].long()
        )

        x = candidates[..., 0]
        y = candidates[..., 1]

        inside = (
            (x >= 0)
            & (x < width)
            & (y >= 0)
            & (y < height)
        )

        batch_indices = torch.arange(
            batch_size,
            device=walls.device,
        )[:, None]

        blocked = walls[
            batch_indices,
            y.clamp(0, height - 1),
            x.clamp(0, width - 1),
        ].bool()

        legal = inside & ~blocked

        # Between cells, continue moving in the same direction.
        between_cells = (
            positions - cells
        ).abs().sum(dim=-1) > 1e-3

        current_direction = F.one_hot(
            directions,
            num_classes=5,
        ).bool()

        legal = torch.where(
            between_cells[:, None],
            current_direction,
            legal,
        )

        if is_ghost:
            legal[:, PacmanAction.STOP] = False

            reverse = F.one_hot(
                self.reverse_directions[directions],
                num_classes=5,
            ).bool()

            can_turn = legal.sum(dim=-1) > 1

            legal = legal & ~(
                reverse & can_turn[:, None]
            )

        return legal

    def pacman_legal_actions(
        self,
        observation: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        return self.legal_actions(
            walls=observation["map"][:, 0],
            positions=observation["positions"][:, 0],
            directions=observation["directions"][:, 0],
            is_ghost=False,
        )

    def ghost_legal_actions(
        self,
        observation: dict[str, torch.Tensor],
        ghost_index: int,
    ) -> torch.Tensor:
        return self.legal_actions(
            walls=observation["map"][:, 0],
            positions=observation["positions"][:, ghost_index + 1],
            directions=observation["directions"][:, ghost_index + 1],
            is_ghost=True,
        )

    def resolve_collision(
        self,
        observation: dict[str, torch.Tensor],
        ghost_index: int,
        active: torch.Tensor,
        won: torch.Tensor,
        reward: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pacman_position = observation["positions"][:, 0]

        ghost_position = observation["positions"][
            :, ghost_index + 1
        ]

        distance = (
            pacman_position - ghost_position
        ).abs().sum(dim=-1)

        collision = (
            distance <= self.collision_tolerance
        ) & active

        scared = (
            observation["scared_timers"][:, ghost_index] > 0
        )

        eaten = collision & scared

        lost = collision & ~scared & ~won

        if reward is not None:
            reward.add_(200 * eaten - 500 * lost)

        observation["positions"][:, ghost_index + 1] = torch.where(
            eaten[:, None],
            self.ghost_spawn_positions[ghost_index],
            ghost_position,
        )

        observation["directions"][:, ghost_index + 1] = torch.where(
            eaten,
            PacmanAction.STOP,
            observation["directions"][:, ghost_index + 1],
        )

        observation["scared_timers"][:, ghost_index] = torch.where(
            eaten,
            0.0,
            observation["scared_timers"][:, ghost_index],
        )

        return lost

    def pacman_step(
        self,
        observation: dict[str, torch.Tensor],
        action: torch.Tensor,
        *,
        reward: torch.Tensor | None = None,
    ) -> tuple[
        dict[str, torch.Tensor],
        torch.Tensor,
        torch.Tensor,
    ]:
        observation = self.clone_observation(observation)

        positions = observation["positions"]
        directions = observation["directions"]
        spatial_map = observation["map"]
        timers = observation["scared_timers"]

        positions[:, 0] += self.movement_vectors[action]

        directions[:, 0] = torch.where(
            action == int(PacmanAction.STOP),
            directions[:, 0],
            action,
        )

        cells = self.nearest_cell(positions[:, 0])

        x = cells[:, 0]
        y = cells[:, 1]

        batch_indices = torch.arange(
            action.shape[0],
            device=action.device,
        )

        capsule_eaten = spatial_map[
            batch_indices, 2, y, x
        ].bool()

        if reward is not None:
            food_eaten = spatial_map[batch_indices, 1, y, x].bool()
            reward.add_(10 * food_eaten - 1)

        # Remove food and capsules.
        spatial_map[batch_indices, 1, y, x] = 0
        spatial_map[batch_indices, 2, y, x] = 0

        # Consuming a capsule makes every ghost scared.
        timers[:] = torch.where(
            capsule_eaten[:, None],
            float(self.scared_time),
            timers,
        )

        won = ~spatial_map[:, 1].bool().flatten(1).any(dim=-1)

        if reward is not None:
            reward.add_(500 * won * food_eaten)

        lost = torch.zeros_like(won)
        active = torch.ones_like(won)

        # Pac-Man can collide with any ghost after his move.
        for ghost_index in range(timers.shape[1]):
            lost |= self.resolve_collision(
                observation,
                ghost_index,
                active,
                won,
                reward,
            )

        return observation, won, lost

    def ghost_step(
        self,
        observation: dict[str, torch.Tensor],
        ghost_index: int,
        action: torch.Tensor,
        won: torch.Tensor,
        lost: torch.Tensor,
        *,
        reward: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        active = ~(won | lost)

        object_index = ghost_index + 1

        position = observation["positions"][:, object_index]
        direction = observation["directions"][:, object_index]
        timer = observation["scared_timers"][:, ghost_index]

        speed = torch.where(timer > 0, 0.5, 1.0)
        next_position = position + speed[:, None] * self.movement_vectors[action]

        # Berkeley snaps the position to the nearest cell
        # when the scared timer expires.
        next_position = torch.where(
            (timer == 1)[:, None],
            self.nearest_cell(next_position).to(position.dtype),
            next_position,
        )

        observation["positions"][:, object_index] = torch.where(
            active[:, None],
            next_position,
            position,
        )

        observation["directions"][:, object_index] = torch.where(
            action == int(PacmanAction.STOP),
            direction,
            action,
        )

        observation["scared_timers"][:, ghost_index] = torch.where(
            active,
            (timer - 1).clamp_min(0),
            timer,
        )

        lost = lost | self.resolve_collision(
            observation,
            ghost_index,
            active,
            won,
            reward,
        )

        return observation, lost


@torch.no_grad()
def prepare_ghost_targets(
    observation: dict[str, torch.Tensor],
    action: torch.Tensor,
    ghost_actions: torch.Tensor,
    ghost_action_mask: torch.Tensor,
    dynamics: PacmanDynamics,
) -> tuple:
    """Build pre-decision contexts, without conditioning on action outcomes.

    Berkeley ghosts do not interact with one another: earlier ghost moves only
    change those ghosts or terminate the round. Pac-Man, the current ghost,
    its timer/direction and walls remain unchanged until its turn. Therefore
    the post-Pac-Man state is exact for each executed DirectionalGhost decision;
    the recorded execution mask handles early termination in Berkeley order.
    """
    if ghost_actions.dtype != torch.long or ghost_action_mask.dtype != torch.bool:
        raise ValueError("Expected int64 ghost_actions and bool ghost_action_mask")
    expected_shape = observation["scared_timers"].shape
    if ghost_actions.shape != expected_shape or ghost_action_mask.shape != expected_shape:
        raise ValueError("Ghost targets and execution mask must have shape (B, num_ghosts)")
    if ((ghost_actions < 0) | (ghost_actions >= 5)).any():
        raise ValueError("Ghost action indices must lie in [0, 4]")

    intermediate, _, _ = dynamics.pacman_step(
        observation,
        action,
    )

    targets = ghost_actions
    num_ghosts = targets.shape[1]

    if num_ghosts:
        legal_mask = torch.stack(
            [dynamics.ghost_legal_actions(intermediate, index) for index in range(num_ghosts)],
            dim=1,
        )
    else:
        legal_mask = torch.empty((*targets.shape, 5), device=targets.device, dtype=torch.bool)

    target_is_legal = legal_mask.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    if not target_is_legal[ghost_action_mask].all():
        raise ValueError("Recorded target contains illegal ghost directions")

    valid_mask = (
        ghost_action_mask
        & (legal_mask.sum(dim=-1) > 1)
    )

    return intermediate, legal_mask, valid_mask, targets
