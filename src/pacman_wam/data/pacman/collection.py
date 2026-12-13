"""Berkeley round adapter; records decisions before their consequences occur."""

from collections import deque
from collections.abc import Mapping, Sequence
import random
from typing import TYPE_CHECKING

import numpy as np

from .action import PacmanAction

if TYPE_CHECKING:
    from ghostAgents import GhostAgent
    from pacman import GameState
    from .trajectory import PacmanTrajectory


def capsule_pacman_action(state: "GameState", visits: Mapping[tuple, int]) -> str:
    """Prefer maze paths to capsules, then food; avoid nearby active ghosts.

    Only Pac-Man's behavior changes. Random tie breaking and the collector's
    epsilon exploration diversify paths; every resulting transition is kept.
    """
    targets = state.getCapsules() or state.getFood().asList()
    distances = dict.fromkeys(targets, 0)
    queue = deque(targets)
    walls = state.getWalls()
    while queue:
        x, y = queue.popleft()
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if (0 <= nx < walls.width and 0 <= ny < walls.height
                    and not walls[nx][ny] and (nx, ny) not in distances):
                distances[nx, ny] = distances[x, y] + 1
                queue.append((nx, ny))

    actions = state.getLegalActions(0)
    scores = []
    for action in actions:
        successor = state.generateSuccessor(0, action)
        position = successor.getPacmanPosition()
        score = -distances.get(position, walls.width * walls.height)
        score -= 0.3 * visits.get(position, 0)
        if successor.isLose():
            score -= 10000
        for ghost in successor.getGhostStates():
            distance = sum(abs(a - b) for a, b in zip(position, ghost.getPosition()))
            if ghost.scaredTimer == 0:
                score -= 8 / max(distance, 0.5)
                if distance < 2:
                    score -= 100
        scores.append(score)
    best = max(scores)
    return random.choice([a for a, s in zip(actions, scores) if s == best])


def count_ghost_decisions(trajectory: "PacmanTrajectory") -> tuple[int, int]:
    """Count executed, non-forced decisions and their scared subset."""
    import torch
    from torch.utils.data import default_collate
    from .dataset import ObjectSpatialDataset
    from pacman_wam.world_models.pacman.dynamics import PacmanDynamics, prepare_ghost_targets

    dynamics = PacmanDynamics(torch.tensor(trajectory.observations[0].ghost_positions))
    total = scared = 0
    for start in range(0, len(trajectory.actions), 256):
        end = min(start + 256, len(trajectory.actions))
        observation = default_collate([
            ObjectSpatialDataset.encode(obs) for obs in trajectory.observations[start:end]
        ])
        intermediate, _, valid, _ = prepare_ghost_targets(
            observation, torch.tensor(trajectory.actions[start:end], dtype=torch.long),
            torch.tensor(trajectory.ghost_actions[start:end]),
            torch.tensor(trajectory.ghost_action_mask[start:end]), dynamics)
        total += int(valid.sum())
        scared += int((valid & (intermediate["scared_timers"] > 0)).sum())
    return total, scared


def advance_with_ghost_actions(
    state: "GameState", pacman_action: str, ghosts: Sequence["GhostAgent"],
) -> tuple["GameState", np.ndarray, np.ndarray]:
    """Record actual actions in Berkeley order, stopping at termination."""
    if len(ghosts) != state.getNumAgents() - 1:
        raise ValueError("Expected one ghost agent for every ghost in the state")
    actions = np.full(len(ghosts), int(PacmanAction.STOP), dtype=np.int64)
    executed = np.zeros(len(ghosts), dtype=np.bool_)
    state = state.generateSuccessor(0, pacman_action)
    for index, ghost in enumerate(ghosts):
        if ghost.index != index + 1:
            raise ValueError("Ghosts must be supplied in Berkeley agent order")
        if state.isWin() or state.isLose():
            break
        action = ghost.getAction(state)
        actions[index] = int(PacmanAction.from_berkeley(action))
        state = state.generateSuccessor(ghost.index, action)
        executed[index] = True
    return state, actions, executed
