from dataclasses import dataclass

import numpy as np

from .action import PacmanAction


@dataclass
class PacmanObservation:
    walls: np.ndarray
    food: np.ndarray
    capsules: np.ndarray

    pacman_position: np.ndarray
    pacman_direction: int

    ghost_positions: np.ndarray
    ghost_directions: np.ndarray
    ghost_scared_timers: np.ndarray

    legal_actions: np.ndarray
    score: float

    @classmethod
    def from_state(cls, state) -> "PacmanObservation":
        walls = np.asarray(
            state.getWalls().data, dtype=np.bool_
        ).T.copy()

        food = np.asarray(
            state.getFood().data, dtype=np.bool_
        ).T.copy()

        capsules = np.zeros_like(walls)

        for x, y in state.getCapsules():
            capsules[y, x] = True

        pacman = state.getPacmanState()
        ghosts = state.getGhostStates()

        legal_actions = np.zeros(
            len(PacmanAction), dtype=np.bool_
        )

        if not (state.isWin() or state.isLose()):
            for action in state.getLegalActions(0):
                legal_actions[
                    PacmanAction.from_berkeley(action)
                ] = True

        return cls(
            walls=walls,
            food=food,
            capsules=capsules,
            pacman_position=np.asarray(
                pacman.getPosition(), dtype=np.float32
            ),
            pacman_direction=int(
                PacmanAction.from_berkeley(
                    pacman.getDirection()
                )
            ),
            ghost_positions=np.asarray(
                [ghost.getPosition() for ghost in ghosts],
                dtype=np.float32,
            ).reshape(-1, 2),
            ghost_directions=np.asarray(
                [
                    PacmanAction.from_berkeley(ghost.getDirection())
                    for ghost in ghosts
                ],
                dtype=np.int64,
            ),
            ghost_scared_timers=np.asarray(
                [ghost.scaredTimer for ghost in ghosts],
                dtype=np.int64,
            ),
            legal_actions=legal_actions,
            score=float(state.getScore()),
        )
