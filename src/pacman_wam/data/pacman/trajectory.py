from dataclasses import dataclass

import numpy as np

from .action import PacmanAction
from .observation import PacmanObservation


@dataclass
class PacmanTrajectory:
    observations: list[PacmanObservation]
    actions: list[PacmanAction]
    rewards: list[float]
    terminated: list[bool]
    truncated: list[bool]
    # (T, G), int64 actions and bool execution mask. Unexecuted actions are STOP.
    ghost_actions: np.ndarray
    ghost_action_mask: np.ndarray
