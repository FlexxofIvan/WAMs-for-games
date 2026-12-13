from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .observation import PacmanObservation
from .serialization import load_trajectory


class ObjectSpatialDataset(Dataset):
    def __init__(
        self,
        path: str | Path | Sequence[str | Path],
        *,
        include_next: bool = True,
    ) -> None:
        """Load trajectories; include_next=False returns only training targets."""
        directories = [path] if isinstance(path, (str, Path)) else list(path)
        if not directories:
            raise ValueError("Expected at least one trajectory directory")
        self.include_next = include_next
        self.paths = []
        for directory in directories:
            paths = sorted(Path(directory).glob("episode_*.npz"))
            if not paths:
                raise ValueError(f"No trajectories found in {directory}")
            self.paths.extend(paths)
        if len({p.resolve() for p in self.paths}) != len(self.paths):
            raise ValueError("Trajectory directories must not contain duplicate files")

        self.trajectories = [
            load_trajectory(path)
            for path in self.paths
        ]

        self.offsets = np.concatenate([
            [0],
            np.cumsum([
                len(trajectory.actions)
                for trajectory in self.trajectories
            ]),
        ])

    def __len__(self) -> int:
        return int(self.offsets[-1])

    def __getstate__(self) -> dict:
        """Reload archives in spawn workers instead of pickling NumPy views."""
        state = self.__dict__.copy()
        state.pop("trajectories")
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self.trajectories = [load_trajectory(path) for path in self.paths]
        offsets = np.concatenate([
            [0], np.cumsum([len(t.actions) for t in self.trajectories]),
        ])
        if not np.array_equal(offsets, self.offsets):
            raise ValueError("Trajectory lengths changed after Dataset initialization")

    @staticmethod
    def encode(
        observation: PacmanObservation,
    ) -> dict[str, torch.Tensor]:
        spatial_map = np.stack([
            observation.walls,
            observation.food,
            observation.capsules,
        ])

        positions = np.concatenate([
            observation.pacman_position[None, :],
            observation.ghost_positions,
        ], axis=0)

        directions = np.concatenate([
            [observation.pacman_direction],
            observation.ghost_directions,
        ])

        return {
            "map": torch.tensor(
                spatial_map,
                dtype=torch.float32,
            ),
            "positions": torch.tensor(
                positions,
                dtype=torch.float32,
            ),
            "directions": torch.tensor(
                directions,
                dtype=torch.long,
            ),
            "scared_timers": torch.tensor(
                observation.ghost_scared_timers,
                dtype=torch.float32,
            ),
        }

    def __getitem__(self, index: int) -> dict:
        if index < 0:
            index += len(self)

        if not 0 <= index < len(self):
            raise IndexError(index)

        episode_index = int(np.searchsorted(self.offsets, index, side="right") - 1)

        step = index - int(self.offsets[episode_index])
        trajectory = self.trajectories[episode_index]

        item = {
            "observation": self.encode(trajectory.observations[step]),
            "action": torch.tensor(
                int(trajectory.actions[step]),
                dtype=torch.long,
            ),
            "ghost_actions": torch.tensor(trajectory.ghost_actions[step], dtype=torch.long),
            "ghost_action_mask": torch.tensor(trajectory.ghost_action_mask[step], dtype=torch.bool),
        }
        if not self.include_next:
            return item

        item.update({
            "next_observation": self.encode(trajectory.observations[step + 1]),
            "reward": torch.tensor(
                trajectory.rewards[step],
                dtype=torch.float32,
            ),
            "terminated": torch.tensor(
                trajectory.terminated[step],
                dtype=torch.bool,
            ),
            "truncated": torch.tensor(
                trajectory.truncated[step],
                dtype=torch.bool,
            ),
        })
        return item
