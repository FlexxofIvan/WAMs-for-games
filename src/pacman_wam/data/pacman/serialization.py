from pathlib import Path

import numpy as np

from .action import PacmanAction
from .observation import PacmanObservation
from .trajectory import PacmanTrajectory

TRAJECTORY_FORMAT_VERSION = 2


def _validate_trajectory(trajectory: PacmanTrajectory) -> None:
    num_steps = len(trajectory.actions)

    if len(trajectory.observations) != num_steps + 1:
        raise ValueError("Expected T + 1 observations for T actions")

    for field in ("rewards", "terminated", "truncated"):
        if len(getattr(trajectory, field)) != num_steps:
            raise ValueError(f"Expected T elements in {field}")

    walls = trajectory.observations[0].walls
    num_ghosts = len(trajectory.observations[0].ghost_positions)
    for field, dtype in (("ghost_actions", np.int64), ("ghost_action_mask", np.bool_)):
        value = getattr(trajectory, field)
        if not isinstance(value, np.ndarray) or value.shape != (num_steps, num_ghosts):
            raise ValueError(f"Expected shape (T, num_ghosts) in {field}")
        if value.dtype != dtype:
            raise ValueError(f"Expected {np.dtype(dtype)} dtype in {field}")
    actions, mask = trajectory.ghost_actions, trajectory.ghost_action_mask
    if np.any((actions < 0) | (actions >= len(PacmanAction))):
        raise ValueError("Ghost action indices must lie in [0, 4]")
    if np.any(actions[~mask] != PacmanAction.STOP) or np.any(actions[mask] == PacmanAction.STOP):
        raise ValueError("STOP is reserved for unexecuted ghost actions")
    if np.any(mask[:, 1:] & ~mask[:, :-1]):
        raise ValueError("Executed ghost actions must form a prefix in Berkeley order")
    if np.any(~np.asarray(trajectory.terminated, dtype=np.bool_) & ~mask.all(axis=1)):
        raise ValueError("A nonterminal round must execute every ghost action")
    if any(obs.ghost_positions.shape != (num_ghosts, 2) for obs in trajectory.observations):
        raise ValueError("The number of ghosts must remain unchanged")

    if any(
        not np.array_equal(obs.walls, walls)
        for obs in trajectory.observations
    ):
        raise ValueError("Walls must remain unchanged within a trajectory")


def save_trajectory(
    trajectory: PacmanTrajectory,
    path: str | Path,
) -> None:
    _validate_trajectory(trajectory)

    path = Path(path)
    if not str(path).endswith(".npz"):
        path = Path(str(path) + ".npz")
    path.parent.mkdir(parents=True, exist_ok=True)

    # Exclusive creation protects existing trajectories, including old datasets.
    with path.open("xb") as stream:
        _write_trajectory(trajectory, stream)


def _write_trajectory(trajectory: PacmanTrajectory, stream) -> None:
    observations = trajectory.observations
    np.savez_compressed(
        stream,
        format_version=np.asarray(TRAJECTORY_FORMAT_VERSION, dtype=np.int64),
        ghost_actions=trajectory.ghost_actions,
        ghost_action_mask=trajectory.ghost_action_mask,
        walls=observations[0].walls,
        food=np.stack([obs.food for obs in observations]),
        capsules=np.stack([obs.capsules for obs in observations]),
        pacman_position=np.stack(
            [obs.pacman_position for obs in observations]
        ),
        pacman_direction=np.asarray(
            [obs.pacman_direction for obs in observations],
            dtype=np.int64,
        ),
        ghost_positions=np.stack(
            [obs.ghost_positions for obs in observations]
        ),
        ghost_directions=np.stack(
            [obs.ghost_directions for obs in observations]
        ),
        ghost_scared_timers=np.stack(
            [obs.ghost_scared_timers for obs in observations]
        ),
        legal_actions=np.stack(
            [obs.legal_actions for obs in observations]
        ),
        score=np.asarray(
            [obs.score for obs in observations],
            dtype=np.float64,
        ),
        actions=np.asarray(trajectory.actions, dtype=np.int64),
        rewards=np.asarray(trajectory.rewards, dtype=np.float64),
        terminated=np.asarray(trajectory.terminated, dtype=np.bool_),
        truncated=np.asarray(trajectory.truncated, dtype=np.bool_),
    )


def load_trajectory(path: str | Path) -> PacmanTrajectory:
    with np.load(path, allow_pickle=False) as archive:
        if "format_version" not in archive:
            raise ValueError(f"{path}: legacy trajectory has no recorded ghost actions; recollect data")
        version = archive["format_version"]
        if version.shape != () or version.dtype.kind not in "iu" or int(version) != TRAJECTORY_FORMAT_VERSION:
            raise ValueError(f"{path}: unsupported trajectory format (expected version {TRAJECTORY_FORMAT_VERSION})")
        if not {"ghost_actions", "ghost_action_mask"} <= set(archive.files):
            raise ValueError(f"{path}: missing ghost decision targets; recollect data")
        data = dict(archive)

    num_observations = len(data["pacman_position"])

    walls = data["walls"]
    walls.setflags(write=False)

    observations = [
        PacmanObservation(
            walls=walls,
            food=data["food"][i],
            capsules=data["capsules"][i],
            pacman_position=data["pacman_position"][i],
            pacman_direction=int(data["pacman_direction"][i]),
            ghost_positions=data["ghost_positions"][i],
            ghost_directions=data["ghost_directions"][i],
            ghost_scared_timers=data["ghost_scared_timers"][i],
            legal_actions=data["legal_actions"][i],
            score=float(data["score"][i]),
        )
        for i in range(num_observations)
    ]

    trajectory = PacmanTrajectory(
        observations=observations,
        actions=[PacmanAction(int(action)) for action in data["actions"]],
        rewards=data["rewards"].tolist(),
        terminated=data["terminated"].tolist(),
        truncated=data["truncated"].tolist(),
        ghost_actions=data["ghost_actions"],
        ghost_action_mask=data["ghost_action_mask"],
    )

    _validate_trajectory(trajectory)

    return trajectory
