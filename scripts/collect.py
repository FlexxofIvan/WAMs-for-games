import argparse
import random
import sys
from collections import Counter
from importlib.resources import files
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

BERKELEY = files("pacman_wam").joinpath("third_party", "multiagent")

if str(BERKELEY) not in sys.path:
    sys.path.insert(0, str(BERKELEY))


from ghostAgents import DirectionalGhost
from layout import Layout
from multiAgents import ReflexAgent
from pacman import GameState

from pacman_wam.data.pacman.action import PacmanAction
from pacman_wam.data.pacman.collection import (
    advance_with_ghost_actions,
    capsule_pacman_action,
    count_ghost_decisions,
)
from pacman_wam.data.pacman.observation import PacmanObservation
from pacman_wam.data.pacman.serialization import (
    load_trajectory,
    save_trajectory,
)
from pacman_wam.data.pacman.trajectory import PacmanTrajectory


def collect_trajectory(
    layout: Layout,
    num_ghosts: int,
    max_steps: int,
    epsilon: float,
    prob_attack: float = 0.8,
    prob_scared_flee: float = 0.8,
    pacman_policy: str = "reflex",
) -> PacmanTrajectory:
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    if not 0 <= num_ghosts <= layout.getNumGhosts():
        raise ValueError("Invalid number of ghosts")
    if not all(0 <= value <= 1 for value in (epsilon, prob_attack, prob_scared_flee)):
        raise ValueError("Policy probabilities must lie in [0, 1]")
    if pacman_policy not in ("reflex", "capsules"):
        raise ValueError("Unknown Pac-Man policy")
    pacman = ReflexAgent()

    ghosts = [
        DirectionalGhost(i + 1, prob_attack=prob_attack, prob_scaredFlee=prob_scared_flee)
        for i in range(num_ghosts)
    ]

    state = GameState()
    state.initialize(layout, num_ghosts)
    visits = Counter()

    trajectory = PacmanTrajectory(
        observations=[PacmanObservation.from_state(state)],
        actions=[],
        rewards=[],
        terminated=[],
        truncated=[],
        ghost_actions=np.empty((0, num_ghosts), dtype=np.int64),
        ghost_action_mask=np.empty((0, num_ghosts), dtype=np.bool_),
    )
    recorded_actions = []
    recorded_masks = []

    for step in range(max_steps):
        visits[state.getPacmanPosition()] += 1
        if random.random() < epsilon:
            action = random.choice(state.getLegalActions(0))
        elif pacman_policy == "capsules":
            action = capsule_pacman_action(state, visits)
        else:
            action = pacman.getAction(state)

        previous_score = state.getScore()

        state, ghost_actions, ghost_action_mask = advance_with_ghost_actions(state, action, ghosts)
        recorded_actions.append(ghost_actions)
        recorded_masks.append(ghost_action_mask)

        reward = state.getScore() - previous_score

        terminated = state.isWin() or state.isLose()
        truncated = step + 1 == max_steps and not terminated

        trajectory.actions.append(
            PacmanAction.from_berkeley(action)
        )
        trajectory.observations.append(
            PacmanObservation.from_state(state)
        )
        trajectory.rewards.append(float(reward))
        trajectory.terminated.append(terminated)
        trajectory.truncated.append(truncated)

        # Berkeley retains every simulated successor for search diagnostics.
        # Collection does not use this set; release references after each round.
        GameState.getAndResetExplored()

        if terminated or truncated:
            break

    trajectory.ghost_actions = np.stack(recorded_actions)
    trajectory.ghost_action_mask = np.stack(recorded_masks)
    return trajectory


def main(argv: list[str] | None = None) -> None:
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=Path, help="YAML collection parameters; CLI flags override them")
    config_args, cli_args = config_parser.parse_known_args(argv)
    parser = argparse.ArgumentParser(parents=[config_parser])

    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--num-ghosts", type=int, default=4)
    parser.add_argument("--num-episodes", type=int, required=True)
    parser.add_argument("--min-episodes", type=int, default=1,
                        help="Minimum number of complete episodes before stopping at the scared target")
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--epsilon", type=float, default=0.2)
    parser.add_argument("--pacman-policy", choices=("reflex", "capsules"), default="reflex")
    parser.add_argument("--prob-attack", type=float, default=0.8)
    parser.add_argument("--prob-scared-flee", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="Validate parameters and output path without collection")
    parser.add_argument("--base-dataset", type=Path, nargs="+",
                        help="Existing train directories, read only; included in combined decision counts")
    parser.add_argument("--min-scared-fraction", type=float,
                        help="Stop after a complete episode when combined valid scared fraction is reached; "
                             "--num-episodes is the collection cap")

    # Feed YAML values through argparse as defaults, retaining its type,
    # choice and required-argument validation. Explicit CLI values come last.
    defaults = []
    if config_args.config is not None:
        values = OmegaConf.to_container(OmegaConf.load(config_args.config), resolve=True)
        if not isinstance(values, dict) or "config" in values:
            parser.error("Collection config must be a mapping of collection arguments")
        for key, value in values.items():
            if value is not None:
                defaults.append("--" + key.replace("_", "-"))
                defaults.extend(str(v) for v in (value if isinstance(value, list) else [value]))
    args = parser.parse_args(defaults + cli_args)

    if args.num_episodes < 1:
        parser.error("--num-episodes must be positive")
    if not 1 <= args.min_episodes <= args.num_episodes:
        parser.error("--min-episodes must be between 1 and --num-episodes")

    if args.max_steps < 1:
        parser.error("--max-steps must be positive")

    if not 0 <= args.epsilon <= 1:
        parser.error("--epsilon must be in [0, 1]")
    if not 0 <= args.prob_attack <= 1 or not 0 <= args.prob_scared_flee <= 1:
        parser.error("Ghost policy probabilities must be in [0, 1]")
    if args.min_scared_fraction is not None:
        if not 0 < args.min_scared_fraction <= 1:
            parser.error("--min-scared-fraction must be in (0, 1]")

    random.seed(args.seed)

    layout = Layout(args.layout.read_text().splitlines())

    if not 0 <= args.num_ghosts <= layout.getNumGhosts():
        parser.error("Invalid number of ghosts for this layout")

    if any(args.output.glob("episode_*.npz")):
        raise FileExistsError(
            f"Output directory already contains trajectories: "
            f"{args.output}"
        )
    if args.dry_run:
        print(f"Validated collection: {args.output}", flush=True)
        return
    args.output.mkdir(parents=True, exist_ok=True)

    total_steps = 0
    total_valid = total_scared = 0
    if args.base_dataset is not None:
        paths = []
        for directory in args.base_dataset:
            found = sorted(directory.glob("episode_*.npz"))
            if not found:
                raise ValueError(f"No trajectories found in {directory}")
            paths.extend(found)
        if len({p.resolve() for p in paths}) != len(paths):
            raise ValueError("Base datasets must not contain duplicate files")
        for index, path in enumerate(paths):
            trajectory = load_trajectory(path)
            if (len(trajectory.observations[0].ghost_positions) != args.num_ghosts
                    or not np.array_equal(trajectory.observations[0].walls, np.asarray(layout.walls.data).T)):
                raise ValueError(f"Base trajectory layout/ghost count mismatch: {path}")
            valid, scared = count_ghost_decisions(trajectory)
            total_valid += valid
            total_scared += scared
            if (index + 1) % 1000 == 0:
                print(f"Counted base episodes: {index + 1}/{len(paths)}", flush=True)
        print(f"Base: valid={total_valid}, scared={total_scared}, "
              f"scared fraction={total_scared / total_valid if total_valid else 0:.4%}", flush=True)

    for episode in range(args.num_episodes):
        if (episode >= args.min_episodes and args.min_scared_fraction is not None and total_valid
                and total_scared / total_valid >= args.min_scared_fraction):
            break
        trajectory = collect_trajectory(
            layout=layout,
            num_ghosts=args.num_ghosts,
            max_steps=args.max_steps,
            epsilon=args.epsilon,
            prob_attack=args.prob_attack,
            prob_scared_flee=args.prob_scared_flee,
            pacman_policy=args.pacman_policy,
        )

        save_trajectory(
            trajectory,
            args.output / f"episode_{episode:06d}.npz",
        )

        num_steps = len(trajectory.actions)
        total_steps += num_steps
        valid, scared = count_ghost_decisions(trajectory)
        total_valid += valid
        total_scared += scared

        print(
            f"Episode {episode + 1}/{args.num_episodes} | "
            f"Steps: {num_steps} | "
            f"Reward: {sum(trajectory.rewards):.1f} | "
            f"Total steps: {total_steps} | "
            f"Episode valid/scared: {valid}/{scared} | "
            f"Combined valid/scared: {total_valid}/{total_scared} | "
            f"Scared fraction: {total_scared / total_valid if total_valid else 0:.4%}",
            flush=True,
        )
    if (args.min_scared_fraction is not None and (not total_valid
            or total_scared / total_valid < args.min_scared_fraction)):
        raise RuntimeError("Collection cap reached before the required combined valid scared fraction; "
                           "all collected episodes were preserved, target was not reached")


if __name__ == "__main__":
    main()
