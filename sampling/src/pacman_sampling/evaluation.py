"""Common Berkeley evaluation interface."""

import argparse
from collections import deque
import csv
import json
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import torch
from pacman_wam.envs.berkeley import BerkeleyEnv

from .planners import PLANNERS
from .rewards import REWARDS, reward_metadata
from .rollout import Config, Reward, Value, zero_value
from .position_value import PositionValue


def run_episode(
    method: str,
    config: Config,
    *,
    max_steps: int = 1000,
    render: bool = False,
    reward_fn: Reward | None = None,
    diagnostics: Path | None = None,
    terminal_value: Value = zero_value,
    planner_factory=None,
    environment_seed: int | None = None,
) -> dict:
    """Return one flat record with configuration, outcomes and decision costs."""
    if diagnostics is not None and method != "mc":
        raise ValueError("Per-action diagnostics currently support MC only")
    if diagnostics is not None:
        diagnostics.mkdir(parents=True, exist_ok=True)
        diagnostic_path = diagnostics / f"{method}_seed{config.seed}.json"
        if diagnostic_path.exists():
            raise FileExistsError(diagnostic_path)
    recent_decisions = deque(maxlen=15)
    started = perf_counter()
    env = BerkeleyEnv(max_episode_steps=max_steps)
    agent = None
    planning_seconds = 0.0
    active_transitions = 0
    allocated_transitions = 0
    try:
        # The WAM uses the global PyTorch RNG for ghost transitions.
        torch.manual_seed(config.seed)
        factory = planner_factory or PLANNERS[method]
        agent = factory(config, reward_fn=reward_fn, terminal_value=terminal_value)
        agent.collect_diagnostics = diagnostics is not None
        state, info = env.reset(seed=config.seed if environment_seed is None else environment_seed)
        initial_food = int(state["map"][:, 1].bool().sum().item())
        if render:
            env.render()

        for step in range(max_steps):
            if torch.device(config.device).type == "cuda":
                torch.cuda.synchronize(config.device)
            before = perf_counter()
            action = agent.plan(
                state, info["action_mask"], remaining_steps=max_steps - step
            )
            if torch.device(config.device).type == "cuda":
                torch.cuda.synchronize(config.device)
            planning_seconds += perf_counter() - before
            active_transitions += agent.active_transitions
            allocated_transitions += agent.allocated_transitions
            if diagnostics is not None:
                # Manhattan distance ignores walls. Scared ghosts are excluded.
                distances = (state["positions"][:, 1:] - state["positions"][:, :1]).abs().sum(-1)
                dangerous = state["scared_timers"] <= 0
                nearest = distances[dangerous].min().item() if dangerous.any() else None
                recent_decisions.append({
                    "turn": step + 1,
                    "position": state["positions"][0, 0].tolist(),
                    "food_remaining": int(state["map"][:, 1].bool().sum().item()),
                    "nearest_dangerous_ghost_manhattan": nearest,
                    "selected_action": action,
                    "actions": agent.diagnostics,
                })
            state, _, terminated, truncated, info = env.step(action)
            if render:
                env.render()
            if (terminated | truncated).item():
                break

        length = step + 1
        # Berkeley wins when the final food is consumed. Truncation is separate.
        win = bool(terminated.item() and not state["map"][:, 1].bool().any())
        reward_info = reward_metadata(None if method == "random" else reward_fn)
        food_remaining = int(state["map"][:, 1].bool().sum().item())
        food_collected = initial_food - food_remaining
        record = {
            "initial_food": initial_food,
            "food_remaining": food_remaining,
            "food_collected": food_collected,
            "food_fraction": food_collected / initial_food,
            "terminal_value": type(terminal_value).__name__ if isinstance(terminal_value, PositionValue)
            else getattr(terminal_value, "__name__", type(terminal_value).__name__),
            "position_penalty": terminal_value.penalty if isinstance(terminal_value, PositionValue) else None,
            "method": method,
            "planning_reward": reward_info["name"],
            "reward_parameters": json.dumps(reward_info["parameters"], sort_keys=True),
            **asdict(agent.config),
            "max_steps": max_steps,
            "score": float(info["episode_return"].item()),
            "win": win,
            "terminated": bool(terminated.item()),
            "truncated": bool(truncated.item()),
            "length": length,
            "planning_ms": 1000 * planning_seconds / length,
            "active_per_decision": active_transitions / length,
            "allocated_per_decision": allocated_transitions / length,
            "active_transitions": active_transitions,
            "allocated_transitions": allocated_transitions,
        }
    finally:
        if agent is not None and hasattr(agent, "wam"):
            agent.wam.close()
        env.close()
    record["wall_seconds"] = perf_counter() - started
    if diagnostics is not None:
        with diagnostic_path.open("x") as stream:
            json.dump({"episode": record, "last_decisions": list(recent_decisions)}, stream, indent=2)
    return record


def run_seeds(
    method: str,
    config: Config,
    seeds: list[int],
    *,
    max_steps: int = 1000,
    render: bool = False,
    reward_fn: Reward | None = None,
    diagnostics: Path | None = None,
    terminal_value: Value = zero_value,
) -> list[dict]:
    """Evaluate the same method and settings once per seed, in input order."""
    return [
        run_episode(
            method,
            replace(config, seed=seed),
            max_steps=max_steps,
            render=render,
            reward_fn=reward_fn,
            diagnostics=diagnostics,
            terminal_value=terminal_value,
        )
        for seed in seeds
    ]


def summarize_scores(records: list[dict]) -> dict:
    """Describe episode scores, using sample standard deviation (n - 1)."""
    scores = torch.tensor([row["score"] for row in records], dtype=torch.float64)
    quartiles = scores.quantile(torch.tensor([0.25, 0.5, 0.75], dtype=scores.dtype))
    count = len(records)
    return {
        "method": records[0]["method"],
        "episodes": count,
        "seeds": [row["seed"] for row in records],
        "scores": scores.tolist(),
        "score_mean": scores.mean().item(),
        "score_std": scores.std().item() if count > 1 else None,
        "score_min": scores.min().item(),
        "score_q25": quartiles[0].item(),
        "score_median": quartiles[1].item(),
        "score_q75": quartiles[2].item(),
        "score_max": scores.max().item(),
        "win_rate": sum(row["win"] for row in records) / count,
        "length_mean": sum(row["length"] for row in records) / count,
        "wall_seconds_total": sum(row["wall_seconds"] for row in records),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=PLANNERS, required=True)
    parser.add_argument(
        "--seeds", type=int, nargs="+",
        help="Evaluate one episode per listed seed and print score statistics",
    )
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--reward", choices=REWARDS, default="native")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--diagnostics", type=Path, help="Directory for MC last-15-decision JSON logs")
    parser.add_argument("--output", type=Path, help="Save per-episode records to a new CSV")
    parser.add_argument("--value", choices=["zero", "position"], default="zero")
    parser.add_argument("--position-penalty", type=float, default=10.0)
    defaults = Config()
    for name, value in vars(defaults).items():
        parser.add_argument("--" + name.replace("_", "-"), type=type(value), default=value)

    args = vars(parser.parse_args())
    output = args.pop("output")
    seeds = args.pop("seeds")
    method = args.pop("method")
    max_steps = args.pop("max_steps")
    render = args.pop("render")
    diagnostics = args.pop("diagnostics")
    reward_fn = REWARDS[args.pop("reward")]
    torch.set_num_threads(1)

    if output is not None and output.exists():
        raise FileExistsError(output)

    value_name = args.pop("value")
    position_penalty = args.pop("position_penalty")
    terminal_value = PositionValue(position_penalty) if value_name == "position" else zero_value
    config = Config(**args)
    if seeds is None:
        records = [run_episode(
            method, config, max_steps=max_steps, render=render, reward_fn=reward_fn, diagnostics=diagnostics, terminal_value=terminal_value
        )]
        result = records[0]
    else:
        records = run_seeds(
            method, config, seeds, max_steps=max_steps, render=render, reward_fn=reward_fn, diagnostics=diagnostics, terminal_value=terminal_value
        )
        result = summarize_scores(records)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0])
            writer.writeheader()
            writer.writerows(records)
    print(json.dumps(result, indent=2))
