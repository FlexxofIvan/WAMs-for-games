"""Common Berkeley evaluation interface."""

import argparse
import csv
import json
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import torch
from pacman_wam.envs.berkeley import BerkeleyEnv

from .planners import PLANNERS
from .rewards import REWARDS
from .rollout import Config, Reward


def run_episode(
    method: str,
    config: Config,
    *,
    max_steps: int = 1000,
    render: bool = False,
    reward_fn: Reward | None = None,
) -> dict:
    """Return one flat record with configuration, outcomes and decision costs."""
    started = perf_counter()
    env = BerkeleyEnv(max_episode_steps=max_steps)
    agent = None
    planning_seconds = 0.0
    active_transitions = 0
    allocated_transitions = 0
    try:
        # The WAM uses the global PyTorch RNG for ghost transitions.
        torch.manual_seed(config.seed)
        agent = PLANNERS[method](config, reward_fn=reward_fn)
        state, info = env.reset(seed=config.seed)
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
            state, _, terminated, truncated, info = env.step(action)
            if render:
                env.render()
            if (terminated | truncated).item():
                break

        length = step + 1
        # Berkeley wins when the final food is consumed. Truncation is separate.
        win = bool(terminated.item() and not state["map"][:, 1].bool().any())
        record = {
            "method": method,
            "planning_reward": getattr(reward_fn, "__name__", type(reward_fn).__name__)
            if reward_fn is not None and method != "random" else "native",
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
    return record



def run_seeds(
    method: str,
    config: Config,
    seeds: list[int],
    *,
    max_steps: int = 1000,
    render: bool = False,
    reward_fn: Reward | None = None,
) -> list[dict]:
    """Evaluate the same method and settings once per seed, in input order."""
    return [
        run_episode(
            method,
            replace(config, seed=seed),
            max_steps=max_steps,
            render=render,
            reward_fn=reward_fn,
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


def run_comparison(output: Path) -> None:
    """Write the 30-episode CPU pilot to a new CSV without overwriting results."""
    raise NotImplementedError("The comparison runner is not implemented yet")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--method", choices=PLANNERS)
    mode.add_argument("--comparison", type=Path, metavar="CSV")
    parser.add_argument(
        "--seeds", type=int, nargs="+",
        help="Evaluate one episode per listed seed and print score statistics",
    )
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--reward", choices=REWARDS, default="native")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--output", type=Path, help="Save per-episode records to a new CSV")
    defaults = Config()
    for name, value in vars(defaults).items():
        parser.add_argument("--" + name.replace("_", "-"), type=type(value), default=value)

    args = vars(parser.parse_args())
    comparison = args.pop("comparison")
    output = args.pop("output")
    seeds = args.pop("seeds")
    method = args.pop("method")
    max_steps = args.pop("max_steps")
    render = args.pop("render")
    reward_fn = REWARDS[args.pop("reward")]
    torch.set_num_threads(1)
    if comparison is not None:
        run_comparison(comparison)
        return

    if output is not None and output.exists():
        raise FileExistsError(output)

    config = Config(**args)
    if seeds is None:
        records = [run_episode(
            method, config, max_steps=max_steps, render=render, reward_fn=reward_fn
        )]
        result = records[0]
    else:
        records = run_seeds(
            method, config, seeds, max_steps=max_steps, render=render, reward_fn=reward_fn
        )
        result = summarize_scores(records)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0])
            writer.writeheader()
            writer.writerows(records)
    print(json.dumps(result, indent=2))
