"""Run the proposed matched-budget comparisons, checkpointing each episode."""

import csv
import json
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import torch

from pacman_sampling.evaluation import run_episode, summarize_scores
from pacman_sampling.rollout import Config


def configurations():
    base = Config(horizon=10, budget=96, elite_fraction=0.25)
    yield "random", base
    for repeats in (1, 3, 6):
        yield "shooting", replace(base, repeats=repeats)
    yield "mc", base
    for iterations in (2, 4):
        for repeats in (1, 3):
            yield "cem", replace(base, iterations=iterations, repeats=repeats)

    for horizon, budget in ((5, 192), (10, 96), (15, 64), (20, 48), (30, 32)):
        for method in ("shooting", "mc", "cem"):
            yield method, replace(base, horizon=horizon, budget=budget)

    for budget in (24, 48, 96, 192, 384):
        for method in ("shooting", "mc", "cem"):
            yield method, replace(base, budget=budget)


def main():
    directory = Path("results/planned_comparisons_0_99")
    directory.mkdir(parents=True, exist_ok=True)
    records_path = directory / "episodes.csv"
    completed = set()
    groups = {}
    if records_path.exists():
        with records_path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                key = (row["method"], int(row["horizon"]), int(row["budget"]),
                       int(row["repeats"]), int(row["iterations"]), int(row["seed"]))
                if key in completed:
                    raise ValueError(f"Duplicate episode {key}")
                completed.add(key)
                row["score"] = float(row["score"])
                row["win"] = row["win"] == "True"
                row["length"] = int(row["length"])
                row["seed"] = int(row["seed"])
                row["wall_seconds"] = float(row["wall_seconds"])
                groups.setdefault(key[:-1], []).append(row)

    torch.set_num_threads(1)
    started = perf_counter()
    seen = set()
    with records_path.open("a", newline="", buffering=1) as stream:
        writer = None
        for method, config in configurations():
            key = (method, config.horizon, config.budget,
                   config.repeats, config.iterations)
            if key in seen:
                continue
            seen.add(key)
            print(f"Starting {key}", flush=True)
            for seed in range(100):
                if (*key, seed) in completed:
                    continue
                row = run_episode(method, replace(config, seed=seed))
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=row)
                    if stream.tell() == 0:
                        writer.writeheader()
                writer.writerow(row)
                stream.flush()
                groups.setdefault(key, []).append(row)
                print(f"{key} seed={seed} score={row['score']} length={row['length']}", flush=True)
            summary = summarize_scores(groups[key])
            print(json.dumps(summary), flush=True)

    print(f"Completed {len(seen)} configurations in {perf_counter() - started:.1f} seconds", flush=True)


if __name__ == "__main__":
    main()
