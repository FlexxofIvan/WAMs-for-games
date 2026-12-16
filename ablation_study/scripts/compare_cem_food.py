"""Replay the December CEM study and test its nearest-food and inactivity variants."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
import hashlib
import json
from pathlib import Path
import shutil
import sys
import traceback

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SAMPLING = ROOT.parent / "sampling"
sys.path[:0] = [str(ROOT.parent / "src"), str(SAMPLING / "src")]
from pacman_sampling.evaluation import run_episode
from pacman_sampling.position_value import PositionAndNearestFoodValue
from pacman_sampling.rewards import exploration_reward
from pacman_sampling.rollout import Config, zero_value

OLD = SAMPLING / "results/mc_cem_h5_20261214_023057"
VARIANTS = {"baseline": (False, 2.), "nearest": (True, 2.),
            "no_wait_cost": (False, 0.), "both": (True, 0.)}
SEEDS = range(20)


def episode(label, seed):
    nearest, cost = VARIANTS[label]
    config = Config(seed=seed, horizon=5, budget=192, repeats=1, gamma=1.,
                    iterations=2, elite_fraction=1/3, smoothing=.7, device="cpu")
    # Match the archived exploration reward, whose constants differ from current defaults.
    reward = partial(exploration_reward, food_reward=20., ghost_reward=400., win_reward=500.,
                     inactivity_penalty=cost, turn_penalty=1., death_penalty=50.,
                     early_death_penalty=1000., reversal_only=False)
    value = PositionAndNearestFoodValue(penalty=10., food_weight=1.) if nearest else zero_value
    row = run_episode("cem", config, max_steps=1000, reward_fn=reward, terminal_value=value)
    return dict(variant=label, food_weight=1. if nearest else 0., **row)


def table(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run(out):
    torch.set_num_threads(1)
    shutil.copyfile(__file__, out / Path(__file__).name)
    files = [OLD / "episodes.csv", OLD / "rewards_snapshot.py", OLD / "settings.json",
             ROOT.parent / "src/pacman_wam/envs/berkeley.py", *sorted((SAMPLING / "src/pacman_sampling").glob("*.py"))]
    metadata = dict(variants=VARIANTS, seeds=list(SEEDS), workers=8, threads=1,
                    torch=torch.__version__, numpy=np.__version__, bootstrap_seed=42,
                    bootstrap_samples=10000, source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (out / "settings.json").write_text(json.dumps(metadata, indent=2))
    with (OLD / "episodes.csv").open() as stream:
        old = {int(r["seed"]): r for r in csv.DictReader(stream)
               if r["method"] == "cem" and r["planning_reward"] == "exploration"}
    assert sorted(old) == list(SEEDS)
    records = {}
    with ProcessPoolExecutor(max_workers=8, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        jobs = [pool.submit(episode, label, seed) for seed in SEEDS for label in VARIANTS]
        for job in as_completed(jobs):
            row = job.result()
            key = row["variant"], row["seed"]
            assert key not in records
            records[key] = row
            (out / ("%s_%02d.json" % key)).write_text(json.dumps(row, allow_nan=False))
            print(len(records), *key, row["score"], flush=True)
    rows = [records[label, seed] for label in VARIANTS for seed in SEEDS]
    table(out / "episodes.csv", rows)
    checks = ("score", "length", "active_transitions", "allocated_transitions")
    mismatches = [s for s in SEEDS if any(records["baseline", s][k] != float(old[s][k]) for k in checks)]
    assert all(r["initial_food"] == 229 and 0 <= r["food_collected"] <= 229 and
               (r["terminated"] or r["truncated"]) for r in rows)
    draws = np.random.default_rng(42).integers(20, size=(10000, 20))
    stats = []
    for metric, scale in (("score", 1), ("food_fraction", 100), ("length", 1), ("planning_ms", 1)):
        values = {label: np.array([records[label, s][metric] for s in SEEDS])*scale for label in VARIANTS}
        for label, x in values.items():
            delta = x - values["baseline"]
            low, high = np.quantile(delta[draws].mean(axis=1), [.025, .975])
            stats.append(dict(variant=label, metric=metric, scale=scale, mean=x.mean(), median=np.median(x),
                              paired_change=delta.mean(), low=low, high=high, improved=int((delta>0).sum())))
    table(out / "statistics.csv", stats)
    result = dict(episodes=len(rows), baseline_mismatch_seeds=mismatches, checked_fields=checks,
                  wins={label:sum(records[label,s]["win"] for s in SEEDS) for label in VARIANTS})
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    out.mkdir(exist_ok=False)
    try:
        run(out)
    except BaseException:
        (out / "failure.txt").write_text(traceback.format_exc())
        raise
