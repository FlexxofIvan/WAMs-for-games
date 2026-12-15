"""Summarize one matched JSONL experiment, pairing scores by Berkeley seed."""

import json
from pathlib import Path
import sys

import numpy as np


def summarize(path):
    groups = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = (row["method"], row["policy"], row["value"], row["planning_reward"],
               row["horizon"], row["budget"], row["repeats"], row["gamma"],
               (row["checkpoint"] or {}).get("sha256"))
        episodes = groups.setdefault(key, {})
        seed = row["environment_seed"]
        if seed in episodes:
            raise ValueError(f"Duplicate episode for {key}, seed {seed}")
        episodes[seed] = row

    direct = [episodes for key, episodes in groups.items() if key[0] == "direct"]
    if len(direct) > 1:
        raise ValueError("Expected one direct PPO baseline")

    for key, episodes in groups.items():
        seeds = sorted(episodes)
        scores = np.array([episodes[s]["score"] for s in seeds])
        result = dict(configuration=key, n=len(scores), mean=scores.mean(), median=np.median(scores))
        for field in ("win", "planning_ms", "wall_seconds", "active_per_decision", "allocated_per_decision"):
            result[field] = np.mean([row[field] for row in episodes.values()])

        if direct and key[0] != "direct":
            baseline = direct[0]
            if episodes.keys() != baseline.keys():
                raise ValueError("Incomplete seed pairing")
            differences = scores - [baseline[s]["score"] for s in seeds]
            result["mean_delta"] = differences.mean()
            if len(seeds) > 1:
                samples = np.random.default_rng(42).choice(differences, (10000, len(seeds)))
                result["delta_ci95"] = np.percentile(samples.mean(axis=1), [2.5, 97.5]).tolist()
        print(json.dumps(result))


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
