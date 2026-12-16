"""Offline figures and tables for one bounded hypothesis job."""
import csv
import json
from collections import defaultdict
import numpy as np


def table(path, rows):
    if not rows:
        return
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(set().union(*(row.keys() for row in rows))))
        writer.writeheader()
        writer.writerows(rows)


def report(directory, profile):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = directory / "data"
    output = directory / "figures"
    output.mkdir(exist_ok=True)
    records = [json.loads(p.read_text()) for p in (data / "evaluations").glob("*.json")]
    risks = [row for p in (data / "risk_tasks").glob("*.json") for row in json.loads(p.read_text())["rows"]]
    if profile["name"] == "actor_critic":
        # Reuse actual PPO episodes with matching seeds and execution limit.
        # These were collected by the preceding risk job using the same checkpoint.
        source = directory.parent / "risk_horizon" / "data"
        seeds = range(profile["seed_start"], profile["seed_start"] + profile["episodes_per_controller"])
        for path in (source / "tasks").glob("*/episode.json"):
            episode = json.loads(path.read_text())
            if episode["controller"] == "ppo" and episode["seed"] in seeds:
                episode = dict(episode, trace_data_root=str(source))
                records.append(dict(settings=dict(label="direct_ppo"), backend="none",
                                    episode=episode, wall_seconds=None))


    def save(fig, name):
        fig.tight_layout()
        for suffix in ("png", "pdf", "svg"):
            path = output / f"{name}.{suffix}"
            if not path.exists():
                fig.savefig(path, bbox_inches="tight")
        plt.close(fig)

    if records:
        rows = []
        groups = defaultdict(list)
        for record in records:
            episode = record["episode"]
            label = record["settings"]["label"]
            row = dict(configuration=label, backend=record["backend"], **episode,
                       wall_seconds=record["wall_seconds"])
            rows.append(row)
            groups[label].append(row)
        table(output / "episodes.csv", rows)
        labels = sorted(groups)
        fig, axes = plt.subplots(3, 1, figsize=(max(7, len(labels)*1.1), 9), sharex=True)
        for ax, metric in zip(axes, ("food_fraction", "native_score", "turns")):
            for index, label in enumerate(labels):
                values = [row[metric] for row in groups[label]]
                # Plot every seed, preserving the small-sample limitations visibly.
                ax.scatter(np.linspace(index-.13, index+.13, len(values)), values, s=12, color="tab:blue")
                ax.plot([index-.2, index+.2], [np.mean(values)]*2, color="black", linewidth=1)
            ax.set_ylabel(metric.replace("_", " "))
        axes[-1].set_xticks(range(len(labels)), labels, rotation=65, ha="right", fontsize=8)
        axes[0].set_title(f'{profile["name"]}: seed points and means, {profile["turn_limit"]}-turn limit')
        save(fig, "food_score_length")
        fig, ax = plt.subplots(figsize=(8, 5))
        summary = []
        for label in labels:
            values = groups[label]
            latency = [1000*row["latency_s"]/row["turns"] for row in values]
            food = [row["food_fraction"] for row in values]
            ax.scatter(np.mean(latency), np.mean(food), label=label)
            summary.append(dict(configuration=label, episodes=len(values),
                                mean_food_fraction=float(np.mean(food)),
                                mean_native_score=float(np.mean([r["native_score"] for r in values])),
                                mean_turns=float(np.mean([r["turns"] for r in values])),
                                mean_latency_ms=float(np.mean(latency)),
                                wins=sum(r["outcome"] == "win" for r in values),
                                losses=sum(r["outcome"] == "loss" for r in values),
                                truncations=sum(r["outcome"] == "truncation" for r in values),
                                wall_seconds=(sum(r["wall_seconds"] for r in values)
                                              if all(r["wall_seconds"] is not None for r in values) else None)))
        ax.set(xlabel="Mean planning latency (ms/decision)", ylabel="Mean ordinary food fraction")
        ax.legend(fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")
        save(fig, "food_latency")
        table(output / "summary.csv", summary)
    if risks:
        table(output / "risk.csv", risks)
        bank = json.loads((data / "state_bank.json").read_text())["roots"]
        roots = {root["root_id"]: root for root in bank}
        table(output / "root_support.csv", [dict(source=r["source"], episode_id=r["episode_id"],
                  root_id=r["root_id"], food_stage=r.get("food_stage"), turn=r["turn"]) for r in bank])
        values = defaultdict(list)
        for row in risks:
            root = roots[row["root_id"]]
            if row["action"] == root["chosen_action"]:
                key = row["source"], row["backend"], row["continuation"], row["horizon"], root["episode_id"]
                values[key].append(row["risk"])
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for source, ax in zip(("ppo", "random"), axes):
            for backend in ("wam", "berkeley"):
                for policy in ("uniform", "stochastic", "greedy"):
                    prefix = source, backend, policy
                    horizons = sorted({key[3] for key in values if key[:3] == prefix})
                    means = [np.mean([np.mean(v) for key, v in values.items() if key[:4] == (*prefix, h)])
                             for h in horizons]
                    ax.plot(horizons, means, marker=".", linestyle="--" if backend == "wam" else "-",
                            label=f"{backend}/{policy}")
            ax.set(title=source+" source, chosen action", xlabel="Horizon (turns)", ylim=(-.03,1.03))
        axes[0].set_ylabel("Sample death fraction, episode-weighted")
        axes[1].legend(fontsize=7)
        save(fig, "risk_horizon")
    return dict(planner_episodes=len(records), risk_rows=len(risks),
                figures=[p.name for p in sorted(output.glob("*.png"))],
                limitations=["exploratory development data",
                             "seed points and means do not establish causal effects",
                             "spatial strategy, selection optimism and reviewed behavior analyses remain incomplete"])
