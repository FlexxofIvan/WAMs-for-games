"""Small engineering campaign reports with explicit coverage and extrapolation."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np


def write_csv(path, rows):
    if not rows:
        return
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(set().union(*(row.keys() for row in rows))))
        writer.writeheader()
        writer.writerows(rows)


def figures(directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    source = directory / "sources"
    previews = directory / "previews"
    output = directory / "figures"
    output.mkdir(exist_ok=True)
    records = [json.loads(p.read_text()) for p in (previews / "evaluations").glob("*.json")]
    tasks = [json.loads(p.read_text()) for p in (source / "risk_tasks").glob("*.json")]
    episodes = [json.loads(p.read_text()) for p in (source / "tasks").glob("*/episode.json")]
    roots = {r["root_id"]: r for r in json.loads((source / "state_bank.json").read_text())["roots"]}
    rows = []
    for record in records:
        ep = record["episode"]
        rows.append(dict(label=record["settings"]["label"], backend=record["backend"],
                         seed=ep["seed"], food_fraction=ep["food_fraction"],
                         native_score=ep["native_score"], turns=ep["turns"], outcome=ep["outcome"],
                         latency_ms=1000*ep["latency_s"]/ep["turns"],
                         wall_seconds=record["wall_seconds"]))
    write_csv(output / "preview_episodes.csv", rows)
    risk_rows = [r for t in tasks for r in t["rows"]]
    write_csv(output / "risk_rows.csv", risk_rows)

    def save(fig, name):
        fig.tight_layout()
        for suffix in ("png", "pdf", "svg"):
            fig.savefig(output / f"{name}.{suffix}", bbox_inches="tight")
        plt.close(fig)

    # Representative averages use source chosen actions, within episodes first.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, source_name in zip(axes, ("ppo", "random")):
        values = defaultdict(list)
        for row in risk_rows:
            root = roots[row["root_id"]]
            if row["source"] == source_name and row["action"] == root["chosen_action"]:
                key = row["backend"], row["continuation"], row["horizon"], root["episode_id"]
                values[key].append(row["risk"])
        for backend in ("wam", "berkeley"):
            for policy in ("uniform", "stochastic", "greedy"):
                horizons = sorted({key[2] for key in values if key[:2] == (backend, policy)})
                means = [np.mean([np.mean(v) for key, v in values.items()
                                  if key[:3] == (backend, policy, horizon)]) for horizon in horizons]
                ax.plot(horizons, means, marker=".", linestyle="--" if backend == "wam" else "-",
                        label=f"{backend}, {policy}")
        ax.set(title=f"{source_name} source, chosen action", xlabel="Horizon (turns)", ylim=(-.03, 1.03))
    axes[0].set_ylabel("Sample death fraction")
    axes[1].legend(fontsize=6)
    fig.suptitle("Development preview, two source episodes per controller")
    save(fig, "risk_horizon")

    # Paired estimates, with finite-sample Wilson intervals on both axes.
    lookup = {(r["root_id"], r["continuation"], r["action"], r["horizon"], r["backend"]): r
              for r in risk_rows}
    def wilson(row):
        n = row["samples"]
        p = row["risk"]
        z = 1.96
        center = (p+z*z/(2*n))/(1+z*z/n)
        half = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
        return center-half, center+half
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    paired = []
    for key, real in lookup.items():
        if key[-1] != "berkeley":
            continue
        learned = lookup.get(key[:-1]+("wam",))
        if learned:
            paired.append((real, learned))
    for ax, horizon in zip(axes, (10, 30)):
        for real, learned in paired:
            if real["horizon"] != horizon:
                continue
            x, y = real["risk"], learned["risk"]
            xlo, xhi = wilson(real)
            ylo, yhi = wilson(learned)
            ax.errorbar(x, y, xerr=[[max(0., x-xlo)], [max(0., xhi-x)]],
                        yerr=[[max(0., y-ylo)], [max(0., yhi-y)]], fmt=".", alpha=.3, capsize=1)
        ax.plot([0, 1], [0, 1], color="black", linewidth=.7)
        ax.set(title=f"H={horizon}, all root/action/policy pairs", xlabel="Berkeley sampled risk",
               ylabel="WAM sampled risk", xlim=(-.05, 1.05), ylim=(-.05, 1.05))
    save(fig, "risk_calibration")

    fig, ax = plt.subplots(figsize=(6, 4))
    for source_name in ("ppo", "random"):
        horizons = sorted({r["horizon"] for r, _ in paired if r["source"] == source_name})
        errors = [np.mean([abs(w["risk"]-r["risk"]) for r, w in paired
                           if r["source"] == source_name and r["horizon"] == h]) for h in horizons]
        ax.plot(horizons, errors, marker=".", label=source_name)
    ax.set(xlabel="Horizon (turns)", ylabel="Mean absolute sampled-risk difference")
    ax.legend()
    save(fig, "backend_error_horizon")

    groups = defaultdict(list)
    for row in rows:
        groups[row["label"], row["backend"]].append(row)
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    labels = []
    for index, (key, values) in enumerate(sorted(groups.items())):
        labels.append("/".join(key))
        for ax, metric in zip(axes, ("food_fraction", "native_score", "turns")):
            points = [v[metric] for v in values]
            ax.scatter([index]*len(points), points, s=12)
            ax.plot([index-.2, index+.2], [np.mean(points)]*2, color="black", linewidth=1)
    for ax, label in zip(axes, ("Ordinary food fraction", "Native score", "Episode turns")):
        ax.set_ylabel(label)
    axes[-1].set_xticks(range(len(labels)), labels, rotation=75, ha="right", fontsize=7)
    axes[0].set_title("Planner previews capped at 120 turns, seed points and means")
    save(fig, "food_score_length")

    fig, ax = plt.subplots(figsize=(10, 6))
    for key, values in sorted(groups.items()):
        x = np.mean([v["latency_ms"] for v in values])
        y = np.mean([v["food_fraction"] for v in values])
        ax.scatter(x, y, s=18)
        ax.annotate("/".join(key), (x, y), fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax.set(xlabel="Measured planning latency (ms/decision)", ylabel="Mean food fraction",
           title="120-turn development previews, two seeds per configuration")
    ax.set_xscale("log")
    save(fig, "food_latency")

    estimates = []
    for key, values in sorted(groups.items()):
        turns = sum(v["turns"] for v in values)
        planning = sum(v["latency_ms"]*v["turns"]/1000 for v in values)
        wall = sum(v["wall_seconds"] for v in values)
        estimates.append(dict(configuration="/".join(key), preview_turns=turns,
                              observed_wall_seconds=wall, planning_seconds=planning,
                              projected_50x1000_turn_wall_hours=wall/turns*50000/3600,
                              projected_100x1000_turn_wall_hours=wall/turns*100000/3600))
    write_csv(output / "runtime_estimates.csv", estimates)
    risk_time = sum(t["wall_seconds"] for t in tasks)
    transitions = sum(t["active_transitions"] for t in tasks)
    sample_count = sum(len(t["samples"]) for t in tasks)
    # This scaling retains measured early-termination frequency and the serial implementation.
    timing = dict(risk_task_seconds=risk_time, risk_transitions=transitions,
                  risk_replica_trajectories=sample_count,
                  risk_transitions_per_second=transitions/risk_time if risk_time else None,
                  risk_40roots_128replicas_hours=risk_time*40/max(1,len(roots))*128/8/3600,
                  caveats=["linear extrapolation from development data",
                           "risk projection keeps the observed legal-action count and early-stop distribution",
                           "planner projection assumes 1000 turns for every episode",
                           "two seeds cannot estimate performance reliably",
                           "serial CPU rates do not predict optimized CUDA or multiprocessing rates"])
    (output / "runtime_summary.json").write_text(json.dumps(timing, indent=2)+"\n")
    index = dict(figures=[p.name for p in sorted(output.glob("*.png"))],
                 source_episodes=len(episodes), planner_episodes=len(records),
                 roots=len(roots), risk_tasks=len(tasks), risk_samples=sample_count)
    (directory / "artifact_index.json").write_text(json.dumps(index, indent=2)+"\n")
    return index
