"""Compare completed CPU controller results with deduplicated episode support."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil

os.environ.setdefault("MPLCONFIGDIR", "/tmp/pacman-ablation-matplotlib")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
SEED = 4141
BOOTSTRAPS = 5000
GROUPS = [
    ("Direct PPO", "#87569a", [("direct_ppo", "Direct greedy PPO")]),
    ("Actor / critic", "#2878b5", [("mc_base", "MC · uniform / zero"), ("actor", "MC · PPO / zero"),
      ("critic", "MC · uniform / critic"), ("actor_critic", "MC · PPO / critic")]),
    ("Candidate search", "#42946c", [("shooting_base", "Shooting · R=1"), ("shooting_R2", "Shooting · R=2"),
      ("shooting_R4", "Shooting · R=4"), ("shooting_R8", "Shooting · R=8"),
      ("cem_base", "CEM · R=1"), ("cem_R2", "CEM · R=2")]),
    ("Food attraction", "#df8a30", [("position", "MC · positional value"), ("nearest", "MC · nearest food"),
      ("median", "MC · median food")]),
    ("Reward / horizon", "#bd5974", [("mc_long", "MC · native · H=20"),
      ("exploration_H5", "MC · exploration"), ("exploration_H20", "MC · exploration · H=20"),
      ("native_no_turn", "MC · native without turn cost"),
      ("exploration_without_food_reward", "Exploration without food reward"),
      ("exploration_without_ghost_reward", "Exploration without ghost reward"),
      ("exploration_without_win_reward", "Exploration without win reward"),
      ("exploration_without_inactivity_penalty", "Exploration without inactivity penalty"),
      ("exploration_without_turn_penalty", "Exploration without turn penalty"),
      ("exploration_without_early_death_penalty", "Exploration without early-death penalty")]),
]
LABELS = {label: (name, family, color) for family, color, members in GROUPS for label, name in members}
METRICS = (("native_score", "Native score", 1), ("food_fraction", "Food collected (%)", 100),
           ("step_ms", "Decision time (ms, log scale)", 1))


def table(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(set().union(*(row.keys() for row in rows))))
        writer.writeheader()
        writer.writerows(rows)


def save(fig, output, stem):
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(output/f"{stem}.{suffix}", bbox_inches="tight")
    plt.close(fig)


def audit(record):
    episode = record["episode"]
    count = 0
    score = latency = 0.
    with record["trace"].open() as stream:
        for line in stream:
            step = json.loads(line)
            assert step["turn"] == count and step["legal_mask"][step["action"]]
            count += 1
            score += step["score_delta"]
            latency += step["latency_s"]
    assert count == episode["turns"] > 0
    assert abs(score-episode["native_score"]) < 1e-6
    assert np.isclose(latency, episode["latency_s"], rtol=1e-10, atol=1e-10)
    assert np.isfinite(latency) and latency > 0
    assert episode["initial_food"]-episode["remaining_food"] == episode["collected_food"]
    assert np.isclose(episode["food_fraction"], episode["collected_food"]/episode["initial_food"])


def summarize(records):
    rng = np.random.default_rng(SEED)
    statistics = []
    for label in LABELS:
        group = [r for (name, _), r in sorted(records.items()) if name == label]
        episodes = [r["episode"] for r in group]
        draws = rng.integers(len(group), size=(BOOTSTRAPS, len(group)))
        for metric, _, scale in METRICS:
            values = np.array([1000*e["latency_s"]/e["turns"] if metric == "step_ms" else e[metric]*scale for e in episodes])
            low, high = np.quantile(values[draws].mean(axis=1), [.025, .975])
            statistics.append(dict(label=label, name=LABELS[label][0], family=LABELS[label][1],
                metric=metric, n=len(group), mean=float(values.mean()), low=float(low), high=float(high),
                seeds=" ".join(str(e["seed"]) for e in episodes),
                wins=sum(e["outcome"] == "win" for e in episodes),
                truncations=sum(e["outcome"] == "truncation" for e in episodes)))
    return statistics


def overview(statistics, output, stem, subtitle):
    lookup = {(r["label"], r["metric"]): r for r in statistics}
    labels = list(LABELS)
    fig, axes = plt.subplots(1, 3, figsize=(15, 12), sharey=True,
                             gridspec_kw=dict(width_ratios=[1.2, 1, 1]))
    for ax, (metric, title, _) in zip(axes, METRICS):
        for index, label in enumerate(labels):
            row = lookup[label, metric]
            color = LABELS[label][2]
            if index % 2 == 0:
                ax.axhspan(index-.5, index+.5, color="#f3f5f7", zorder=0)
            ax.plot([row["low"], row["high"]], [index, index], color=color, linewidth=2)
            ax.scatter(row["mean"], index, color=color, s=35, zorder=3)
        ax.set_title(title, fontsize=11, pad=12)
        ax.grid(axis="x", alpha=.2)
        ax.tick_params(axis="y", length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        if metric == "step_ms":
            ax.set_xscale("log")
        if metric == "native_score":
            ax.axvline(0, color="#777777", linewidth=.7, linestyle="--")
    axes[0].set_yticks(range(len(labels)), [f"{LABELS[label][0]}   (n={lookup[label, 'native_score']['n']})" for label in labels], fontsize=9)
    axes[0].set_ylim(len(labels)-.5, -.5)
    fig.suptitle("Controller performance and recorded decision cost\n"+subtitle, fontsize=14, y=.98)
    handles = [Line2D([], [], marker="o", linestyle="", color=color, label=family) for family, color, _ in GROUPS]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.59, .055), ncol=3, frameon=False, fontsize=9)
    fig.text(.5, .033, "Means and pointwise 95% episode-bootstrap intervals · originalClassic · 1,000-turn limit · CPU, one thread", ha="center", fontsize=9)
    fig.text(.5, .014, "Planning uses WAM, B=16 and H=5 unless shown. Recorded run loads vary. Planner γ=1; PPO critic training γ=0.99.", ha="center", fontsize=9)
    fig.subplots_adjust(left=.30, right=.985, bottom=.125, top=.91, wspace=.15)
    save(fig, output, stem)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    # Prefer the largest completed source for repeated configuration/seed pairs.
    food = "food-attraction-extension60-001/combined/food_attraction" if (ROOT/"runs/food-attraction-extension60-001/result.json").exists() else "food-attraction-extension-001/combined/food_attraction"
    sources = ["position-L4-weight1-vs-off-extension40-001/combined/position_depth",
               "actor-critic-extension-001/combined/actor_critic", "candidate-repeats-extension-001/combined/candidate_repeats",
               food, "reward-components-extension-002/combined/reward_components", "short-hypotheses-20261215-001/native_caution"]
    records = {}
    duplicates = 0
    configurations = {}
    provenance = []
    for name in sources:
        source = ROOT/"runs"/name
        profile = json.loads((source/"profile.json").read_text())
        assert profile["layout"] == "originalClassic" and profile["turn_limit"] == 1000 and not profile["frozen"]
        for path in sorted((source/"data/evaluations").glob("*.json")):
            data = json.loads(path.read_text())
            label = data["settings"]["label"]
            if label not in LABELS:
                continue
            assert data["backend"] == "wam" and data["episode"]["execution"] == "berkeley"
            config = json.dumps(data["settings"], sort_keys=True)
            assert configurations.setdefault(label, config) == config
            key = label, data["episode"]["seed"]
            if key in records:
                for field in ("native_score", "turns", "collected_food", "outcome"):
                    assert records[key]["episode"][field] == data["episode"][field], (key, field)
                duplicates += 1
                continue
            trace = (source/"data"/data["episode"]["trace_ref"]).resolve()
            records[key] = dict(episode=data["episode"], trace=trace, source=path)
            provenance.append(dict(file=str(path.relative_to(ROOT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    # The completed summary CSV supplies 28 matched direct greedy PPO episodes.
    direct_csv = ROOT/"runs/selected-extensions-001/actor_critic/episodes.csv"
    with direct_csv.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["configuration"] != "direct_ppo":
                continue
            episode = {key: float(row[key]) for key in ("native_score", "food_fraction", "latency_s")}
            episode.update({key: int(row[key]) for key in ("seed", "turns", "initial_food", "remaining_food", "collected_food")})
            episode["outcome"] = row["outcome"]
            trace = (ROOT/row["origin"]/"data"/row["trace_ref"]).resolve()
            key = "direct_ppo", episode["seed"]
            assert key not in records
            records[key] = dict(episode=episode, trace=trace, source=direct_csv)
    provenance.append(dict(file=str(direct_csv.relative_to(ROOT)), sha256=hashlib.sha256(direct_csv.read_bytes()).hexdigest()))
    assert {label for label, _ in records} == set(LABELS)
    for record in records.values():
        audit(record)
    common = set.intersection(*[{seed for name, seed in records if name == label} for label in LABELS])
    assert common == set(range(10, 20))
    matched = {key: record for key, record in records.items() if key[1] in common}
    all_stats, matched_stats = summarize(records), summarize(matched)
    table(output/"all_available_statistics.csv", all_stats)
    table(output/"matched_seed_statistics.csv", matched_stats)
    table(output/"episodes.csv", [dict(label=label, source=str(r["source"]), trace=str(r["trace"]),
        **r["episode"], step_ms=1000*r["episode"]["latency_s"]/r["episode"]["turns"]) for (label, _), r in sorted(records.items())])
    overview(all_stats, output, "score_step_time", "All available unique seeds per configuration")
    overview(matched_stats, output, "score_step_time_matched", f"Same {len(common)} seeds across all configurations (10–19)")
    audit_result = dict(unique_episodes=len(records), configurations=len(LABELS), duplicate_episodes_removed=duplicates,
        matched_seeds=sorted(common), trace_legal_score_latency_checks="passed", sources=provenance,
        bootstrap_replicates=BOOTSTRAPS, bootstrap_seed=SEED, food_source=food,
        latency_definition="Equal-weight episode mean of 1000 * total decision latency / episode turns; excludes environment stepping and file writes",
        limitations=["Exploratory development seeds; unequal support in the all-available figure", "Historical CPU timings under varying system load, not a controlled benchmark", "Planner gamma=1 versus critic checkpoint gamma=0.99", "Two-seed Berkeley-backend checks and incomplete long pilots excluded", "Position-depth variants excluded by user preference; off baseline reused"])
    (output/"audit.json").write_text(json.dumps(audit_result, indent=2)+"\n")
    (output/"README.md").write_text("Controller performance and recorded decision cost\n\nscore_step_time uses all unique seeds per configuration, with sample counts in row labels. score_step_time_matched restricts every configuration to the same ten seeds (10–19). Each figure contains native score, ordinary food collected, and mean decision time.\n\nLatency is calculated per episode as total action-selection/planning time divided by turns, then averaged equally over seeds. Disk writes, state saving, and environment stepping are excluded. Horizontal intervals are pointwise 95% bootstrap intervals over episodes (5,000 replicates, seed 4141). Timing records span historical runs and varying load, so timing intervals do not capture all hardware/system uncertainty. No latency-based causal claim or statistically established Pareto frontier is made.\n\nAll planners shown use WAM, B=16 and H=5 unless H=20 is indicated. Direct greedy PPO performs no rollout planning. Reward variants are all evaluated with native environment score. Critic checkpoint gamma is 0.99 while planner gamma is 1. Position-depth variants are excluded from this selected overview. The off baseline reuses the largest completed sample without rerunning it.\n\nEpisodes were deduplicated by configuration and seed, with overlapping outcomes verified equal. Each retained trace passed decision-count, legality, score-sum, and latency-sum checks. Source files and hashes are in audit.json. Partial food-attraction extensions are excluded until their result.json reports completion.\n")
    shutil.copyfile(__file__, output/Path(__file__).name)
    print(json.dumps({key: audit_result[key] for key in ("unique_episodes", "configurations", "duplicate_episodes_removed", "matched_seeds", "food_source")}))


if __name__ == "__main__":
    main()
