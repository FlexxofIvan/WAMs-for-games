"""Compare pooled WAM risk curves with and without zero-risk root estimates."""
import argparse
import csv
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/pacman-ablation-matplotlib")

def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Pooled PPO/WAM figure directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=4141)
    parser.add_argument("--ppo-policy", choices=("both", "stochastic", "greedy"), default="both")
    parser.add_argument("--stem", default="risk_horizon_zero_exclusion_comparison")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    suffixes = ("png", "pdf", "svg")
    figure_paths = [output / f"{args.stem}.{suffix}" for suffix in suffixes]
    stats_name = "risk_horizon_zero_exclusion_statistics" if args.stem == "risk_horizon_zero_exclusion_comparison" else f"{args.stem}_statistics"
    stats_path = output / f"{stats_name}.csv"
    if any(path.exists() for path in [*figure_paths, stats_path]):
        raise FileExistsError("comparison artifacts already exist in output directory")

    rows = read_csv(args.source / "risk_rows.csv")
    original = read_csv(args.source / "risk_horizon_statistics.csv")
    policies = ("uniform", "stochastic", "greedy") if args.ppo_policy == "both" else ("uniform", args.ppo_policy)
    rows = [row for row in rows if row["continuation"] in policies]
    labels = {"uniform": "Uniform random", "stochastic": "Stochastic PPO", "greedy": "Greedy PPO"}
    horizons = sorted({int(row["horizon"]) for row in rows})
    roots = sorted({row["root_id"] for row in rows})
    assert len(roots) == 30
    assert len(rows) == len(roots) * len(horizons) * len(policies)
    rng = np.random.default_rng(args.seed)

    all_curves = {}
    positive_curves = {}
    counts = {}
    stats = []
    for policy in policies:
        all_means, all_lows, all_highs = [], [], []
        positive_means, positive_lows, positive_highs = [], [], []
        positive_counts = []
        for horizon in horizons:
            horizon_rows = [row for row in rows if row["continuation"] == policy
                            and int(row["horizon"]) == horizon]
            estimates = np.array([float(row["risk"]) for row in horizon_rows])
            assert len(estimates) == len(roots)
            base = [row for row in original if row["continuation"] == policy
                    and int(row["horizon"]) == horizon]
            assert len(base) == 1
            all_means.append(float(base[0]["death_probability"]))
            all_lows.append(float(base[0]["episode_bootstrap_low"]))
            all_highs.append(float(base[0]["episode_bootstrap_high"]))

            positive = estimates[estimates > 0]
            positive_counts.append(len(positive))
            if len(positive):
                draws = rng.integers(len(positive), size=(args.bootstrap, len(positive)))
                boot = positive[draws].mean(axis=1)
                mean = float(positive.mean())
                low, high = np.quantile(boot, [.025, .975])
                positive_means.append(mean)
                positive_lows.append(float(low))
                positive_highs.append(float(high))
            else:
                positive_means.append(float("nan"))
                positive_lows.append(float("nan"))
                positive_highs.append(float("nan"))
            stats.append(dict(
                continuation=policy,
                horizon=horizon,
                all_roots=len(estimates),
                all_roots_mean=float(base[0]["death_probability"]),
                all_roots_low=float(base[0]["episode_bootstrap_low"]),
                all_roots_high=float(base[0]["episode_bootstrap_high"]),
                positive_roots=len(positive),
                positive_fraction=len(positive)/len(estimates),
                conditional_mean=positive_means[-1],
                conditional_low=positive_lows[-1],
                conditional_high=positive_highs[-1],
            ))
        all_curves[policy] = (all_means, all_lows, all_highs)
        positive_curves[policy] = (positive_means, positive_lows, positive_highs)
        counts[policy] = positive_counts

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"uniform": "#2878b5", "stochastic": "#e68a2e", "greedy": "#38834a"}
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5), sharex=True, sharey=True)
    for ax, data, title in (
        (axes[0], all_curves, "All roots included"),
        (axes[1], positive_curves, "Exclude roots with zero sampled risk"),
    ):
        for policy in policies:
            mean, low, high = data[policy]
            ax.plot(horizons, mean, marker="o", markersize=4, color=colors[policy], label=labels[policy])
            ax.fill_between(horizons, low, high, color=colors[policy], alpha=.15, linewidth=0)
        ax.set_title(title)
        ax.set_xlabel("Planning horizon (turns)")
        ax.set_ylim(-.02, 1.02)
        ax.set_xticks(horizons)
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Estimated death probability")
    axes[1].set_ylabel("Mean risk among retained roots")
    axes[1].yaxis.set_label_position("right")
    axes[1].yaxis.tick_right()
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncol=len(policies), frameon=False,
               bbox_to_anchor=(.5, .99), title="Continuation policy")
    fig.suptitle("PPO risk by horizon · WAM · 50 continuations per action", y=1.07)
    count_text = "Positive roots / 30 by horizon\n" + "\n".join(
        f"{labels[policy]}: " + ", ".join(map(str, counts[policy])) for policy in policies)
    fig.text(.53, .18, count_text, ha="left", va="top", fontsize=8,
             color="#444444", family="monospace")
    fig.text(.5, .04,
             "Right panel conditions on at least one death among 50 rollouts at that horizon; it is not an unconditional risk estimate.",
             ha="center", va="top", fontsize=8.5)
    fig.tight_layout(rect=(0, .26, 1, .9))
    for path in figure_paths:
        fig.savefig(path, bbox_inches="tight")
    plt.close(fig)

    with stats_path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=stats[0].keys())
        writer.writeheader()
        writer.writerows(stats)
    print(f"Wrote {figure_paths[0]} and {stats_path}")


if __name__ == "__main__":
    main()
