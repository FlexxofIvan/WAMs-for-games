"""Run an additional PPO-rooted WAM death-risk sample and plot its main curve."""
import json
import shutil
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.extend(str(ROOT.parent / folder) for folder in ("src", "sampling/src", "hybrid_planning/src"))
from pacman_ablation.pipeline import Run, risk
from pacman_ablation.storage import publish


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Completed source bank under risk_horizon/data")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--roots", type=int, default=10)
    parser.add_argument("--samples", type=int, default=50)
    args = parser.parse_args()

    source = args.source.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    bank = json.loads((source / "state_bank.json").read_text())["roots"]
    candidates = [root for root in bank if root["source"] == "ppo"]
    by_episode = {}
    for root in candidates:
        by_episode.setdefault(root["episode_id"], []).append(root)
    selected = []
    for episode_id in sorted(by_episode):
        root = sorted(by_episode[episode_id], key=lambda item: item["root_id"])[0]
        selected.append(root)
    if len(selected) < args.roots:
        raise ValueError(f"only {len(selected)} distinct PPO trajectories have suitable roots")
    selected = selected[:args.roots]

    profile = json.loads((source.parent / "profile.json").read_text())
    profile.update(name="risk_ppo_wam_10x50", ordinary_roots=args.roots,
                   replicas_per_action=args.samples, backend="wam", job_kind="risk")
    data = output / "data"
    data.mkdir(parents=True)
    publish(output / "profile.json", profile)
    (output / "source_data").symlink_to(source, target_is_directory=True)
    copied_roots = []
    for index, original in enumerate(selected):
        target = data / "states" / f"{index}.pt"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / original["state_ref"], target)
        # The target plot concerns the action actually selected by each PPO source
        # trajectory, so sample only that action under each continuation policy.
        copied_roots.append(dict(original, state_ref=str(target.relative_to(data)),
                                 legal_actions=[original["chosen_action"]]))
    publish(data / "state_bank.json", dict(roots=copied_roots, requested=args.roots, available=args.roots,
                                            source=str(source / "state_bank.json")))
    publish(output / "started.json", dict(status="running", source=str(source), roots=args.roots,
                                           samples_per_action=args.samples, backend="wam",
                                           source_controller="ppo", source_episodes=sorted(by_episode)))
    shutil.copyfile(__file__, output / Path(__file__).name)
    try:
        risk(Run(profile, data, "cpu", threads=1, backend="wam"))
        tasks = [json.loads(path.read_text()) for path in sorted((data / "risk_tasks").glob("*.json"))]
        rows = [row for task in tasks for row in task["rows"]]
        chosen = {(root["root_id"], root["chosen_action"]) for root in copied_roots}
        selected_rows = [row for row in rows if (row["root_id"], row["action"]) in chosen]
        plot_data = {}
        for policy in ("uniform", "stochastic", "greedy"):
            by_root = {}
            for row in selected_rows:
                if row["continuation"] == policy:
                    by_root.setdefault(row["root_id"], {})[row["horizon"]] = row["risk"]
            plot_data[policy] = by_root
        horizons = profile["horizons"]
        rng = np.random.default_rng(4141)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7.5, 5))
        stats = []
        for policy, color in zip(("uniform", "stochastic", "greedy"), ("#2878b5", "#e68a2e", "#38834a")):
            curves = np.array([[plot_data[policy][root["root_id"]][h] for h in horizons]
                               for root in copied_roots])
            mean = curves.mean(axis=0)
            draws = rng.integers(len(curves), size=(5000, len(curves)))
            low, high = np.quantile(curves[draws].mean(axis=1), [.025, .975], axis=0)
            ax.plot(horizons, mean, marker="o", color=color, label=policy)
            ax.fill_between(horizons, low, high, color=color, alpha=.16)
            for horizon, estimate, lo, hi in zip(horizons, mean, low, high):
                stats.append(dict(backend="wam", continuation=policy, horizon=horizon,
                                  death_probability=estimate, episode_bootstrap_low=lo,
                                  episode_bootstrap_high=hi, roots=len(curves), samples_per_action=args.samples))
        ax.set(xlabel="Planning horizon (turns)", ylabel="Estimated death probability",
               ylim=(-.02, 1.02), title="PPO source roots · WAM · 50 continuations per action")
        ax.grid(alpha=.2)
        ax.legend(title="Continuation policy")
        fig.tight_layout()
        figures = output / "figures"
        figures.mkdir()
        for suffix in ("png", "pdf", "svg"):
            fig.savefig(figures / f"risk_horizon_ppo_wam.{suffix}", bbox_inches="tight")
        plt.close(fig)
        import csv
        with (figures / "risk_horizon_statistics.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=stats[0].keys())
            writer.writeheader()
            writer.writerows(stats)
        publish(output / "run_metadata.json", dict(status="complete", source=str(source), roots=len(copied_roots),
                                                    samples_per_action=args.samples, backend="wam",
                                                    source_controller="ppo", tasks=len(tasks), rows=len(rows),
                                                    plot_action="source PPO chosen action",
                                                    intervals="95% episode-bootstrap over ten PPO trajectories"))
        print(f"COMPLETE {len(tasks)} tasks, {len(rows)} risk rows", flush=True)
    except BaseException:
        publish(output / "failure.json", dict(status="failed", traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
