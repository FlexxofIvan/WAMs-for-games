"""Complete the matched PPO reference and extend selected food-attraction figures."""
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/pacman-ablation-matplotlib")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"), *[str(ROOT.parent/p) for p in ("src", "sampling/src", "hybrid_planning/src")]]
from pacman_ablation.pipeline import Run, collect
from pacman_ablation.storage import publish

SELECTED = ROOT/"runs/selected-figures-001"
OUTPUT = ROOT/"runs/selected-extensions-001"
FOOD = ROOT/"runs/food-attraction-extension60-001"
ACTOR = ROOT/"runs/actor-critic-extension-001/combined/actor_critic"


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def install_figures(source, group, names):
    manifest_path = SELECTED/"sources.json"
    manifest = json.loads(manifest_path.read_text())
    replaced = {f"{group}/{name}.{ext}" for name in names for ext in ("png", "pdf", "svg")}
    manifest = [row for row in manifest if row["file"] not in replaced]
    for relative in sorted(replaced):
        path = source/Path(relative).name
        target = SELECTED/relative
        shutil.copy2(path, target)
        assert path.read_bytes() == target.read_bytes()
        manifest.append(dict(file=relative, source=str(path.relative_to(ROOT)),
                             sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    manifest_path.write_text(json.dumps(manifest, indent=2)+"\n")


def kde(source, output, count):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    records = [json.loads(p.read_text()) for p in sorted((source/"data/evaluations").glob("*.json"))]
    notes = []
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, metric, title in zip(axes, ("food_fraction", "native_score", "turns"),
                                ("Food fraction", "Native score", "Episode length (turns)")):
        pooled = np.array([r["episode"][metric] for r in records], dtype=float)
        bandwidth = 1.06*pooled.std(ddof=1)*count**(-.2)
        grid = np.linspace(pooled.min()-3*bandwidth, pooled.max()+3*bandwidth, 700)
        for label in ("position", "nearest", "median"):
            group = [r for r in records if r["settings"]["label"] == label]
            assert len(group) == count
            assert {r["episode"]["seed"] for r in group} == set(range(10, 10+count))
            values = np.array([r["episode"][metric] for r in group], dtype=float)
            density = np.exp(-.5*((grid[:, None]-values)/bandwidth)**2).mean(axis=1)/(bandwidth*np.sqrt(2*np.pi))
            ax.plot(grid, density, label=f"{label} (n={count})")
        notes.append(dict(metric=metric, bandwidth=float(bandwidth), seeds_per_model=count))
        ax.set(xlabel=title, ylabel="Density")
    axes[0].legend()
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        fig.savefig(output/f"distribution_kde.{ext}", bbox_inches="tight")
    plt.close(fig)
    publish(output/"distribution_kde_metadata.json", dict(source=str(source), metrics=notes,
            method="Gaussian KDE; common pooled normal-reference bandwidth per metric; unrestricted tails"))


def main():
    OUTPUT.mkdir(exist_ok=False)
    hashes = {}
    for folder in ("scripts", "src"):
        for path in (ROOT/folder).rglob("*.py"):
            target = OUTPUT/"code_snapshot"/path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            hashes[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    publish(OUTPUT/"code_hashes.json", hashes)
    try:
        profile = json.loads((ACTOR/"profile.json").read_text())
        assert profile["seed_start"] == 10 and profile["episodes_per_controller"] == 28
        reference_profile = json.loads((ROOT/"runs/short-hypotheses-20261215-001/risk_horizon/profile.json").read_text())
        for field in ("layout", "turn_limit", "ppo_checkpoint"):
            assert profile[field] == reference_profile[field], field
        profile.update(seed_start=18, episodes_per_controller=20, source_controllers=["ppo"])
        publish(OUTPUT/"direct_ppo_profile.json", profile)
        print("START direct greedy PPO reference: 20 seeds, 18–37", flush=True)
        collect(Run(profile, OUTPUT/"direct_ppo", "cpu", backend="wam"))
        rows = read_csv(ACTOR/"figures/episodes.csv")
        original = ROOT/"runs/short-hypotheses-20261215-001/review-001/actor_critic/episodes.csv"
        rows += [row for row in read_csv(original) if row["configuration"] == "direct_ppo"]
        direct = list((OUTPUT/"direct_ppo/tasks").glob("*/episode.json"))
        assert len(direct) == 20
        for path in direct:
            episode = json.loads(path.read_text())
            rows.append(dict(episode, configuration="direct_ppo", backend="none",
                             origin=str(OUTPUT), trace_ref=str((OUTPUT/"direct_ppo"/episode["trace_ref"]).resolve())))
        summary = OUTPUT/"actor_critic"
        summary.mkdir()
        with (summary/"episodes.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=sorted(set().union(*(row.keys() for row in rows))))
            writer.writeheader()
            writer.writerows(rows)
        subprocess.run([sys.executable, str(ROOT/"scripts/plot_actor_critic.py"), "--review", str(summary)], check=True, cwd=ROOT)
        install_figures(summary, "actor_critic", ["actor_critic_summary"])
        (SELECTED/"README.md").open("a").write("\nActor–critic summary updated to 28 matched seeds (10–37) across all five groups. Four planner groups reuse the completed extension; 20 direct greedy PPO episodes were added. The planner discount is 1 and critic training discount is 0.99.\n")
        print("COMPLETE selected actor–critic summary: 28 matched seeds", flush=True)
        subprocess.run([sys.executable, "-u", str(ROOT/"scripts/extend_reward_components.py"),
                        "--source", str(ROOT/"runs/food-attraction-extension-001/combined/food_attraction"),
                        "--output", str(FOOD), "--count", "60"], check=True, cwd=ROOT)
        result = json.loads((FOOD/"result.json").read_text())
        assert result["status"] == "complete" and result["pooled_episodes"] == 300
        food_source = FOOD/"combined/food_attraction"
        kde(food_source, food_source/"figures", 100)
        install_figures(food_source/"figures", "food_attraction", ["food_score_length", "paired_effects", "distribution_kde"])
        (SELECTED/"README.md").open("a").write("\nFood attraction updated to 100 paired seeds per model (10–109), including 60 new seeds. Both plots and the KDE use all 300 episodes. KDE bandwidth is 1.06 times pooled sample standard deviation times 100^(-1/5), shared across models for each metric. Gaussian tails extend beyond physical bounds. Input records and bandwidth metadata are under runs/food-attraction-extension60-001/combined/food_attraction.\n")
        publish(OUTPUT/"result.json", dict(status="complete", actor_seeds=28, direct_ppo_new_episodes=20,
                                         food_seeds=100, food_new_episodes=180, selected=str(SELECTED)))
        print("COMPLETE selected figure updates", flush=True)
    except BaseException:
        publish(OUTPUT/"failure.json", dict(status="failed", traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
