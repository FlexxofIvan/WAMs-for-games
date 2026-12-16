"""Show the paired CEM outcomes and check the recorded contrasts."""
import csv
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/pacman-ablation-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

source = Path(sys.argv[1])
result = json.loads((source / "result.json").read_text())
with (source / "episodes.csv").open() as stream:
    rows = list(csv.DictReader(stream))
with (source / "statistics.csv").open() as stream:
    stats = {(r["variant"], r["metric"]): r for r in csv.DictReader(stream)}

labels = ["baseline", "nearest", "no_wait_cost", "both"]
names = ["Original", "Nearest food", "No wait cost", "Both"]
colors = ["#666666", "#287c9e", "#d17831", "#36966c"]
assert len(rows) == 80
for r in rows:
    label = r["variant"]
    reward = json.loads(r["reward_parameters"])
    assert reward["inactivity_penalty"] == (0 if label in ("no_wait_cost", "both") else 2)
    assert reward["death_penalty"] == 50 and reward["early_death_penalty"] == 1000
    assert (r["terminal_value"] == "PositionAndNearestFoodValue") == (label in ("nearest", "both"))
    assert int(r["food_collected"]) + int(r["food_remaining"]) == 229

fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.6), layout="constrained",
                         gridspec_kw={"height_ratios": [1.35, 1]})
for col, (metric, scale, title, change) in enumerate((
        ("score", 1, "Native score", "Score change"),
        ("food_fraction", 100, "Food collected (%)", "Food change (percentage points)"))):
    ax, paired = axes[:, col]
    for i, label in enumerate(labels):
        group = sorted((r for r in rows if r["variant"] == label), key=lambda r: int(r["seed"]))
        assert [int(r["seed"]) for r in group] == list(range(20))
        x = np.array([float(r[metric]) for r in group])*scale
        row = stats[label, metric]
        np.testing.assert_allclose(x.mean(), float(row["mean"]))
        ax.scatter(i+np.linspace(-.14, .14, len(x)), x, s=22, alpha=.65, color=colors[i])
        ax.plot(i, x.mean(), "kD", ms=5)
        if i == 0:
            baseline = x
            continue
        delta = x - baseline
        mean, lo, hi = (float(row[k]) for k in ("paired_change", "low", "high"))
        np.testing.assert_allclose(delta.mean(), mean)
        paired.errorbar(mean, i, xerr=[[mean-lo], [hi-mean]], fmt="o", capsize=4, lw=1.8, color=colors[i])
    ax.set_xticks(range(4), names, fontsize=9)
    ax.set_title(title)
    ax.grid(alpha=.2)
    paired.axvline(0, color="grey", ls="--", lw=.9)
    paired.set_yticks(range(1, 4), names[1:])
    paired.set_ylim(3.55, .45)
    paired.set_xlabel(change + " vs. original")
    paired.grid(alpha=.2)
fig.suptitle("CEM with exploration reward · 20 matched seeds · H = 5, B = 192")
fig.supxlabel("Diamonds show means. Bars show pointwise 95% paired bootstrap intervals.\nNearest food includes positional value. Removing the waiting cost leaves STOP available.", fontsize=9)
folder = source / "figures"
folder.mkdir()
for suffix in ("png", "pdf", "svg"):
    fig.savefig(folder / f"cem_food_wait.{suffix}", dpi=180)
