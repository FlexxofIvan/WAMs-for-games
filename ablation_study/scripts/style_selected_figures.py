"""Redraw the selected research figures using saved episodes and statistics."""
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
from matplotlib.ticker import PercentFormatter, FixedLocator, FuncFormatter
from plot_model_cost_comparison import GROUPS, LABELS

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT/"runs"
COLORS = {"position": "#287c9e", "nearest": "#d17831", "median": "#36966c",
          "mc_base": "#777777", "actor": "#287c9e", "critic": "#d17831",
          "actor_critic": "#36966c", "direct_ppo": "#8566a8"}
METRICS = (("food_fraction", "Food collected (%)", 100.),
           ("native_score", "Native score", 1.), ("turns", "Episode length (turns)", 1.))
SEED = 4141
BOOTSTRAPS = 5000
INPUTS = set()


def read_csv(path):
    INPUTS.add(path)
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(set().union(*(row.keys() for row in rows))))
        writer.writeheader()
        writer.writerows(rows)


def save(fig, folder, stem):
    folder.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(folder/f"{stem}.{suffix}", bbox_inches="tight")
    plt.close(fig)


def setup():
    plt.rcdefaults()
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11,
        "axes.linewidth": .8, "savefig.dpi": 180, "pdf.fonttype": 42, "svg.fonttype": "none"})


def heading(fig, title, subtitle):
    fig.suptitle(title, y=.985, fontsize=14)
    fig.text(.5, .943, subtitle, ha="center", va="top", fontsize=10)


def footer(fig, lines):
    # Full methodological captions remain in the companion README and provenance.
    fig.text(.5, .015, lines[0], ha="center", va="bottom", fontsize=9)


def mean_interval(values, rng):
    values = np.asarray(values, dtype=float)
    boot = values[rng.integers(len(values), size=(BOOTSTRAPS, len(values)))].mean(axis=1)
    low, high = np.quantile(boot, [.025, .975])
    return dict(mean=float(values.mean()), low=float(low), high=float(high))


def number(value, metric):
    return f"{value:+.1f}" if metric.startswith("delta") else f"{value:,.1f}"


def forest(ax, rows, names, metric, paired=False, points=None):
    for i, row in enumerate(rows):
        color = row["color"]
        if points is not None:
            ax.scatter(points[i], i+np.linspace(-.13, .13, len(points[i])),
                       s=14, color=color, alpha=.4, linewidths=0, zorder=2)
        ax.errorbar(row["mean"], i,
            xerr=[[max(0., row["mean"]-row["low"])], [max(0., row["high"]-row["mean"])]],
            fmt="o", color=color, markersize=4.5, capsize=3, linewidth=1.5, zorder=3)
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names)-.55, -.55)
    ax.tick_params(axis="y", labelsize=10)
    ax.grid(alpha=.2)
    ax.set_axisbelow(True)
    if paired:
        ax.axvline(0, color="grey", linestyle="--", linewidth=.8)
    ax.margins(x=.12)


def combined(output, group, title, episode_path, order, pairs, notes, subtitle=None):
    """Absolute means above seed-matched differences; three outcomes share row order."""
    rows = read_csv(episode_path)
    groups = {label: sorted([r for r in rows if r["configuration"] == label], key=lambda r: int(r["seed"]))
              for label, _ in order}
    common = [{int(r["seed"]) for r in items} for items in groups.values()]
    assert common[0] and all(s == common[0] for s in common)
    count = len(common[0])
    assert all(len(items) == count for items in groups.values())
    base_dir = episode_path.parent
    old_stats = read_csv(base_dir/"statistics.csv") if (base_dir/"statistics.csv").exists() else []
    old_pairs = read_csv(base_dir/"paired_effects.csv") if (base_dir/"paired_effects.csv").exists() else []
    old_absolute = {(r["configuration"], r["metric"]): r for r in old_stats}
    old_delta = {(r["contrast"], r["metric"]): r for r in old_pairs}
    rng = np.random.default_rng(SEED)
    stats = []
    # Match the original bootstrap traversal for the existing actor summary.
    absolute = {}
    bootstrap_order = ("mc_base", "actor", "critic", "actor_critic", "direct_ppo") if group == "actor_critic" else [x[0] for x in order]
    for metric, _, scale in METRICS:
        for label in bootstrap_order:
            values = np.array([float(r[metric]) for r in groups[label]])*scale
            old = old_absolute.get((label, metric))
            result = {k: float(old[k]) for k in ("mean", "low", "high")} if old else mean_interval(values, rng)
            assert np.isclose(result["mean"], values.mean(), atol=1e-10)
            absolute[label, metric] = result
            stats.append(dict(kind="absolute", model=label, reference="", metric=metric, n=count, **result))
    height = 6.7+.23*len(pairs)
    fig, axes = plt.subplots(2, 3, figsize=(15, height), gridspec_kw=dict(height_ratios=[1, max(.6, len(pairs)/8)]))
    heading(fig, title, subtitle or f"{count} matched development seeds per model · MC H=5, B=16 · WAM")
    display = dict(order)
    palette = {label: COLORS.get(label, "#007F86") for label, _ in order}
    for col, (metric, label_title, scale) in enumerate(METRICS):
        ax = axes[0, col]
        results = [dict(absolute[label, metric], color=palette[label]) for label, _ in order]
        points = [np.array([float(r[metric]) for r in groups[label]])*scale for label, _ in order]
        names = [name for _, name in order]
        for index, (result, values) in enumerate(zip(results, points)):
            ax.scatter(index+np.linspace(-.12, .12, len(values)), values, s=15,
                       color=result["color"], alpha=.45, linewidths=0, zorder=2)
            ax.errorbar(index, result["mean"],
                yerr=[[max(0., result["mean"]-result["low"])], [max(0., result["high"]-result["mean"])]],
                fmt="o", color="black", markersize=4, capsize=3, linewidth=1.5, zorder=4)
        tick_names = names
        if group == "reward_components":
            short_names = {"mc_base": "Native", "native_no_turn": "No turn\n(native)",
                "exploration_H5": "Explore", "exploration_without_food_reward": "−food",
                "exploration_without_ghost_reward": "−ghost", "exploration_without_win_reward": "−win",
                "exploration_without_inactivity_penalty": "−idle", "exploration_without_turn_penalty": "−turn",
                "exploration_without_early_death_penalty": "−death"}
            tick_names = [short_names[label] for label, _ in order]
        ax.set_xticks(range(len(order)), tick_names, rotation=45 if group == "reward_components" else 30,
                      ha="right", fontsize=9)
        ax.set_title(label_title)
        ax.grid(alpha=.2)
        ax.set_axisbelow(True)
        ax.margins(x=.15)
        delta_results = []
        delta_names = []
        for first, reference, description, old_key in pairs:
            a = {int(r["seed"]): float(r[metric]) for r in groups[first]}
            b = {int(r["seed"]): float(r[metric]) for r in groups[reference]}
            assert a.keys() == b.keys()
            delta = np.array([a[s]-b[s] for s in sorted(a)])*scale
            old = old_delta.get((old_key, metric))
            result = {k: float(old[k]) for k in ("mean", "low", "high")} if old else mean_interval(delta, rng)
            assert np.isclose(result["mean"], delta.mean(), atol=1e-10)
            stats.append(dict(kind="paired", model=first, reference=reference, metric=metric, n=count, **result))
            delta_results.append(dict(result, color=palette[first]))
            delta_names.append(description)
        ax = axes[1, col]
        forest(ax, delta_results, delta_names if col == 0 else [""]*len(pairs), metric, paired=True)
        change_title = {"food_fraction": "Food change (percentage points)", "native_score": "Native score change", "turns": "Episode length change (turns)"}[metric]
        ax.set_title(change_title)
        ax.set_xlabel("Percentage points" if metric == "food_fraction" else ("Score difference" if metric == "native_score" else "Turn difference"))
    fig.subplots_adjust(left=.20 if group == "reward_components" else .18, right=.98, top=.87, bottom=.16, wspace=.30, hspace=.85 if group == "reward_components" else .65)
    reference_note = {"food_attraction": "Paired reference is position only.",
        "reward_components": ("Paired reference is exploration reward, except native turn-cost removal (native reward)." if "native_no_turn" in groups else "Paired reference is exploration reward. Removing early-death cost retains the fixed death cost of 50."),
        "actor_critic": "Paired reference is uniform / zero. Planner γ=1 and critic training γ=0.99."}[group]
    fig.text(.5, .012, "Episode points and means with pointwise 95% bootstrap intervals.\n"+reference_note,
             ha="center", va="bottom", fontsize=9)
    stem = "actor_critic_summary" if group == "actor_critic" else "performance_and_paired_effects"
    save(fig, output/group, stem)
    write_csv(output/group/f"{stem}_statistics.csv", stats)
    # The combined figure's existing absolute and paired estimates are unchanged.
    for stat in stats:
        if stat["kind"] == "absolute":
            original = old_absolute.get((stat["model"], stat["metric"]))
        else:
            old_key = next(p[3] for p in pairs if p[0] == stat["model"] and p[1] == stat["reference"])
            original = old_delta.get((old_key, stat["metric"]))
        if original:
            assert all(stat[k] == float(original[k]) for k in ("mean", "low", "high"))


def distributions(output):
    source = RUNS/"food-attraction-extension60-001/combined/food_attraction/figures/episodes.csv"
    rows = read_csv(source)
    labels = (("position", "Position only"), ("nearest", "Nearest food"), ("median", "Median food"))
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    heading(fig, "Food-attraction distributions", "100 paired seeds per model · smooth densities and empirical cumulative distributions")
    metadata = []
    for col, (metric, title, scale) in enumerate(METRICS):
        all_values = np.array([float(r[metric]) for r in rows])*scale
        h = 1.06*all_values.std(ddof=1)*100**(-.2)
        grid = np.linspace(all_values.min()-3*h, all_values.max()+3*h, 700)
        for label, name in labels:
            values = np.array([float(r[metric]) for r in rows if r["configuration"] == label])*scale
            assert len(values) == 100
            density = np.exp(-.5*((grid[:, None]-values)/h)**2).mean(axis=1)/(h*np.sqrt(2*np.pi))
            # Validate equivalent unit conversion from the previous fraction-scale KDE.
            original_h = h/scale
            original_grid = grid/scale
            original_values = values/scale
            original_density = np.exp(-.5*((original_grid[:, None]-original_values)/original_h)**2).mean(axis=1)/(original_h*np.sqrt(2*np.pi))
            np.testing.assert_allclose(density, original_density/scale, rtol=1e-12, atol=1e-12)
            axes[0, col].plot(grid, density, color=COLORS[label], linewidth=2, label=name)
            axes[1, col].ecdf(values, color=COLORS[label], linewidth=1.8)
            metadata.append(dict(metric=metric, model=label, n=100, bandwidth=float(h),
                                 median=float(np.median(values)), mean=float(values.mean())))
        axes[0, col].set_title(title, loc="center", fontweight="normal")
        axes[0, col].set_ylabel("Density" if col == 0 else "")
        axes[0, col].set_ylim(bottom=0)
        axes[1, col].set_xlabel(title)
        axes[1, col].yaxis.set_major_formatter(PercentFormatter(1))
        axes[1, col].set_ylabel("Episodes at or below value" if col == 0 else "")
        for ax in axes[:, col]:
            ax.grid(alpha=.2)
        if metric in ("food_fraction", "turns"):
            axes[0, col].axvspan(grid[0], 0, color="#CCD4DA", alpha=.35)
            if metric == "food_fraction" and grid[-1] > 100:
                axes[0, col].axvspan(100, grid[-1], color="#CCD4DA", alpha=.35)
        axes[1, col].set_xlim((0, 100) if metric == "food_fraction" else (all_values.min(), all_values.max()))
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", bbox_to_anchor=(.98, .94), ncol=3, frameon=True)
    fig.subplots_adjust(left=.075, right=.98, top=.84, bottom=.16, hspace=.32, wspace=.25)
    footer(fig, ["Gaussian KDE above and empirical cumulative distributions below · 100 seeds/model · grey regions lie outside physical bounds.",
                 "Bottom panels show the observed distributions without smoothing. Food density is expressed per percentage point."])
    save(fig, output/"food_attraction", "distribution_kde")
    write_csv(output/"food_attraction/distribution_metadata.csv", metadata)


def risk(output):
    source = RUNS/"ppo-stochastic-selected-risk-001/ppo_risk_horizon_statistics.csv"
    rows = read_csv(source)
    policies = (("uniform", "Uniform random", "#287c9e"), ("stochastic", "Stochastic PPO", "#d17831"))
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.7), sharey=True)
    heading(fig, "PPO risk by horizon", "30 PPO-source roots · 50 WAM continuations per action · pointwise 95% root-bootstrap intervals")
    counts = []
    horizons = sorted({int(r["horizon"]) for r in rows})
    for policy, name, color in policies:
        selected = sorted([r for r in rows if r["continuation"] == policy], key=lambda r: int(r["horizon"]))
        assert len(selected) == len(horizons)
        counts.append([r["positive_roots"] for r in selected])
        for ax, prefix in zip(axes, ("all_roots", "conditional")):
            mean = np.array([float(r[prefix+"_mean"]) for r in selected])
            low = np.array([float(r[prefix+"_low"]) for r in selected])
            high = np.array([float(r[prefix+"_high"]) for r in selected])
            ax.plot(horizons, mean, marker="o", markersize=4, color=color, linewidth=2, label=name)
            ax.fill_between(horizons, low, high, color=color, alpha=.12, linewidth=0)
            ax.annotate(f"{100*mean[-1]:.1f}%", (horizons[-1], mean[-1]), xytext=(8, 0), textcoords="offset points", va="center", color=color, fontsize=11, fontweight="bold")
    for ax, title in zip(axes, ("All roots", "Only roots with sampled deaths")):
        ax.set_title(title, loc="center", fontweight="normal", pad=14)
        ax.set_xlabel("Planning horizon (turns)")
        ax.set_xlim(0, 35)
        ax.set_ylim(-.015, 1.015)
        ax.set_xticks(horizons)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Estimated death probability")
    axes[1].tick_params(labelleft=True)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", bbox_to_anchor=(.98, .90), ncol=2, frameon=True)
    count_table = axes[1].table(cellText=counts, rowLabels=[name for _, name, _ in policies],
        colLabels=[str(h) for h in horizons], loc="bottom", bbox=[.15, -.51, .85, .26], cellLoc="center")
    count_table.auto_set_font_size(False)
    count_table.set_fontsize(9)
    for (r, c), cell in count_table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#EDF2F5" if r == 0 else "#F7F9FA")
        if c == -1 and r > 0:
            cell.get_text().set_color(policies[r-1][2])
    axes[1].text(.15, -.24, "Retained roots out of 30, by horizon", transform=axes[1].transAxes, fontsize=9, color="black")
    axes[0].text(0, -.26, "All 30 roots contribute at every horizon.\nZero observed deaths is a finite-sample estimate.", transform=axes[0].transAxes, fontsize=10, color="black", linespacing=1.6)
    fig.subplots_adjust(left=.075, right=.97, top=.80, bottom=.36, wspace=.22)
    footer(fig, ["The right panel conditions on at least one sampled death separately at each horizon. Its root set changes with horizon and policy.",
                 "Blank curve segments have no retained roots. Conditional means do not estimate unconditional risk; intervals omit separate within-root uncertainty."])
    save(fig, output/"risk_horizon", "ppo_risk_horizon")
    shutil.copyfile(source, output/"risk_horizon/ppo_risk_horizon_statistics.csv")


def model_comparison(output, matched=False):
    name = "matched_seed_statistics" if matched else "all_available_statistics"
    source = RUNS/"model-cost-comparison-001"/(name+".csv")
    rows = read_csv(source)
    lookup = {(r["label"], r["metric"]): r for r in rows}
    fig, axes = plt.subplots(1, 3, figsize=(16, 13), sharey=True, gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
    heading(fig, "Controller performance and decision cost", "Same ten seeds for all configurations (10–19)" if matched else "1,042 unique episodes · 24 configurations · all available seeds, with n shown per row")
    labels = list(LABELS)
    dividers = np.cumsum([len(items) for _, _, items in GROUPS])[:-1]-.5
    for col, (metric, title) in enumerate((("native_score", "Native score"), ("food_fraction", "Food collected (%)"), ("step_ms", "Decision time (ms)"))):
        ax = axes[col]
        for i, label in enumerate(labels):
            row = lookup[label, metric]
            color = LABELS[label][2]
            mean, low, high = [float(row[k]) for k in ("mean", "low", "high")]
            ax.errorbar(mean, i, xerr=[[mean-low], [high-mean]], fmt="o", markersize=4, capsize=3, color=color, linewidth=1.4)
        for y in dividers:
            ax.axhline(y, color="grey", linewidth=.5, alpha=.4)
        ax.grid(axis="x", alpha=.2)
        ax.set_title(title, loc="center", fontweight="normal", pad=14)
        ax.tick_params(axis="y", length=0, pad=8)
        left, right = ax.get_xlim()
        ax.set_xlim(left, right+.22*(right-left))
        if metric == "step_ms":
            ax.set_xscale("log")
            ax.set_xlim(.8, 100)
            ax.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50, 100]))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            ax.set_xlabel("Log scale · lower is faster")
        else:
            ax.set_xlabel("Higher is better")
        if metric == "native_score":
            ax.axvline(0, color="#667585", linewidth=.8, linestyle=(0, (3, 3)))
    axes[0].set_yticks(range(len(labels)), [f"{LABELS[label][0]}   ·   n={lookup[label, 'native_score']['n']}" for label in labels], fontsize=10)
    axes[0].set_ylim(len(labels)-.6, -.65)
    handles = [Line2D([], [], marker="o", linestyle="", color=color, label=family) for family, color, _ in GROUPS]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.6, .083), ncol=3, frameon=True, fontsize=10)
    fig.subplots_adjust(left=.315, right=.98, top=.86, bottom=.17, wspace=.22)
    footer(fig, ["Means and pointwise 95% bootstrap intervals · single-thread CPU · historical timing under varying load.",
                 "WAM planning uses B=16 and H=5 unless shown. Latency is averaged per episode, excludes environment steps and file writes, and reflects varying historical load.",
                 "Unequal sample support limits direct comparisons in the all-available view. Planner γ=1 versus critic training γ=0.99 limits critic interpretation."])
    save(fig, output/"model_comparison", "score_step_time_matched" if matched else "score_step_time")
    shutil.copyfile(source, output/"model_comparison"/source.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    setup()
    food = RUNS/"food-attraction-extension60-001/combined/food_attraction/figures/episodes.csv"
    combined(output, "food_attraction", "Food attraction and paired effects", food,
        [("position", "Position only"), ("nearest", "Nearest food"), ("median", "Median food")],
        [("nearest", "position", "Nearest − position", "nearest − position"),
         ("median", "position", "Median − position", "median − position")],
        ["Paired changes use the same 100 seeds and the positional-value-only reference. Absolute and paired intervals are preserved from the original analysis."])
    reward_order = [("mc_base", "Native reward"), ("native_no_turn", "Native without turn cost"),
        ("exploration_H5", "Exploration reward"),
        ("exploration_without_food_reward", "Without food reward"),
        ("exploration_without_ghost_reward", "Without ghost reward"),
        ("exploration_without_win_reward", "Without win reward"),
        ("exploration_without_inactivity_penalty", "Without inactivity penalty"),
        ("exploration_without_turn_penalty", "Without turn penalty"),
        ("exploration_without_early_death_penalty", "Without early-death penalty")]
    for label, _ in reward_order:
        COLORS.setdefault(label, "#287c9e" if label.startswith("exploration_without") else "#d17831")
    reward_pairs = [(label, "exploration_H5", name.replace("Without", "Remove"), "Remove "+label.removeprefix("exploration_without_"))
                    for label, name in reward_order if label.startswith("exploration_without")]
    reward_pairs.append(("native_no_turn", "mc_base", "Remove native turn cost", "Remove native turn cost"))
    combined(output, "reward_components", "Reward components and paired effects",
        RUNS/"reward-components-extension-002/combined/reward_components/figures/episodes.csv", reward_order, reward_pairs,
        ["Component removals are relative to exploration reward; native turn-cost removal is relative to native reward. All outcomes use native environment scoring."])
    actor_order = [("mc_base", "Uniform / zero"), ("actor", "PPO / zero"), ("critic", "Uniform / critic"),
                   ("actor_critic", "PPO / critic"), ("direct_ppo", "Direct greedy PPO")]
    actor_pairs = [(label, "mc_base", name+" − baseline", "") for label, name in actor_order if label != "mc_base"]
    combined(output, "actor_critic", "Actor, critic and direct PPO",
        RUNS/"selected-extensions-001/actor_critic/episodes.csv", actor_order, actor_pairs,
        ["All paired changes use uniform-continuation MC with zero terminal value as the baseline. Direct PPO performs no rollout planning.",
         "Planner γ=1; critic checkpoint γ=0.99. This discount mismatch limits interpretation of critic comparisons."])
    distributions(output)
    risk(output)
    model_comparison(output)
    model_comparison(output, matched=True)
    (output/"provenance.json").write_text(json.dumps(dict(bootstrap_seed=SEED, bootstrap_replicates=BOOTSTRAPS,
        inputs=[dict(path=str(path.relative_to(ROOT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in sorted(INPUTS)],
        style_reference="Hemoglobin project, 07_long_trajectory plotting scripts and experimental cavity-wall figures",
        method="Existing saved estimates and intervals reused. Actor baseline contrasts added from 28 matched seeds. KDE method and bandwidth preserved; food converted to percentage points. ECDFs added without smoothing.",
        original_estimate_checks="passed", simulations_run=0), indent=2)+"\n")
    shutil.copyfile(__file__, output/Path(__file__).name)
    print(f"Generated {len(list(output.glob('*/*.png')))} figures in {output}")


if __name__ == "__main__":
    main()
