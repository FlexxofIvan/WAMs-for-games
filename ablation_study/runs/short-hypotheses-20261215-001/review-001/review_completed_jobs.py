"""Audit and plot completed short jobs without changing their raw results."""
import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path
import shutil
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/pacman-ablation-matplotlib")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BOOTSTRAPS = 5000
SEED = 4141
COLORS = {"uniform": "#2878b5", "stochastic": "#e68a2e", "greedy": "#38834a"}


def table(path, rows):
    if not rows:
        return
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(set().union(*(row.keys() for row in rows))))
        writer.writeheader()
        writer.writerows(rows)


def save(fig, output, name):
    fig.tight_layout()
    for extension in ("png", "pdf", "svg"):
        fig.savefig(output/f"{name}.{extension}", bbox_inches="tight")
    plt.close(fig)


def interval(values, rng):
    values = np.asarray(values, dtype=float)
    means = values[rng.integers(len(values), size=(BOOTSTRAPS, len(values)))].mean(axis=1)
    return float(values.mean()), *np.quantile(means, [.025, .975]).tolist()


def episodes(job):
    return [dict(json.loads(path.read_text()), origin=str(job))
            for path in sorted((job/"data/evaluations").glob("*.json"))]


def audit_episodes(job, records):
    seen = set()
    for record in records:
        episode = record["episode"]
        key = record["settings"]["label"], episode["seed"], record["backend"]
        assert key not in seen, key
        seen.add(key)
        trace = [json.loads(line) for line in (job/"data"/episode["trace_ref"]).read_text().splitlines()]
        assert len(trace) == episode["turns"]
        assert all(row["turn"] == turn and row["legal_mask"][row["action"]] for turn, row in enumerate(trace))
        assert abs(sum(row["score_delta"] for row in trace)-episode["native_score"]) < 1e-6
        assert sum(row["active_transitions"] for row in trace) == episode["active_transitions"]
        assert sum(row["allocated_transitions"] for row in trace) == episode["allocated_transitions"]
        assert all(row["active_transitions"] <= row["allocated_transitions"] for row in trace)
        for kind, field in (("capture", "captures"), ("capsule", "capsules")):
            assert sum(event["kind"] == kind for row in trace for event in row["events"]) == episode[field]
        assert episode["initial_food"]-episode["remaining_food"] == episode["collected_food"]
        assert abs(episode["food_fraction"]-episode["collected_food"]/episode["initial_food"]) < 1e-12
        assert episode["outcome"] in ("loss", "win", "truncation")


def episode_figures(job, output, profile):
    rng = np.random.default_rng(SEED)
    records = episodes(job)
    expected = len(profile["planner_configs"])*profile["episodes_per_controller"]
    assert len(records) == expected, (len(records), expected)
    audit_episodes(job, records)
    own_count = len(records)
    # The native turn-cost control has a different base objective from the other
    # component ablations. Import its matched native reference explicitly.
    if job.name == "reward_components":
        reference_job = job.parent/"native_caution"
        references = [r for r in episodes(reference_job) if r["settings"]["label"] == "mc_base"]
        if references:
            audit_episodes(reference_job, references)
            records.extend(references)
    if job.name == "actor_critic":
        source_job = job.parent/"risk_horizon"
        seeds = set(range(profile["seed_start"], profile["seed_start"]+profile["episodes_per_controller"]))
        for path in sorted((source_job/"data/tasks").glob("*/episode.json")):
            episode = json.loads(path.read_text())
            if episode["controller"] == "ppo" and episode["seed"] in seeds:
                records.append(dict(episode=episode, settings=dict(label="direct_ppo"),
                                    backend="none", origin=str(source_job)))

    groups = defaultdict(list)
    rows = []
    for record in records:
        episode = record["episode"]
        label = record["settings"]["label"]
        groups[label].append(episode)
        rows.append(dict(configuration=label, backend=record["backend"], origin=record["origin"],
                         **episode))
    labels = sorted(groups)
    table(output/"episodes.csv", rows)
    metrics = ("food_fraction", "native_score", "turns")
    titles = ("Ordinary food collected (%)", "Native score", "Episode length (turns)")
    scales = (100., 1., 1.)
    stats = []
    fig, axes = plt.subplots(1, 3, figsize=(max(12, len(labels)*1.2), 5))
    for ax, metric, title, scale in zip(axes, metrics, titles, scales):
        for index, label in enumerate(labels):
            values = np.array([episode[metric] for episode in groups[label]])*scale
            mean, low, high = interval(values, rng)
            stats.append(dict(configuration=label, metric=metric, scale=scale,
                              episodes=len(values), mean=mean, low=low, high=high))
            ax.scatter(np.linspace(index-.13, index+.13, len(values)), values,
                       s=14, alpha=.55, color="#2878b5")
            ax.plot([index, index], [low, high], color="black", linewidth=1.5)
            ax.scatter(index, mean, marker="D", s=24, color="black", zorder=4)
        ax.set(title=title)
        ax.set_xticks(range(len(labels)), labels, rotation=65, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle(f"{job.name} · development seeds · 1,000-turn limit\n"
                 "Seed points, means and pointwise 95% episode-bootstrap intervals", fontsize=11)
    save(fig, output, "food_score_length")
    table(output/"statistics.csv", stats)

    fig, ax = plt.subplots(figsize=(max(6, len(labels)*.7), 4))
    bottoms = np.zeros(len(labels))
    outcome_rows = []
    for outcome, color in (("win", "#38834a"), ("loss", "#c64848"), ("truncation", "#a9a9a9")):
        counts = [sum(e["outcome"] == outcome for e in groups[label]) for label in labels]
        ax.bar(range(len(labels)), counts, bottom=bottoms, color=color, label=outcome)
        bottoms += counts
        outcome_rows.extend(dict(configuration=label, outcome=outcome, count=count)
                            for label, count in zip(labels, counts))
    ax.set(ylabel="Episodes", title="Observed outcomes")
    ax.set_xticks(range(len(labels)), labels, rotation=65, ha="right", fontsize=8)
    ax.legend()
    save(fig, output, "outcomes")
    table(output/"outcomes.csv", outcome_rows)

    contrast_pairs = []
    if job.name == "native_caution":
        contrast_pairs = [("Native H20 − H5", "mc_long", "mc_base"),
                          ("Exploration H20 − H5", "exploration_H20", "exploration_H5"),
                          ("Exploration − native, H5", "exploration_H5", "mc_base"),
                          ("Exploration − native, H20", "exploration_H20", "mc_long")]
    elif job.name == "reward_components":
        contrast_pairs = [(label.replace("exploration_without_", "Remove "), label, "exploration_H5")
                          for label in labels if label.startswith("exploration_without_")]
        if "mc_base" in groups:
            contrast_pairs.append(("Remove native turn cost", "native_no_turn", "mc_base"))
    elif job.name == "food_attraction":
        contrast_pairs = [(label+" − position", label, "position") for label in ("nearest", "median")]
    elif job.name == "position_depth":
        contrast_pairs = [(label+" − off", label, "mc_base") for label in labels if label != "mc_base"]
    elif job.name == "candidate_repeats":
        contrast_pairs = [(label+" − R1", label, "shooting_base") for label in labels if label.startswith("shooting_R")]
        contrast_pairs.append(("CEM R2 − R1", "cem_R2", "cem_base"))
    elif job.name == "actor_critic":
        contrast_pairs = [(label+" − uniform/zero", label, "mc_base")
                          for label in ("actor", "critic", "actor_critic")]
    contrasts = []
    if contrast_pairs:
        fig, axes = plt.subplots(1, 3, figsize=(13, max(4, len(contrast_pairs)*.6)))
        for ax, metric, title, scale in zip(axes, metrics, titles, scales):
            for index, (name, first, second) in enumerate(contrast_pairs):
                a = {e["seed"]: e[metric] for e in groups[first]}
                b = {e["seed"]: e[metric] for e in groups[second]}
                seeds = sorted(a.keys() & b.keys())
                assert len(seeds) == profile["episodes_per_controller"]
                values = np.array([a[seed]-b[seed] for seed in seeds])*scale
                mean, low, high = interval(values, rng)
                contrasts.append(dict(contrast=name, metric=metric, scale=scale, paired_seeds=len(seeds),
                                      mean=mean, low=low, high=high))
                ax.scatter(values, np.linspace(index-.12, index+.12, len(values)), s=12, alpha=.4)
                ax.plot([low, high], [index, index], color="black", linewidth=1.8)
                ax.scatter(mean, index, marker="D", color="black", s=25, zorder=4)
            ax.axvline(0, color="gray", linestyle="--", linewidth=.8)
            ax.set_yticks(range(len(contrast_pairs)), [pair[0] for pair in contrast_pairs] if ax is axes[0] else [])
            ax.set_xlabel("Change in "+title.lower())
            ax.invert_yaxis()
            ax.grid(axis="x", alpha=.15)
        fig.suptitle("Paired-seed contrasts · pointwise 95% bootstrap intervals · exploratory")
        save(fig, output, "paired_effects")
        table(output/"paired_effects.csv", contrasts)
    return dict(own_episodes=own_count, plotted_episodes=len(records),
                outcomes={kind:sum(e["outcome"] == kind for episodes_ in groups.values() for e in episodes_)
                          for kind in ("win", "loss", "truncation")},
                audit="passed")


def wilson(p, n):
    z = 1.96
    center = (p+z*z/(2*n))/(1+z*z/n)
    half = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return center-half, center+half


def risk_figures(job, output, profile):
    rng = np.random.default_rng(SEED)
    tasks = [json.loads(p.read_text()) for p in sorted((job/"data/risk_tasks").glob("*.json"))]
    bank = json.loads((job/"data/state_bank.json").read_text())["roots"]
    roots = {r["root_id"]:r for r in bank}
    expected = sum(len(r["legal_actions"]) for r in bank)*6
    assert len(tasks) == expected
    rows = [row for task in tasks for row in task["rows"]]
    for task in tasks:
        records = sorted(task["rows"], key=lambda row:row["horizon"])
        assert len(task["samples"]) == profile["replicas_per_action"]
        assert len({s["seed"] for s in task["samples"]}) == len(task["samples"])
        assert len({row["samples"] for row in records}) == 1
        assert [row["deaths"] for row in records] == sorted(row["deaths"] for row in records)
        for row in records:
            assert row["horizon"] <= row["remaining_steps"]
            assert row["risk"] == row["deaths"]/row["samples"]
        for sample in task["samples"]:
            assert len(sample["prefixes"]) == sample["turns"]
            assert sample["death_step"] is None or sample["outcome"] == "loss"
    table(output/"risk_rows.csv", rows)
    lookup = {(r["root_id"],r["backend"],r["continuation"],r["action"],r["horizon"]):r for r in rows}
    horizons = profile["horizons"]
    stats = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for source, ax in zip(("ppo","random"), axes):
        source_roots = [r for r in bank if r["source"] == source and r["remaining_steps"] >= max(horizons)]
        episodes_ = sorted({r["episode_id"] for r in source_roots})
        draw = rng.integers(len(episodes_), size=(BOOTSTRAPS,len(episodes_)))
        for backend in ("wam","berkeley"):
            for policy in COLORS:
                curves = []
                for episode_id in episodes_:
                    selected = [r for r in source_roots if r["episode_id"] == episode_id]
                    curves.append([np.mean([lookup[r["root_id"],backend,policy,r["chosen_action"],h]["risk"] for r in selected]) for h in horizons])
                curves = np.array(curves)
                estimate = curves.mean(axis=0)
                lower, upper = np.quantile(curves[draw].mean(axis=1), [.025,.975], axis=0)
                ax.plot(horizons,estimate,color=COLORS[policy],linestyle="--" if backend=="wam" else "-",
                        label=f"{backend}/{policy}",marker=".",markersize=4)
                ax.fill_between(horizons,lower,upper,color=COLORS[policy],alpha=.07)
                stats.extend(dict(source=source,backend=backend,continuation=policy,horizon=h,
                                  risk=p,low=lo,high=hi,source_episodes=len(episodes_),roots=len(source_roots))
                             for h,p,lo,hi in zip(horizons,estimate,lower,upper))
        ax.set(title=f"{source.upper()} source · {len(source_roots)} roots / {len(episodes_)} episodes",
               xlabel="Horizon (turns)",ylim=(-.02,1.02))
        ax.grid(alpha=.15)
    axes[0].set_ylabel("Estimated death probability, source-chosen action")
    axes[1].legend(fontsize=7,ncol=2)
    fig.suptitle("Pointwise 95% episode-bootstrap bands; within-root Monte Carlo uncertainty shown separately",fontsize=10)
    save(fig,output,"risk_horizon")
    table(output/"risk_curve_statistics.csv",stats)

    fig, axes = plt.subplots(1,2,figsize=(11,4.7))
    pairs = []
    for key,real in lookup.items():
        if key[1] == "berkeley":
            model=lookup[key[0],"wam",key[2],key[3],key[4]]
            pairs.append((real,model))
    for ax,horizon in zip(axes,(10,30)):
        for source,color in (("ppo","#2878b5"),("random","#e68a2e")):
            first=True
            for real,model in pairs:
                if real["horizon"] != horizon or real["source"] != source:
                    continue
                x,y=real["risk"],model["risk"]
                xlo,xhi=wilson(x,real["samples"]); ylo,yhi=wilson(y,model["samples"])
                ax.errorbar(x,y,xerr=[[max(0,x-xlo)],[max(0,xhi-x)]],
                            yerr=[[max(0,y-ylo)],[max(0,yhi-y)]],fmt=".",color=color,
                            alpha=.22,capsize=1,label=source if first else None)
                first=False
        ax.plot([0,1],[0,1],color="black",linewidth=.8)
        ax.set(title=f"H={horizon}",xlabel="Berkeley sampled risk",ylabel="WAM sampled risk",
               xlim=(-.04,1.04),ylim=(-.04,1.04))
        ax.legend()
    fig.suptitle(f"All root/action/continuation pairs · {profile['replicas_per_action']} paths per estimate\n"
                 "Bars are 95% Wilson intervals for individual Monte Carlo estimates",fontsize=11)
    save(fig,output,"risk_calibration")

    fig,axes=plt.subplots(2,2,figsize=(10,6),sharex=True)
    heatmaps=[]
    for source,row_axes in zip(("ppo","random"),axes):
        # Choose a root by ID, independently of estimated risk.
        root=min((r for r in bank if r["source"]==source),key=lambda r:r["root_id"])
        actions=root["legal_actions"]
        for backend,ax in zip(("wam","berkeley"),row_axes):
            matrix=np.array([[lookup[root["root_id"],backend,"uniform",a,h]["risk"] for h in horizons] for a in actions])
            im=ax.imshow(matrix,vmin=0,vmax=1,cmap="magma",aspect="auto")
            ax.set(title=f"{source} / {backend} · real turn {root['turn']}",
                   yticks=range(len(actions)),yticklabels=actions,
                   xticks=range(len(horizons)),xticklabels=horizons,
                   xlabel="Horizon (turns)",ylabel="Legal action ID")
            for i,a in enumerate(actions):
                for j,h in enumerate(horizons):
                    value=matrix[i,j]
                    ax.text(j,i,f"{value:.2f}",ha="center",va="center",fontsize=7,color="white" if value<.65 else "black")
                    heatmaps.append(dict(root_id=root["root_id"],source=source,backend=backend,action=a,horizon=h,risk=value))
    fig.suptitle("Uniform continuation · illustrative roots chosen by ID",fontsize=11)
    fig.tight_layout(rect=(0,0,.92,.95))
    cax=fig.add_axes((.94,.18,.015,.6)); fig.colorbar(im,cax=cax,label="Sample death fraction")
    for extension in ("png","pdf","svg"):
        fig.savefig(output/f"action_horizon_heatmap.{extension}",bbox_inches="tight")
    plt.close(fig)
    table(output/"heatmap_rows.csv",heatmaps)
    table(output/"root_support.csv",[dict(source=r["source"],episode_id=r["episode_id"],
                  root_id=r["root_id"],turn=r["turn"],food_stage=r["food_stage"]) for r in bank])
    return dict(roots=len(bank),tasks=len(tasks),trajectories=sum(len(t["samples"]) for t in tasks),audit="passed")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if not (args.output/Path(__file__).name).exists():
        shutil.copyfile(__file__,args.output/Path(__file__).name)
    index=[]
    for planned in json.loads((args.queue/"plan.json").read_text()):
        job=args.queue/planned["name"]
        state_file=job/"job_status.json"
        if not state_file.exists() or json.loads(state_file.read_text())["status"]!="complete":
            continue
        output=args.output/job.name
        if output.exists():
            index.append(json.loads((output/"review.json").read_text()))
            continue
        output.mkdir()
        profile=json.loads((job/"profile.json").read_text())
        result=(risk_figures if profile["job_kind"]=="risk" else episode_figures)(job,output,profile)
        result=dict(job=job.name,bootstrap_replicates=BOOTSTRAPS,analysis_seed=SEED,**result)
        (output/"review.json").write_text(json.dumps(result,indent=2)+"\n")
        index.append(result)
        print(json.dumps(result),flush=True)
    (args.output/"index.json").write_text(json.dumps(index,indent=2)+"\n")


if __name__=="__main__":
    main()
