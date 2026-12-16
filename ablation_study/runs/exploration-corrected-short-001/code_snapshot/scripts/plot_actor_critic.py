"""Supplement the completed actor/critic review with factorial and PPO comparisons."""
import argparse
import csv
import json
from pathlib import Path
import shutil

from review_completed_jobs import interval, save, table, SEED, BOOTSTRAPS
import numpy as np
import matplotlib.pyplot as plt

LABELS = {
    "mc_base": "Uniform / zero",
    "actor": "PPO / zero",
    "critic": "Uniform / critic",
    "actor_critic": "PPO / critic",
    "direct_ppo": "Direct greedy PPO",
}
COLORS = dict(zip(LABELS, ("#777777", "#2878b5", "#e68a2e", "#38834a", "#87569a")))
CAVEAT = "Planner γ=1; critic checkpoint γ=0.99. Critic comparisons need matched-discount confirmation."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, required=True)
    args = parser.parse_args()
    output = args.review
    rng = np.random.default_rng(SEED)
    rows = list(csv.DictReader((output/"episodes.csv").open()))
    groups = {label: sorted([row for row in rows if row["configuration"] == label],
                             key=lambda row: int(row["seed"])) for label in LABELS}
    seed_sets = [{int(row["seed"]) for row in group} for group in groups.values()]
    assert seed_sets[0] and all(seeds == seed_sets[0] for seeds in seed_sets)
    count = len(seed_sets[0])
    assert all(len(group) == count for group in groups.values())
    for row in rows:
        path = Path(row["origin"])/"data"/row["trace_ref"]
        trace = [json.loads(line) for line in path.read_text().splitlines()]
        assert len(trace) == int(row["turns"])
        assert abs(sum(step["score_delta"] for step in trace)-float(row["native_score"])) < 1e-6
        assert all(step["legal_mask"][step["action"]] for step in trace)
    source_audit = dict(matched_seeds=sorted(seed_sets[0]), records=len(rows),
                        trace_and_score_checks="passed", bootstrap_replicates=BOOTSTRAPS,
                        analysis_seed=SEED, planner_gamma=1., critic_training_gamma=.99,
                        limitation=CAVEAT)

    def values(label, metric):
        return np.array([float(row[metric]) for row in groups[label]])

    fig, axes = plt.subplots(1,3,figsize=(13,5.4))
    metrics = (("food_fraction",100.,"Food collected (%)"),
               ("native_score",1.,"Native score"),("turns",1.,"Episode length (turns)"))
    for ax,(metric,scale,title) in zip(axes,metrics):
        for index,label in enumerate(LABELS):
            data=values(label,metric)*scale
            mean,low,high=interval(data,rng)
            ax.scatter(np.linspace(index-.13,index+.13,len(data)),data,color=COLORS[label],alpha=.5,s=15)
            ax.plot([index,index],[low,high],color=COLORS[label],linewidth=2)
            ax.scatter(index,mean,color=COLORS[label],marker="D",s=30,zorder=4)
        ax.set_xticks(range(len(LABELS)),LABELS.values(),rotation=45,ha="right",fontsize=8)
        ax.set_title(title)
        ax.grid(axis="y",alpha=.2)
    fig.suptitle(f"Actor/critic preview · {count} matched development seeds · MC H=5, B=16\n"
                 "Seed points, means and pointwise 95% bootstrap intervals",fontsize=11)
    fig.text(.5,.015,CAVEAT,ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.06,1,.92))
    for extension in ("png","pdf","svg"):
        fig.savefig(output/f"actor_critic_summary.{extension}",bbox_inches="tight")
    plt.close(fig)

    statistics=[]
    for name,pairs in (
        ("factorial_effects",[("Actor with zero tail","actor","mc_base"),
                             ("Actor with critic tail","actor_critic","critic"),
                             ("Critic with uniform continuation","critic","mc_base"),
                             ("Critic with PPO continuation","actor_critic","actor")]),
        ("paired_vs_ppo",[(LABELS[label]+" − direct PPO",label,"direct_ppo")
                          for label in LABELS if label!="direct_ppo"]),
    ):
        fig,axes=plt.subplots(1,3,figsize=(13,4.7))
        for ax,(metric,scale,title) in zip(axes,metrics):
            for index,(description,first,second) in enumerate(pairs):
                difference=(values(first,metric)-values(second,metric))*scale
                mean,low,high=interval(difference,rng)
                statistics.append(dict(figure=name,contrast=description,metric=metric,scale=scale,
                                       paired_seeds=count,mean=mean,low=low,high=high))
                ax.scatter(difference,np.linspace(index-.12,index+.12,len(difference)),s=12,alpha=.4)
                ax.plot([low,high],[index,index],color="black",linewidth=1.8)
                ax.scatter(mean,index,color="black",marker="D",s=25,zorder=4)
            ax.axvline(0,color="gray",linestyle="--",linewidth=.8)
            ax.set_yticks(range(len(pairs)),[p[0] for p in pairs] if ax is axes[0] else [])
            ax.invert_yaxis()
            ax.set_xlabel("Food change (percentage points)" if metric=="food_fraction" else "Change in "+title.lower())
            ax.grid(axis="x",alpha=.15)
        fig.suptitle("Paired development-seed effects · pointwise 95% bootstrap intervals",fontsize=11)
        fig.text(.5,.015,CAVEAT,ha="center",fontsize=9)
        fig.tight_layout(rect=(0,.07,1,.91))
        for extension in ("png","pdf","svg"):
            fig.savefig(output/f"{name}.{extension}",bbox_inches="tight")
        plt.close(fig)

    fig,ax=plt.subplots(figsize=(8,5.3))
    cost_rows=[]
    for label in LABELS:
        latency=np.array([1000*float(row["latency_s"])/int(row["turns"]) for row in groups[label]])
        food=values(label,"food_fraction")*100
        x,xlo,xhi=interval(latency,rng)
        y,ylo,yhi=interval(food,rng)
        ax.errorbar(x,y,xerr=[[x-xlo],[xhi-x]],yerr=[[y-ylo],[yhi-y]],fmt="o",
                    capsize=3,color=COLORS[label],label=LABELS[label])
        cost_rows.append(dict(configuration=label,latency_ms=x,latency_low=xlo,latency_high=xhi,
                              food_percent=y,food_low=ylo,food_high=yhi))
    ax.set_xscale("log")
    ax.set(xlabel="Mean inference/planning latency (ms/decision)",ylabel="Mean ordinary food collected (%)",
           title=f"Performance versus measured cost · {count} matched seeds\nPointwise 95% episode-bootstrap intervals")
    ax.legend(fontsize=8,loc="best")
    ax.grid(alpha=.15)
    fig.text(.5,.01,CAVEAT,ha="center",fontsize=8)
    fig.tight_layout(rect=(0,.05,1,1))
    for extension in ("png","pdf","svg"):
        fig.savefig(output/f"performance_cost.{extension}",bbox_inches="tight")
    plt.close(fig)
    table(output/"factorial_and_ppo_statistics.csv",statistics)
    table(output/"performance_cost_statistics.csv",cost_rows)
    (output/"supplemental_audit.json").write_text(json.dumps(source_audit,indent=2)+"\n")
    shutil.copyfile(__file__,output/Path(__file__).name)
    print(json.dumps(source_audit))


if __name__=="__main__":
    main()
