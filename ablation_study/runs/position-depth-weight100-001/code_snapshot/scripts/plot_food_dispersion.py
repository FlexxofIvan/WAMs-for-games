"""Plot remaining-food RMS radius from saved, completed episode traces."""
import os
os.environ.setdefault("MPLCONFIGDIR","/tmp/pacman-ablation-matplotlib")
os.environ["OPENBLAS_NUM_THREADS"]="1"
import argparse
import csv
import json
from pathlib import Path
import shutil
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def radius(points):
    if len(points)==0:
        return float("nan")
    centered=points-points.mean(axis=0)
    return float(np.sqrt(np.mean(np.sum(centered**2,axis=1))))


def write(path,rows):
    with path.open("x",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,nargs="+",required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    assert radius(np.array([[0.,0.],[2.,0.]]))==1.
    assert radius(np.array([[9.,3.],[11.,3.]]))==1.
    assert radius(np.array([[2.,3.]]))==0.
    assert np.isnan(radius(np.empty((0,2))))
    labels=("position","median","nearest")
    records={label:{} for label in labels}
    for source in args.source:
        for path in sorted((source/"evaluations").glob("*.json")):
            record=json.loads(path.read_text())
            label=record["settings"]["label"]
            if label not in records:
                continue
            seed=record["episode"]["seed"]
            assert seed not in records[label],(label,seed)
            records[label][seed]=(record,source,path)
    seeds=sorted(set.intersection(*(set(records[label]) for label in labels)))
    if not seeds:
        raise ValueError("no common completed seeds")
    args.output.mkdir(parents=True,exist_ok=False)
    raw=[]
    curves={label:[] for label in labels}
    by_fraction={label:[] for label in labels}
    fractions=np.arange(0.,1.,.05)
    provenance=[]
    for label in labels:
        for seed in seeds:
            record,source,path=records[label][seed]
            episode=record["episode"]
            trace=[json.loads(line) for line in (source/episode["trace_ref"]).read_text().splitlines()]
            assert len(trace)==episode["turns"]
            values=[]; stages=[]
            for row in trace:
                state=torch.load(source/row["state_ref"],weights_only=True,map_location="cpu")
                points=state["map"][0,1].bool().nonzero().numpy().astype(float)
                value=radius(points)
                collected=1-len(points)/episode["initial_food"]
                values.append(value); stages.append(collected)
                raw.append(dict(strategy=label,seed=seed,turn=row["turn"],remaining_food=len(points),
                                fraction_collected=collected,rms_radius_cells=value))
            curves[label].append(np.array(values))
            stages=np.array(stages); values=np.array(values)
            by_fraction[label].append(np.array([values[np.flatnonzero(stages>=f)[0]]
                if (stages>=f).any() else np.nan for f in fractions]))
            provenance.append(dict(strategy=label,seed=seed,record=str(path.resolve()),
                                   episode_turns=episode["turns"],settings=record["settings"]))
    write(args.output/"per_turn.csv",raw)
    rng=np.random.default_rng(4141)
    statistics=[]
    for name,xlabel in (("versus_turn","Real turn, observation before action"),
                       ("versus_food_collected","Ordinary food collected (%)")):
        fig,(ax,support)=plt.subplots(2,1,figsize=(9,6.5),sharex=True,
                                     gridspec_kw=dict(height_ratios=[3,1]))
        for label,color in zip(labels,("#777777","#e68a2e","#2878b5")):
            if name=="versus_turn":
                x=np.arange(max(map(len,curves[label])))
                matrix=np.full((len(seeds),len(x)),np.nan)
                for i,values in enumerate(curves[label]):
                    matrix[i,:len(values)]=values
            else:
                x=fractions*100
                matrix=np.array(by_fraction[label])
            means=[]; lows=[]; highs=[]; counts=[]
            for column in range(matrix.shape[1]):
                values=matrix[:,column]; values=values[np.isfinite(values)]
                n=len(values); counts.append(n)
                mean=float(values.mean()) if n else np.nan
                low=high=np.nan
                if n>=5:
                    boot=values[rng.integers(n,size=(2000,n))].mean(axis=1)
                    low,high=np.quantile(boot,[.025,.975])
                means.append(mean); lows.append(low); highs.append(high)
                statistics.append(dict(view=name,strategy=label,x=x[column],episodes=n,
                                       mean=mean,low=low,high=high))
            display="None (position baseline)" if label=="position" else label.capitalize()
            ax.plot(x,means,color=color,label=display)
            ax.fill_between(x,lows,highs,color=color,alpha=.15)
            support.plot(x,counts,color=color)
        ax.set(ylabel="RMS distance from food centroid (cells)",
               title=f"Remaining ordinary-food dispersion · {len(seeds)} matched development seeds")
        ax.legend()
        ax.grid(alpha=.15)
        support.set(xlabel=xlabel,ylabel="Episodes")
        support.grid(alpha=.15)
        fig.text(.5,.015,"Pointwise 95% bootstrap bands where n ≥ 5. Curves include only episodes supporting each x.",
                 ha="center",fontsize=9)
        fig.tight_layout(rect=(0,.04,1,1))
        for extension in ("png","pdf","svg"):
            fig.savefig(args.output/f"{name}.{extension}",bbox_inches="tight")
        plt.close(fig)
    write(args.output/"curve_statistics.csv",statistics)
    metadata=dict(seeds=seeds,episodes_per_strategy=len(seeds),analysis_seed=4141,bootstrap_replicates=2000,
                  formula="sqrt(mean(sum((food_xy - mean(food_xy))**2,axis=1)))",
                  units="Euclidean grid cells",capsules_excluded=True,
                  none_definition="legacy positional value retained, food attraction removed",
                  time_support="pre-action states only, no extrapolation after episode ends",
                  fraction_support="first observed attainment of each fraction, no extrapolation",
                  empty_food="undefined (NaN)",records=provenance,
                  limits=["descriptive dispersion, not prediction error","Euclidean distance ignores maze walls",
                          "later turns/fractions have changing episode support",
                          "coordinate-wise RMSE would be this value divided by sqrt(2)"])
    (args.output/"provenance.json").write_text(json.dumps(metadata,indent=2)+"\n")
    shutil.copyfile(__file__,args.output/Path(__file__).name)
    print(f"COMPLETE {len(seeds)} matched seeds per strategy, outputs {args.output}",flush=True)


if __name__=="__main__":
    main()
