"""Run a positional-value coefficient sensitivity check, preserving prior results."""
import os
os.environ.setdefault("MPLCONFIGDIR","/tmp/pacman-ablation-matplotlib")
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),*[str(ROOT.parent/p) for p in ("src","sampling/src","hybrid_planning/src")]]
from pacman_ablation.pipeline import Run,evaluate
from pacman_ablation.storage import publish
from review_completed_jobs import episode_figures,interval,save,table,SEED


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--weight",type=float,default=100.)
    args=parser.parse_args()
    if not np.isfinite(args.weight) or args.weight<=0:
        parser.error("--weight must be finite and positive")
    source=args.source.resolve(); output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    original=json.loads((source/"profile.json").read_text())
    profile=deepcopy(original)
    pairs=[]
    for case in profile["planner_configs"]:
        if case["label"]!="mc_base":
            old=case["label"]
            case["position_weight"]=args.weight
            case["label"]=f"{old}_W{args.weight:g}"
            pairs.append((case["label"],old))
    profile["planner_configs"]=[case for case in profile["planner_configs"] if case["label"]!="mc_base"]
    inputs=list((source/"data/evaluations").glob("*.json"))
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    publish(output/"profile.json",profile)
    publish(output/"source_hashes.json",hashes)
    for folder in ("src","scripts","tests"):
        for path in (ROOT/folder).rglob("*.py"):
            target=output/"code_snapshot"/path.relative_to(ROOT)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,target)
    try:
        # Validate that the requested coefficient really scales each selected value.
        import torch
        from pacman_ablation.objectives import value
        record=json.loads(inputs[0].read_text())
        trace=(source/"data"/record["episode"]["trace_ref"]).read_text().splitlines()
        first=json.loads(trace[0])
        state=torch.load(source/"data"/first["state_ref"],weights_only=True)
        free=(~state["map"][0,0].bool()).nonzero().flip(-1)
        states={key:v.expand(len(free),*v.shape[1:]).clone() for key,v in state.items()}
        states["positions"][:,0]=free
        for strong,weak in pairs:
            a=next(c for c in profile["planner_configs"] if c["label"]==strong)
            b=next(c for c in original["planner_configs"] if c["label"]==weak)
            torch.testing.assert_close(value(a,None)(states),
                value(b,None)(states)*(args.weight/10),rtol=1e-6,atol=1e-5)
        print(f"PASS positional scaling; START {len(pairs)*profile['episodes_per_controller']} episodes at weight {args.weight:g}",flush=True)
        evaluate(Run(profile,output/"new_weight","cpu",backend="wam"))
        combined=output/"combined/position_depth"
        combined.mkdir(parents=True)
        sources=[(p,source/"data") for p in inputs]
        sources += [(p,output/"new_weight") for p in (output/"new_weight/evaluations").glob("*.json")]
        expected=(len(original["planner_configs"])+len(pairs))*profile["episodes_per_controller"]
        assert len(sources)==expected
        seen=set(); records=[]
        for path,data in sources:
            record=json.loads(path.read_text())
            key=record["settings"]["label"],record["episode"]["seed"]
            assert key not in seen; seen.add(key)
            record["episode"]["trace_ref"]=str((data/record["episode"]["trace_ref"]).resolve())
            record["source_record"]=str(path)
            publish(combined/"data/evaluations"/path.name,record)
            records.append(record)
        pooled=dict(original,planner_configs=original["planner_configs"]+profile["planner_configs"])
        publish(combined/"profile.json",pooled)
        figures=combined/"figures"; figures.mkdir()
        result=episode_figures(combined,figures,pooled)

        import matplotlib.pyplot as plt
        rng=np.random.default_rng(SEED)
        statistics=[]
        fig,axes=plt.subplots(1,3,figsize=(13,4.5))
        for ax,metric,scale,title in zip(axes,("food_fraction","native_score","turns"),
                                        (100,1,1),("Food change (percentage points)","Native score change","Episode length change (turns)")):
            for index,(strong,weak) in enumerate(pairs):
                a={r["episode"]["seed"]:r["episode"][metric] for r in records if r["settings"]["label"]==strong}
                b={r["episode"]["seed"]:r["episode"][metric] for r in records if r["settings"]["label"]==weak}
                assert a.keys()==b.keys()
                delta=np.array([a[seed]-b[seed] for seed in sorted(a)])*scale
                mean,low,high=interval(delta,rng)
                statistics.append(dict(variant=weak,metric=metric,scale=scale,mean=mean,low=low,high=high,seeds=len(a)))
                ax.scatter(delta,np.linspace(index-.1,index+.1,len(delta)),s=12,alpha=.4)
                ax.plot([low,high],[index,index],color="black")
                ax.scatter(mean,index,color="black",marker="D",s=24)
            ax.axvline(0,color="gray",linestyle="--",linewidth=.7)
            ax.set_yticks(range(len(pairs)),[p[1] for p in pairs] if ax is axes[0] else [])
            ax.set_xlabel(title); ax.invert_yaxis()
        fig.suptitle(f"Positional coefficient {args.weight:g} minus 10 · paired development seeds\nPointwise 95% bootstrap intervals")
        comparison_name="strong_minus_original" if args.weight>10 else "weak_minus_original"
        save(fig,figures,comparison_name)
        table(figures/f"{comparison_name}.csv",statistics)
        assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==digest for p,digest in hashes.items())
        publish(output/"result.json",dict(status="complete",new_episodes=len(pairs)*profile["episodes_per_controller"],
                                         old_inputs_unchanged=True,coefficient=args.weight,review=result,figures=str(figures)))
        print("COMPLETE combined coefficient comparison",flush=True)
    except BaseException:
        import traceback
        publish(output/"failure.json",dict(status="failed",traceback=traceback.format_exc()))
        raise


if __name__=="__main__":
    main()
