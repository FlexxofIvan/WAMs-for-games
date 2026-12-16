"""Extend completed study records with development seeds and pooled figures."""
import os
os.environ.setdefault("MPLCONFIGDIR","/tmp/pacman-ablation-matplotlib")
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),*[str(ROOT.parent/p) for p in ("src","sampling/src","hybrid_planning/src")]]
from pacman_ablation.pipeline import Run, evaluate
from pacman_ablation.storage import publish
from review_completed_jobs import episode_figures


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--count",type=int,default=10)
    parser.add_argument("--prefer-cpu",action="store_true",help="Attempt a scheduler priority increase; continue normally if unavailable")
    args=parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    source=args.source.resolve()
    output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    scheduling=dict(nice_before=os.getpriority(os.PRIO_PROCESS,0),priority_requested=args.prefer_cpu)
    if args.prefer_cpu:
        try:
            os.setpriority(os.PRIO_PROCESS,0,-5)
        except PermissionError as error:
            scheduling["priority_note"]=str(error)
    scheduling["nice_applied"]=os.getpriority(os.PRIO_PROCESS,0)
    publish(output/"scheduling.json",scheduling)
    if (source/"data/evaluations").is_dir():
        profile=json.loads((source/"profile.json").read_text())
        previous=[(p,source/"data") for p in (source/"data/evaluations").glob("*.json")]
    else:
        profile=json.loads((source/"reward_components/profile.json").read_text())
        baseline=next(c for c in json.loads((source/"native_caution/profile.json").read_text())["planner_configs"]
                      if c["label"]=="mc_base")
        profile["planner_configs"].append(baseline)
        previous=[(p,source/"reward_components/data") for p in (source/"reward_components/data/evaluations").glob("*.json")]
        previous += [(p,source/"native_caution/data") for p in (source/"native_caution/data/evaluations").glob("*.json")
                     if json.loads(p.read_text())["settings"]["label"]=="mc_base"]
    inputs=[p for p,_ in previous]
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    old_seeds={json.loads(p.read_text())["episode"]["seed"] for p in inputs}
    assert old_seeds==set(range(min(old_seeds),max(old_seeds)+1))
    labels={case["label"] for case in profile["planner_configs"]}
    for label in labels:
        seeds=[json.loads(p.read_text())["episode"]["seed"] for p in inputs
               if json.loads(p.read_text())["settings"]["label"]==label]
        assert len(seeds)==len(old_seeds) and set(seeds)==old_seeds
    first=max(old_seeds)+1
    profile.update(seed_start=first,episodes_per_controller=args.count)
    new_count=len(labels)*args.count
    total_count=len(inputs)+new_count
    publish(output/"new_profile.json",profile)
    publish(output/"source_hashes.json",hashes)
    snapshot=output/"code_snapshot"
    for folder in ("src","scripts"):
        for p in (ROOT/folder).rglob("*.py"):
            target=snapshot/p.relative_to(ROOT)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(p,target)
    try:
        print(f"START seeds {first}–{first+args.count-1}: {len(labels)} settings, {new_count} new episodes",flush=True)
        evaluate(Run(profile,output/"new_seeds","cpu",backend="wam"))
        combined=output/"combined"/profile["name"]
        combined.mkdir(parents=True)
        records=previous+[(p,output/"new_seeds") for p in (output/"new_seeds/evaluations").glob("*.json")]
        assert len(records)==total_count
        seen=set()
        for path,data in records:
            record=json.loads(path.read_text())
            key=(record["settings"]["label"],record["episode"]["seed"],record["backend"])
            assert key not in seen,key
            seen.add(key)
            record["episode"]["trace_ref"]=str((data/record["episode"]["trace_ref"]).resolve())
            record["source_record"]=str(path)
            publish(combined/"data/evaluations"/path.name,record)
        pooled=dict(profile,seed_start=min(old_seeds),episodes_per_controller=len(old_seeds)+args.count)
        publish(combined/"profile.json",pooled)
        figures=combined/"figures"
        figures.mkdir()
        result=episode_figures(combined,figures,pooled)
        assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==digest for p,digest in hashes.items())
        publish(output/"result.json",dict(status="complete",new_episodes=new_count,pooled_episodes=total_count,
                                         figures=str(figures),old_inputs_unchanged=True,review=result))
        print(f"COMPLETE combined {len(old_seeds)+args.count}-seed figures",flush=True)
    except BaseException:
        publish(output/"failure.json",dict(status="failed",traceback=traceback.format_exc()))
        raise


if __name__=="__main__":
    main()
