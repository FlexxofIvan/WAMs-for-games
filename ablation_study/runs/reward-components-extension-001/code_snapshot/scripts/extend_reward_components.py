"""Add development seeds and plot pooled reward-component results without overwriting inputs."""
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
    args=parser.parse_args()
    source=args.source.resolve()
    output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    inputs=list((source/"reward_components/data/evaluations").glob("*.json"))
    inputs += [p for p in (source/"native_caution/data/evaluations").glob("*.json")
               if json.loads(p.read_text())["settings"]["label"]=="mc_base"]
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    profile=json.loads((source/"reward_components/profile.json").read_text())
    baseline=next(c for c in json.loads((source/"native_caution/profile.json").read_text())["planner_configs"]
                  if c["label"]=="mc_base")
    assert len(inputs)==90
    profile["planner_configs"].append(baseline)
    old_seeds={json.loads(p.read_text())["episode"]["seed"] for p in inputs}
    assert old_seeds==set(range(10,20))
    profile.update(seed_start=20,episodes_per_controller=10)
    publish(output/"new_profile.json",profile)
    publish(output/"source_hashes.json",hashes)
    snapshot=output/"code_snapshot"
    for folder in ("src","scripts"):
        for p in (ROOT/folder).rglob("*.py"):
            target=snapshot/p.relative_to(ROOT)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(p,target)
    try:
        print("START seeds 20–29: eight reward settings plus native reference",flush=True)
        evaluate(Run(profile,output/"new_seeds","cpu",backend="wam"))
        combined=output/"combined/reward_components"
        combined.mkdir(parents=True)
        records=[(p,source/"reward_components/data") for p in inputs if "reward_components" in p.parts]
        records += [(p,source/"native_caution/data") for p in inputs if "native_caution" in p.parts]
        records += [(p,output/"new_seeds") for p in (output/"new_seeds/evaluations").glob("*.json")]
        assert len(records)==180
        seen=set()
        for path,data in records:
            record=json.loads(path.read_text())
            key=(record["settings"]["label"],record["episode"]["seed"],record["backend"])
            assert key not in seen,key
            seen.add(key)
            record["episode"]["trace_ref"]=str((data/record["episode"]["trace_ref"]).resolve())
            record["source_record"]=str(path)
            publish(combined/"data/evaluations"/path.name,record)
        pooled=dict(profile,seed_start=10,episodes_per_controller=20)
        publish(combined/"profile.json",pooled)
        figures=combined/"figures"
        figures.mkdir()
        result=episode_figures(combined,figures,pooled)
        assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==digest for p,digest in hashes.items())
        publish(output/"result.json",dict(status="complete",new_episodes=90,pooled_episodes=180,
                                         figures=str(figures),old_inputs_unchanged=True,review=result))
        print("COMPLETE combined 20-seed figures",flush=True)
    except BaseException:
        publish(output/"failure.json",dict(status="failed",traceback=traceback.format_exc()))
        raise


if __name__=="__main__":
    main()
