"""Start three bounded development pilots using the existing CPU queue worker."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from run_short_jobs import ROOT, execute_queue

os.environ["PYTHONDONTWRITEBYTECODE"]="1"


def prepare(output, source):
    import torch
    from pacman_wam.envs.pacman import CHECKPOINT

    output.mkdir(parents=True,exist_ok=False)
    risk=deepcopy(json.loads((source/"risk_horizon/profile.json").read_text()))
    actor=deepcopy(json.loads((source/"actor_critic/profile.json").read_text()))
    checkpoint=Path(risk["ppo_checkpoint"])
    metadata=torch.load(checkpoint,map_location="cpu",weights_only=True)
    gamma=float(metadata["args"]["gamma"])
    risk.update(seed_start=50,episodes_per_controller=20,ordinary_roots=32,
                replicas_per_action=128)
    actor.update(seed_start=50,episodes_per_controller=10)
    for case in actor["planner_configs"]:
        case["config"].update(horizon=10,budget=128,gamma=gamma)
    reference=deepcopy(risk)
    reference.update(name="backend_reference",job_kind="evaluation",episodes_per_controller=8,
        planner_configs=[dict(label="mc_"+backend,method="mc",backend=backend,
                         policy="uniform",value="zero",reward="native",
                         config=dict(horizon=10,budget=64,gamma=gamma))
                         for backend in ("wam","berkeley")])
    jobs=[
        dict(name="risk_horizon",profile=risk,estimated_minutes=71.,
             estimate_basis="scaled measured 16-root/32-replica job to 32 roots/128 replicas"),
        dict(name="actor_critic",profile=actor,estimated_minutes=60.,
             estimate_basis="rough CPU scaling in horizon, batch size and episode turns"),
        dict(name="backend_reference",profile=reference,estimated_minutes=80.,
             estimate_basis="scaled baseline CPU rate to H=10,B=64 and eight 1000-turn episodes per backend"),
    ]
    for job in jobs:
        path=output/job["name"]
        path.mkdir()
        (path/"profile.json").write_text(json.dumps(job["profile"],indent=2)+"\n")
    hashes={}
    for folder in ("src","scripts","tests"):
        for path in (ROOT/folder).rglob("*.py"):
            target=output/"code_snapshot"/path.relative_to(ROOT)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,target)
            hashes[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    provenance=dict(checkpoint=str(checkpoint),
                    checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                    wam_checkpoint=str(CHECKPOINT),
                    wam_checkpoint_sha256=hashlib.sha256(Path(str(CHECKPOINT)).read_bytes()).hexdigest(),
                    critic_gamma=gamma,torch_version=torch.__version__,
                    cuda_available=torch.cuda.is_available(),torch_threads=1,
                    source_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                    dirty_status=subprocess.check_output(["git","status","--short"],cwd=ROOT,text=True),
                    code_hashes=hashes,device="cpu",mode="sequential development pilots",
                    seed_role="50 onward within previously inspected 0–99 range",
                    time_limit_seconds_per_job=7200,
                    limitations=["runtime estimates are rough and state dependent",
                                 "not a frozen final campaign",
                                 "actor/critic comparison is internally discount-matched",
                                 "comparisons with earlier actor jobs also change H and B"],
                    previous_results_preserved=True)
    (output/"provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")
    (output/"plan.json").write_text(json.dumps(jobs,indent=2)+"\n")
    return jobs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=ROOT/"runs/short-hypotheses-20261215-001")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    output=args.output.resolve()
    jobs=prepare(output,args.source.resolve())
    execute_queue(output,jobs,limit_seconds=7200)


if __name__=="__main__":
    main()
