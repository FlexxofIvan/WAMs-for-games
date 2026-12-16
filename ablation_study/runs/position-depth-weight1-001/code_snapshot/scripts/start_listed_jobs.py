"""Run the two remaining longer studies from the agreed hypothesis table."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from run_short_jobs import ROOT, execute_queue


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    stopped=ROOT/"runs/longer-pilots-20261216-001"
    risk=deepcopy(json.loads((stopped/"risk_horizon/profile.json").read_text()))
    risk.update(ordinary_roots=40,source_episodes_from=str(stopped/"risk_horizon/data"))
    reference=deepcopy(risk)
    reference.pop("source_episodes_from")
    reference.update(name="backend_comparison",job_kind="evaluation",episodes_per_controller=10)
    reference["planner_configs"]=[
        dict(label=f"{method}_{backend}",method=method,backend=backend,
             policy="uniform",value="zero",reward="native",
             config=dict(horizon=5,budget=16,gamma=1.))
        for method in ("mc","shooting","cem") for backend in ("wam","berkeley")]
    jobs=[dict(name="risk_horizon",profile=risk,estimated_minutes=100.),
          dict(name="backend_comparison",profile=reference,estimated_minutes=42.)]
    for job in jobs:
        path=output/job["name"]
        path.mkdir()
        (path/"profile.json").write_text(json.dumps(job["profile"],indent=2)+"\n")
    prior=json.loads((stopped/"provenance.json").read_text())
    for path_key,hash_key in (("checkpoint","checkpoint_sha256"),("wam_checkpoint","wam_checkpoint_sha256")):
        assert hashlib.sha256(Path(prior[path_key]).read_bytes()).hexdigest()==prior[hash_key]
    hashes={}
    for folder in ("scripts","src","tests"):
        for p in (ROOT/folder).rglob("*.py"):
            target=output/"code_snapshot"/p.relative_to(ROOT)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(p,target)
            hashes[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    provenance=dict(checkpoint=prior["checkpoint"],checkpoint_sha256=prior["checkpoint_sha256"],
                    wam_checkpoint=prior["wam_checkpoint"],wam_checkpoint_sha256=prior["wam_checkpoint_sha256"],
                    source_episodes_from=risk["source_episodes_from"],
                    reused_source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                         for p in (Path(risk["source_episodes_from"])/"tasks").glob("*/episode.json")},
                    code_hashes=hashes,device="cpu",torch_threads=1,
                    source_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                    seed_role="development: risk 50–69, backend comparison 50–59",
                    per_job_limit_seconds=10800,
                    limits=["no increased H or B in backend comparison",
                            "partial risk tasks from stopped pilot retained separately",
                            "runtime projections are approximate and assume long episodes"])
    (output/"provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")
    (output/"plan.json").write_text(json.dumps(jobs,indent=2)+"\n")
    execute_queue(output,jobs,limit_seconds=10800)


if __name__=="__main__":
    main()
