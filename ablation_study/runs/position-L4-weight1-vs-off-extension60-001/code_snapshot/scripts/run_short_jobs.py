"""Queue independent CPU hypothesis jobs with a runtime limit per job."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"), *[str(ROOT.parent/p) for p in ("src", "sampling/src", "hybrid_planning/src")]]
os.environ.setdefault("MPLCONFIGDIR", "/tmp/pacman-ablation-matplotlib")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

from pacman_ablation import pipeline
from pacman_ablation.job_reports import report


def status(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2)+"\n")
    temporary.replace(path)


def worker(directory):
    profile = json.loads((directory/"profile.json").read_text())
    run = pipeline.Run(profile, directory/"data", "cpu", backend=profile["backend"])
    stages = ("collect", "bank", "risk") if profile["job_kind"] == "risk" else ("evaluate",)
    if profile.get("source_episodes_from"):
        source=Path(profile["source_episodes_from"])
        original=json.loads((source.parent/"profile.json").read_text())
        for field in ("layout","turn_limit","ppo_checkpoint","seed_start","episodes_per_controller"):
            if original[field] != profile[field]:
                raise ValueError(f"incompatible reused source field {field}")
        seeds=set(range(profile["seed_start"],profile["seed_start"]+profile["episodes_per_controller"]))
        records=[json.loads(p.read_text()) for p in (source/"tasks").glob("*/episode.json")]
        for controller in ("ppo","random"):
            selected=[r["seed"] for r in records if r["controller"]==controller]
            if len(selected)!=len(seeds) or set(selected)!=seeds:
                raise ValueError("incomplete or duplicated source episode seeds")
        run.output.mkdir(parents=True,exist_ok=True)
        (run.output/"tasks").symlink_to((source/"tasks").resolve(),target_is_directory=True)
        stages=("bank","risk")

    started = time.monotonic()
    for name in stages:
        print(f"START {name}", flush=True)
        getattr(pipeline, name)(run)
        print(f"DONE {name}", flush=True)
    artifacts = report(directory, profile)
    status(directory/"result.json", dict(status="complete", seconds=time.monotonic()-started, **artifacts))


def prepare(directory, checkpoint, reference):
    import shutil
    directory.mkdir(parents=True, exist_ok=False)
    preview = json.loads((reference/"previews.json").read_text())
    cases = {case["label"]: case for case in preview["planner_configs"] if case["backend"] == "wam"}
    rates = {row["configuration"]: float(row["projected_50x1000_turn_wall_hours"])
             for row in csv.DictReader((reference/"figures/runtime_estimates.csv").open())}
    groups = [
        ("native_caution", 10, ["mc_base", "mc_long", "exploration_H5", "exploration_H20"]),
        ("reward_components", 10, ["exploration_H5", *[name for name in cases if name.startswith("exploration_without_")], "native_no_turn"]),
        ("food_attraction", 10, ["position", "nearest", "median"]),
        ("position_depth", 10, ["mc_base", "position", "position_L3", "position_L4", "position_L5"]),
        ("candidate_repeats", 10, ["mc_base", "shooting_base", "shooting_R2", "shooting_R4", "shooting_R8", "cem_base", "cem_R2"]),
        ("actor_critic", 8, ["mc_base", "actor", "critic", "actor_critic"]),
    ]
    jobs = []
    common = dict(layout="originalClassic", frozen=False, turn_limit=1000, seed_start=10,
                  ordinary_roots=16, replicas_per_action=32, horizons=[1,3,5,10,15,20,30],
                  ppo_checkpoint=str(checkpoint), backend="wam", job_kind="evaluation")
    for name, count, labels in groups:
        minutes = sum(rates[label+"/wam"] for label in labels)*count/50*60
        if minutes >= 20:
            raise ValueError(f"{name} estimated above 20 minutes")
        profile = dict(common, name=name, episodes_per_controller=count,
                       planner_configs=[cases[label] for label in labels])
        jobs.append(dict(name=name, profile=profile, estimated_minutes=minutes))
    timing = json.loads((reference/"figures/runtime_summary.json").read_text())
    risk_minutes = timing["risk_40roots_128replicas_hours"]*60*16/40*32/128
    risk = dict(common, name="risk_horizon", episodes_per_controller=10,
                backend="both", job_kind="risk", planner_configs=[])
    # Run the short population diagnostic first, then the independent comparisons.
    jobs.insert(0, dict(name="risk_horizon", profile=risk, estimated_minutes=risk_minutes))
    for job in jobs:
        path = directory/job["name"]
        path.mkdir()
        (path/"profile.json").write_text(json.dumps(job["profile"], indent=2)+"\n")
    hashes = {}
    for folder in ("src", "scripts", "tests"):
        for source in (ROOT/folder).rglob("*.py"):
            relative = source.relative_to(ROOT)
            target = directory/"code_snapshot"/relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            hashes[str(relative)] = hashlib.sha256(source.read_bytes()).hexdigest()
    provenance = dict(checkpoint=str(checkpoint), checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                      commit=subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip(),
                      dirty_status=subprocess.check_output(["git","status","--short"], cwd=ROOT, text=True),
                      code_hashes=hashes, machine=platform.platform(), seeds="10 onward, previously inspected development range",
                      device="cpu", torch_threads=1, queue_mode="sequential", per_job_limit_seconds=1140,
                      estimate_reference=str(reference), estimates_are_linear=True)
    (directory/"provenance.json").write_text(json.dumps(provenance, indent=2)+"\n")
    (directory/"plan.json").write_text(json.dumps(jobs, indent=2)+"\n")
    return jobs


def execute_queue(directory, jobs, limit_seconds=1140):
    progress = dict(status="running", pid=os.getpid(), jobs=[])
    status(directory/"queue_status.json", progress)
    for job in jobs:
        record = dict(name=job["name"], status="running", estimated_minutes=job["estimated_minutes"])
        progress["jobs"].append(record)
        status(directory/"queue_status.json", progress)
        print(f"START {job['name']} estimate={job['estimated_minutes']:.1f}min", flush=True)
        started = time.monotonic()
        path = directory/job["name"]
        with (path/"job.log").open("x") as log:
            child = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()),
                                      "--worker", "--output", str(path)],
                                      cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            record["pid"] = child.pid
            status(directory/"queue_status.json", progress)
            try:
                code = child.wait(timeout=limit_seconds)
                record["status"] = "complete" if code == 0 else "failed"
                record["returncode"] = code
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                record["status"] = "time_limit"
            record["seconds"] = time.monotonic()-started
        status(path/"job_status.json", record)
        status(directory/"queue_status.json", progress)
        print(f"END {record['name']} {record['status']} {record['seconds']:.1f}s", flush=True)
    progress["status"] = "complete" if all(j["status"] == "complete" for j in progress["jobs"]) else "finished_with_incomplete_jobs"
    status(directory/"queue_status.json", progress)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--reference", type=Path, default=ROOT/"runs/first-checks-20261215-001")
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    directory = args.output.resolve()
    if args.worker:
        worker(directory)
        return
    if args.checkpoint is None or not args.checkpoint.is_file():
        parser.error("select an existing --checkpoint")
    jobs = prepare(directory, args.checkpoint.resolve(), args.reference.resolve())
    execute_queue(directory, jobs)


if __name__ == "__main__":
    main()
