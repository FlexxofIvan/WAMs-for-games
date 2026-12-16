"""Run a bounded development preview and export figures and cost estimates."""
import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), *[str(ROOT.parent / p) for p in ("src", "sampling/src", "hybrid_planning/src")]]
os.environ.setdefault("MPLCONFIGDIR", "/tmp/pacman-ablation-matplotlib")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

from pacman_ablation import pipeline
from pacman_ablation.preview import figures, write_csv


def profiles(checkpoint):
    source = dict(name="first_checks_sources", frozen=False, layout="originalClassic",
                  turn_limit=1000, seed_start=10, episodes_per_controller=2,
                  ordinary_roots=4, replicas_per_action=8,
                  horizons=[1, 3, 5, 10, 15, 20, 30], ppo_checkpoint=str(checkpoint),
                  planner_configs=[])
    cases = []
    def add(label, method="mc", backend="wam", **settings):
        config = dict(horizon=5, budget=16)
        config.update(settings.pop("config", {}))
        row = dict(label=label, method=method, backend=backend, config=config, **settings)
        cases.append(row)
    for backend in ("wam", "berkeley"):
        for method in ("mc", "shooting", "cem"):
            add(method+"_base", method, backend)
    add("mc_long", config=dict(horizon=20))
    for horizon in (5, 20):
        add(f"exploration_H{horizon}", reward="exploration", config=dict(horizon=horizon))
    add("native_no_turn", reward="native_no_turn")
    for term in ("food_reward", "ghost_reward", "win_reward", "inactivity_penalty", "turn_penalty", "early_death_penalty"):
        add("exploration_without_"+term, reward="exploration", reward_parameters={term: 0.})
    for name in ("position", "nearest", "median"):
        add(name, value=name, food_weight=1.)
    for depth in (3, 4, 5):
        add(f"position_L{depth}", value="normalized_position", position_depth=depth)
    for repeats in (2, 4, 8):
        add(f"shooting_R{repeats}", "shooting", config=dict(repeats=repeats))
    add("cem_R2", "cem", config=dict(repeats=2))
    add("actor", policy="stochastic")
    add("critic", value="critic")
    add("actor_critic", policy="stochastic", value="critic")
    preview = dict(source, name="first_checks_previews", turn_limit=120, planner_configs=cases)
    return source, preview


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    args.checkpoint = args.checkpoint.resolve()
    if not args.checkpoint.is_file():
        parser.error("checkpoint does not exist")
    args.output.mkdir(parents=True, exist_ok=False)
    directory = args.output.resolve()
    source, preview = profiles(args.checkpoint)
    for name, profile in (("sources", source), ("previews", preview)):
        (directory / (name+".json")).write_text(json.dumps(profile, indent=2)+"\n")
    import torch
    torch.set_num_threads(1)
    provenance = dict(checkpoint=str(args.checkpoint),
                      checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                      commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                      status=subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True),
                      python=sys.version, torch=torch.__version__, machine=platform.platform(),
                      cuda_available=torch.cuda.is_available(), source_turn_limit=1000,
                      preview_turn_limit=120, seeds=[10, 11], seed_role="previously inspected development range")
    (directory / "provenance.json").write_text(json.dumps(provenance, indent=2)+"\n")
    timings = []
    def stage(name, function):
        print(f"START {name}", flush=True)
        started = time.perf_counter()
        try:
            result = function()
        except BaseException:
            timings.append(dict(stage=name, status="failed", seconds=time.perf_counter()-started))
            raise
        timings.append(dict(stage=name, status="passed", seconds=time.perf_counter()-started))
        (directory / "stage_timings.json").write_text(json.dumps(timings, indent=2)+"\n")
        print(f"DONE {name} {timings[-1]['seconds']:.2f}s", flush=True)
        return result

    def tests():
        with (directory / "tests.log").open("x") as stream:
            subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests", "-v"],
                           cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
    source_run = pipeline.Run(source, directory/"sources", "cpu", backend="both")
    preview_run = pipeline.Run(preview, directory/"previews", "cpu", backend="both")
    try:
        stage("unit_tests", tests)
        for name in ("collect", "bank", "risk"):
            stage("source_"+name, lambda name=name: getattr(pipeline, name)(source_run))
        stage("planner_previews", lambda: pipeline.evaluate(preview_run))
        stage("source_events", lambda: pipeline.mine(source_run))
        stage("saved_replay", lambda: pipeline.replay(source_run))
        stage("preliminary_figures", lambda: figures(directory))
        checks = [
            (1, "Branch and preservation", "checked", "isolated output, git provenance, exclusive publication tests"),
            (2, "Scientific roles and outcomes", "partial", "Berkeley execution, two development seeds; planner cap is 120 turns"),
            (3, "Shared pipeline and records", "partial", "complete source and planner traces; manifest and general acceptance gaps remain"),
            (4, "Risk versus horizon", "preview", "four roots, eight replicas, three continuations, both backends; low precision"),
            (5, "Learned versus real sampling", "preview", "matched roots and baseline planners; risk error/calibration figures"),
            (6, "Reward hiding and early death", "partial", "native/exploration and component previews; exact loss fixture; no causal claims"),
            (7, "Food and positional values", "partial", "nearest/median matched weight=1 and normalized depths 3/4/5; maze strategy analyses missing"),
            (8, "Budget and repeats", "partial", "B=16 repeat checks; independent optimism and matched H*B remain missing"),
            (9, "Ghost hunting", "unsupported", "capture fixtures checked; capsule-wait/chase detector and verified gallery missing"),
            (10, "Actor and critic", "preview", "native MC four combinations; direct PPO source episodes as reference"),
            (11, "CPU and CUDA efficiency", "partial", "measured CPU wall and planning time; serial risk; CUDA availability recorded"),
            (12, "Analysis artifacts", "partial", "source tables and PDF/SVG/PNG; small N, bootstrap and spatial analyses missing"),
            (13, "Completion criteria", "incomplete", "four full acceptance tests remain skipped; this preview is not completion certification"),
        ]
        write_csv(directory/"requirements_checks.csv",
                  [dict(goal_section=section, requirement=req, status=status, evidence=evidence)
                   for section, req, status, evidence in checks])
        status = dict(status="complete_preview", scientific_completion=False, stage_timings=timings)
    except BaseException:
        (directory / "failure.txt").write_text(traceback.format_exc())
        status = dict(status="failed", scientific_completion=False, stage_timings=timings)
        raise
    finally:
        (directory / "status.json").write_text(json.dumps(status, indent=2)+"\n")
    print(f"Preview artifacts saved in {directory}", flush=True)


if __name__ == "__main__":
    main()
