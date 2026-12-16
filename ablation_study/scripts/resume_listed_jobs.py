"""Finish the saved long-study queue with immutable task publication."""
import argparse
import hashlib
import json
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), *[str(ROOT.parent / p) for p in
                ("src", "sampling/src", "hybrid_planning/src")]]
from pacman_ablation.pipeline import Run, risk, evaluate
from pacman_ablation.job_reports import report
from pacman_ablation.storage import publish


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    provenance = json.loads((source / "provenance.json").read_text())
    for path_key, hash_key in (("checkpoint", "checkpoint_sha256"),
                               ("wam_checkpoint", "wam_checkpoint_sha256")):
        assert digest(Path(provenance[path_key])) == provenance[hash_key]
    existing = {str(p): digest(p) for p in source.rglob("*.json")}
    publish(output / "existing_hashes.json", existing)
    publish(output / "started.json", dict(status="running", source=str(source),
                                           completed_risk_tasks=len(list((source / "risk_horizon/data/risk_tasks").glob("*.json")))))
    (output / "resume_listed_jobs.py").write_text(Path(__file__).read_text())
    try:
        for name, stage in (("risk_horizon", risk), ("backend_comparison", evaluate)):
            profile = json.loads((source / name / "profile.json").read_text())
            directory = output / name
            directory.mkdir()
            publish(directory / "profile.json", profile)
            original_data = source / name / "data"
            if original_data.exists():
                (directory / "data").symlink_to(original_data, target_is_directory=True)
            else:
                (directory / "data").mkdir()
            print(f"START {name}", flush=True)
            stage(Run(profile, directory / "data", "cpu", threads=1, backend="both", resume=True))
            result = report(directory, profile)
            publish(directory / "result.json", dict(status="complete", **result))
            print(f"COMPLETE {name}", flush=True)
        assert all(digest(Path(path)) == checksum for path, checksum in existing.items())
        publish(output / "result.json", dict(status="complete", existing_inputs_unchanged=True))
    except BaseException:
        publish(output / "failure.json", dict(status="failed", traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
