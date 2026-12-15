"""Select v2 checkpoints by development gameplay only, before final testing."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/nomad_v2/best.pt"))
    parser.add_argument("--selection", type=Path, default=Path("artifacts/nomad_v2/selection.json"))
    args = parser.parse_args()
    if args.checkpoint.exists() or args.selection.exists():
        raise ValueError("Selection artifacts already exist; preserve them and use new output paths")
    candidates = []
    expected = None
    for result_path in args.results:
        result = json.loads(result_path.read_text())
        metadata = result["metadata"]
        if metadata["eval_seed"] != 5000 or metadata["episodes"] != 20:
            raise ValueError("Only the designated 20 development seeds 5000-5019 may select a model")
        protocol = (metadata["eval_seed"], metadata["episodes"], metadata["max_steps"], metadata["samples"])
        if expected is not None and expected != protocol:
            raise ValueError("Candidate development protocols differ")
        expected = protocol
        rows = [r for r in result["episodes"] if r["controller"] == "v2"]
        if len(rows) != 20 or {r["seed"] for r in rows} != set(range(5000, 5020)):
            raise ValueError("Candidate lacks the complete development seed set")
        checkpoint = Path(metadata["checkpoint"])
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if digest != metadata["checkpoint_sha256"]:
            raise ValueError("Checkpoint changed after evaluation")
        mean_return = sum(r["return"] for r in rows) / len(rows)
        candidates.append(dict(checkpoint=str(checkpoint), sha256=digest, results=str(result_path),
                               mean_return=mean_return, summary=result["summary"]["v2"]))
    chosen = max(candidates, key=lambda c: c["mean_return"])
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(chosen["checkpoint"], args.checkpoint)
    selection = dict(criterion="highest v2 mean game return on development seeds 5000-5019",
                     candidates=candidates, selected_source=chosen["checkpoint"],
                     selected_checkpoint=str(args.checkpoint), sha256=chosen["sha256"],
                     final_test_seeds="30000-30029", test_outcomes_used_for_selection=False)
    args.selection.parent.mkdir(parents=True, exist_ok=True)
    args.selection.write_text(json.dumps(selection, indent=2))
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    main()
