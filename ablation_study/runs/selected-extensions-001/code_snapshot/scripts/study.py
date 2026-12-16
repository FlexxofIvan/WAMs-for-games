"""Run bounded studies and offline artifact stages."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.extend(str(ROOT.parent / folder) for folder in ("src", "sampling/src", "hybrid_planning/src"))
from pacman_ablation import pipeline


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def shard(value):
    index, count = map(int, value.split("/"))
    if not 0 <= index < count:
        raise argparse.ArgumentTypeError("expected zero-based i/n with 0 <= i < n")
    return index, count


def main():
    commands = {stage.__name__: stage for stage in pipeline.STAGES}
    commands.update(campaign=pipeline.campaign, benchmark=pipeline.benchmark, merge=pipeline.merge)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["inspect", *commands])
    parser.add_argument("--profile", choices=["smoke", "pilot", "final"], required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--config", type=Path, help="Explicit JSON profile override")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--backend", choices=["both", "wam", "berkeley"], default="both")
    parser.add_argument("--workers", type=positive, default=1)
    parser.add_argument("--threads", type=positive, default=1)
    parser.add_argument("--batch-size", type=positive, default=128)
    parser.add_argument("--root-chunk", type=positive, default=1)
    parser.add_argument("--replica-chunk", type=positive, default=128)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--shard", type=shard, default=(0, 1))
    parser.add_argument("--inputs", type=Path, nargs="+")
    options = vars(parser.parse_args())
    command = options.pop("command")
    inputs = options.pop("inputs")
    config_path = options.pop("config")
    checkpoint = options.pop("checkpoint")
    profile = json.loads((config_path or ROOT / "configs" / (options["profile"] + ".json")).read_text())
    if checkpoint:
        profile["ppo_checkpoint"] = str(checkpoint.resolve())
    options["profile"] = profile

    if command == "inspect":
        # Per legal action across all roots, three continuations and selected backends.
        backends = 2 if options["backend"] == "both" else 1
        work = profile["ordinary_roots"] * profile["replicas_per_action"] * max(profile["horizons"])
        print(json.dumps(dict(profile=profile, stages=[stage.__name__ for stage in pipeline.STAGES],
                              risk_steps_per_action_upper_bound=work * 3 * backends,
                              status="development implementation",
                              checkpoint_exists=bool(profile["ppo_checkpoint"] and Path(profile["ppo_checkpoint"]).is_file())), indent=2))
        return

    if options["output"] is None:
        parser.error("--output is required")
    if (command == "merge") != bool(inputs):
        parser.error("--inputs is required exclusively for merge")
    run = pipeline.Run(**options)
    try:
        if command == "merge":
            pipeline.merge(run, inputs)
        else:
            commands[command](run)
    except NotImplementedError as error:
        parser.error(f"{error} is an implementation template")
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
