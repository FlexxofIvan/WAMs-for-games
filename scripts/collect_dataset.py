"""Collect train and validation using one config and the existing collector."""

import argparse
from pathlib import Path

from omegaconf import OmegaConf

from collect import main as collect


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
    "--config",
    type=Path,
    default=Path("configs/collect.yaml"),
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    config = OmegaConf.to_container(OmegaConf.load(args.config), resolve=True)
    if (not isinstance(config, dict) or set(config) != {"common", "train", "validation"}
            or not all(isinstance(value, dict) for value in config.values())):
        parser.error("Expected common, train and validation mappings")

    commands = []
    outputs = []
    for subset in ("train", "validation"):
        settings = {**config["common"], **config[subset]}
        if "output" not in settings:
            parser.error(f"Missing {subset}.output")
        outputs.append(Path(settings["output"]).resolve())
        command = []
        for key, value in settings.items():
            if value is not None:
                command.append("--" + key.replace("_", "-"))
                command.extend(str(v) for v in (value if isinstance(value, list) else [value]))
        commands.append((subset, command))
    if outputs[0] == outputs[1]:
        parser.error("Train and validation output directories must differ")

    # Check both splits before writing any episodes. Each actual collection
    # rechecks exclusive output protection and initializes its own random seed.
    for _, command in commands:
        collect(command + ["--dry-run"])
    if args.dry_run:
        return
    for subset, command in commands:
        print(f"Collecting {subset}", flush=True)
        collect(command)


if __name__ == "__main__":
    main()
