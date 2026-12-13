"""Common Berkeley evaluation interface."""

import argparse
from pathlib import Path

from .planners import PLANNERS
from .rollout import Config


def run_episode(
    method: str, config: Config, *, max_steps: int = 1000, render: bool = False
) -> dict:
    """Return one flat record with configuration, outcomes and decision costs."""
    raise NotImplementedError


def run_comparison(output: Path) -> None:
    """Write the 30-episode CPU pilot to a new CSV without overwriting results."""
    raise NotImplementedError


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--method", choices=PLANNERS)
    mode.add_argument("--comparison", type=Path, metavar="CSV")
    defaults = Config()
    for name, value in vars(defaults).items():
        parser.add_argument("--" + name.replace("_", "-"), type=type(value), default=value)

    args = vars(parser.parse_args())
    output = args.pop("comparison")
    method = args.pop("method")
    if output is not None:
        run_comparison(output)
    else:
        print(run_episode(method, Config(**args)))
