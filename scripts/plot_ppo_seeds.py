"""Plot learning curves for directories containing one TensorBoard run per seed."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/ppo/seed_curves.png"))
    args = parser.parse_args()
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 7), layout="constrained")
    tags = ["charts/episode_return_mean100", "losses/approx_kl"]
    for group in args.groups:
        runs = {}
        reference = None
        for path in sorted(group.glob("*/config.json")):
            config = json.loads(path.read_text())
            seed = config.pop("seed")
            for key in ("run_name", "log_dir"):
                config.pop(key, None)
            if reference is not None and config != reference:
                parser.error(f"{group}: training configurations differ")
            reference = config
            if seed in runs:
                parser.error(f"{group}: duplicate seed {seed}")
            log = EventAccumulator(str(path.parent), size_guidance={"scalars": 0})
            log.Reload()
            if any(tag not in log.Tags()["scalars"] for tag in tags):
                parser.error(f"{path.parent}: waiting for both logged metrics")
            runs[seed] = [{v.step: v.value for v in log.Scalars(tag)} for tag in tags]
        if len(runs) < 2:
            parser.error(f"{group}: need at least two training seeds")
        color = axes[0]._get_lines.get_next_color()
        for i, ax in enumerate(axes):
            series = [metrics[i] for metrics in runs.values()]
            steps = sorted(set.intersection(*(set(s) for s in series)))
            if not steps:
                parser.error(f"{group}: no common training steps")
            data = np.array([[s[x] for x in steps] for s in series])
            avg, sd = data.mean(axis=0), data.std(axis=0, ddof=1)
            x = np.asarray(steps) / 1e6
            ax.plot(x, data.T, color=color, alpha=0.16, lw=0.7)
            ax.fill_between(x, avg - sd, avg + sd, color=color, alpha=0.15)
            ax.plot(x, avg, color=color, label=f"{group.name} (n={len(runs)})")
    axes[0].set_ylabel("Return (last 100 episodes)")
    axes[1].set_ylabel("Approximate KL")
    axes[1].set_xlabel("Environment steps (millions)")
    axes[0].legend()
    fig.suptitle("Training seeds · mean ± one sample SD")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(args.output, dpi=160)


if __name__ == "__main__":
    main()
