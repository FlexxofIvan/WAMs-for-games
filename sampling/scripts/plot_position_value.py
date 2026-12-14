"""Precompute and plot legal three-move walk counts on the Berkeley maze."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pacman_wam.envs.berkeley import BerkeleyEnv

from pacman_sampling.position_value import trajectory_counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("results/position_value"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    env = BerkeleyEnv()
    try:
        env.reset(seed=0)
        grid = env._game.data.layout.walls
        # Berkeley uses [x, y], with y increasing upwards.
        walls = np.array([[grid[x][y] for x in range(grid.width)]
                          for y in range(grid.height)], dtype=bool)
    finally:
        env.close()

    counts = trajectory_counts(walls, args.length)
    archive = args.output / f"walk_counts_h{args.length}.npz"
    figure = args.output / f"walk_counts_h{args.length}.png"
    if archive.exists() or figure.exists():
        raise FileExistsError("Choose a new output directory to preserve existing maps")
    np.savez(archive, walls=walls, counts=counts, length=args.length)

    fig, ax = plt.subplots(figsize=(9, 9))
    ax.set_facecolor("#202020")
    shown = ax.imshow(np.ma.array(counts, mask=walls), origin="lower",
                      cmap="viridis", interpolation="nearest")
    for row, col in np.argwhere(~walls):
        ax.text(col, row, str(counts[row, col]), ha="center", va="center",
                fontsize=5, color="white" if counts[row, col] < counts.max()/2 else "black")
    ax.set(title=f"Legal {args.length}-move trajectories per position",
           xlabel="Column (Berkeley x)", ylabel="Row (Berkeley y)")
    fig.colorbar(shown, ax=ax, label="Number of move sequences")
    fig.tight_layout()
    fig.savefig(figure, dpi=180)
    plt.close(fig)
    print(f"Saved map and figure in {args.output}")
    print(f"Walkable cells {int((~walls).sum())}, count range "
          f"{counts[~walls].min()}–{counts[~walls].max()}")


if __name__ == "__main__":
    main()
