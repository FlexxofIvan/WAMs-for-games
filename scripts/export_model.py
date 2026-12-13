from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT = ROOT / "pacman_wam_checkpoint/nano_pacman_wam.ckpt"
OUTPUT = ROOT / "src/pacman_wam/assets/nano_pacman_wam.pt"


def main():
    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True,
    )

    weights = checkpoint["state_dict"]

    predictor = {
        key.removeprefix("model."): value
        for key, value in weights.items()
        if key.startswith("model.")
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "predictor": predictor,
            "ghost_spawn_positions": weights[
                "objective.dynamics.ghost_spawn_positions"
            ],
        },
        OUTPUT,
    )

    print(f"Exported: {OUTPUT}")
    print(f"Size: {OUTPUT.stat().st_size / 1024:.2f} KB")


if __name__ == "__main__":
    main()