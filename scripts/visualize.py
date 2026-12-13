import sys
import time
from pathlib import Path

import torch

from pacman_wam.data.pacman.action import PacmanAction
from pacman_wam.data.pacman.dataset import ObjectSpatialDataset
from pacman_wam.data.pacman.observation import PacmanObservation
from pacman_wam.models.pacman import ObjectOnlyModel
from pacman_wam.world_models.pacman import PacmanDynamics, PacmanWorldModel


ROOT = Path(__file__).resolve().parents[1]
BERKELEY = ROOT / "src/pacman_wam/third_party/multiagent"

sys.path.insert(0, str(BERKELEY))

from game import Configuration
from layout import Layout
from pacman import GameState
from graphicsDisplay import PacmanGraphics
from graphicsUtils import refresh


CHECKPOINT = ROOT / (
    "outputs/training_diagnostics/run-20261213-023829-Scde7o/"
    "lightning/object_only_nano/version_0/checkpoints/"
    "epoch=16-step=57868.ckpt"
)

DEVICE = "cuda"
HORIZON = 500
FRAME_TIME = 0.15
SEED = 42


class PacmanRenderer:
    def __init__(self, game):
        self.data = game.data.deepCopy()

        self.display = PacmanGraphics(
            zoom=1.0,
            frameTime=0,
        )

        self.display.initialize(self.data)

    def render(self, state, score):
        positions = state["positions"][0].cpu().tolist()
        directions = state["directions"][0].cpu().tolist()
        timers = state["scared_timers"][0].cpu().tolist()
        maps = state["map"][0].cpu().bool()

        data = self.data.deepCopy()
        data.score = score

        data._foodEaten = None
        data._capsuleEaten = None

        for i, agent in enumerate(data.agentStates):
            agent.configuration = Configuration(
                tuple(positions[i]),
                PacmanAction(directions[i]).to_berkeley(),
            )

            if i > 0:
                agent.scaredTimer = timers[i - 1]

        for x, y in self.data.food.asList():
            if not maps[1, y, x]:
                self.display.removeFood(
                    (x, y), self.display.food
                )
                data.food[x][y] = False

        for x, y in self.data.capsules:
            if not maps[2, y, x]:
                self.display.removeCapsule(
                    (x, y), self.display.capsules
                )
                data.capsules.remove((x, y))

        for i in range(len(data.agentStates)):
            data._agentMoved = i
            self.display.update(data)

        self.data = data

        refresh()

    def close(self):
        self.display.finish()


def load_model(layout, initial_state):
    weights = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True,
    )["state_dict"]

    predictor = ObjectOnlyModel(
        height=layout.height,
        width=layout.width,
        num_ghosts=4,
        object_hidden_dim=16,
        object_dim=16,
        action_head_hidden_dim=8,
        use_backbone=False,
    )

    predictor.load_state_dict(
        {
            key.removeprefix("model."): value
            for key, value in weights.items()
            if key.startswith("model.")
        },
        strict=True,
    )

    spawn = weights["objective.dynamics.ghost_spawn_positions"]

    if not torch.equal(spawn, initial_state["positions"][1:]):
        raise ValueError("Checkpoint ghost spawns do not match layout")

    return PacmanWorldModel(
        predictor=predictor,
        dynamics=PacmanDynamics(spawn),
    ).to(DEVICE).eval()


@torch.inference_mode()
def main():
    torch.manual_seed(SEED)

    layout = Layout(
        (BERKELEY / "layouts/originalClassic.lay")
        .read_text()
        .splitlines()
    )

    game = GameState()
    game.initialize(layout, 4)

    initial = ObjectSpatialDataset.encode(
        PacmanObservation.from_state(game)
    )

    model = load_model(layout, initial)

    state = {
        key: value.unsqueeze(0).to(DEVICE)
        for key, value in initial.items()
    }

    renderer = PacmanRenderer(game)
    score = 0.0

    try:
        for step in range(HORIZON):
            legal = model.dynamics.pacman_legal_actions(state)

            action = (
                torch.rand(legal.shape, device=DEVICE)
                .masked_fill(~legal, -1)
                .argmax(dim=-1)
            )

            state, reward, terminated = model.step(
                state,
                action,
                validate_actions=False,
            )

            score += reward.item()

            renderer.render(state, score)

            time.sleep(FRAME_TIME)

            if terminated.item():
                break

        print(f"Steps: {step + 1}")
        print(f"Score: {score}")

        input("Press Enter to close...")

    finally:
        renderer.close()


if __name__ == "__main__":
    main()