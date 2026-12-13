import random
import sys
from pathlib import Path

import torch

from pacman_wam.data.pacman.action import PacmanAction
from pacman_wam.data.pacman.dataset import ObjectSpatialDataset
from pacman_wam.data.pacman.observation import PacmanObservation


BERKELEY = Path(__file__).resolve().parents[1] / "third_party/multiagent"


class BerkeleyEnv:
    """Original Berkeley Pac-Man environment with a batched torch interface."""

    def __init__(self, max_episode_steps: int = 1000):
        if max_episode_steps < 1:
            raise ValueError("max_episode_steps must be positive")

        if str(BERKELEY) not in sys.path:
            sys.path.insert(0, str(BERKELEY))

        from layout import Layout
        from ghostAgents import DirectionalGhost

        self.num_envs = 1
        self.device = torch.device("cpu")
        self.max_episode_steps = max_episode_steps

        self._layout = Layout(
            (BERKELEY / "layouts/originalClassic.lay")
            .read_text()
            .splitlines()
        )

        self._ghosts = [
            DirectionalGhost(i)
            for i in range(1, 5)
        ]

        self._rng = random.Random()
        self._display = None

        self.reset()

    def reset(self, *, seed: int | None = None):
        from pacman import GameState

        if seed is not None:
            self._rng.seed(seed)

        self._game = GameState()
        self._game.initialize(self._layout, 4)

        self._length = 0
        self._terminated = False
        self._truncated = False

        return self.get_state(), self._info()

    def step(self, actions):
        from pacman import GameState

        actions = torch.as_tensor(actions)

        if actions.shape not in ((), (1,)) or actions.dtype not in (
            torch.int8,
            torch.uint8,
            torch.int16,
            torch.int32,
            torch.int64,
        ):
            raise ValueError("Expected one integer action")

        reward = 0.0

        if not (self._terminated or self._truncated):
            action = PacmanAction(actions.item()).to_berkeley()

            if action not in self._game.getLegalActions(0):
                raise ValueError("Illegal Pac-Man action")

            previous_score = self._game.getScore()

            try:
                self._game = self._game.generateSuccessor(0, action)

                for ghost in self._ghosts:
                    if self._game.isWin() or self._game.isLose():
                        break

                    distribution = ghost.getDistribution(self._game)

                    action = self._rng.choices(
                        list(distribution),
                        weights=list(distribution.values()),
                    )[0]

                    self._game = self._game.generateSuccessor(
                        ghost.index,
                        action,
                    )

            finally:
                GameState.explored.clear()

            reward = self._game.getScore() - previous_score

            self._length += 1
            self._terminated = (
                self._game.isWin() or self._game.isLose()
            )
            self._truncated = (
                not self._terminated
                and self._length >= self.max_episode_steps
            )

        return (
            self.get_state(),
            torch.tensor([reward], dtype=torch.float32),
            torch.tensor([self._terminated]),
            torch.tensor([self._truncated]),
            self._info(),
        )

    def reset_done(self):
        if self._terminated or self._truncated:
            return self.reset()

        return self.get_state(), self._info()

    def get_state(self):
        observation = PacmanObservation.from_state(self._game)
        state = ObjectSpatialDataset.encode(observation)

        return {
            key: value.unsqueeze(0)
            for key, value in state.items()
        }

    def set_state(self, state):
        """Initialize a new rollout from a nonterminal observation."""

        from game import Configuration, Grid
        from pacman import GameState

        template = self.get_state()

        if state.keys() != template.keys():
            raise ValueError("Unexpected state fields")

        values = {}

        for key, reference in template.items():
            value = state[key].detach().cpu()

            if value.shape == reference.shape[1:]:
                value = value.unsqueeze(0)

            if value.shape != reference.shape:
                raise ValueError(
                    f"Invalid shape for {key}: {value.shape}"
                )

            values[key] = value[0]

        maps = values["map"].bool()
        walls = torch.tensor(self._layout.walls.data).T

        if not torch.equal(maps[0], walls):
            raise ValueError("State walls do not match layout")

        game = GameState()
        game.initialize(self._layout, 4)

        food = Grid(
            self._layout.width,
            self._layout.height,
            False,
        )

        food.data = maps[1].T.tolist()

        game.data.food = food
        game.data.capsules = [
            (x, y)
            for y, x in maps[2].nonzero().tolist()
        ]

        for i, agent in enumerate(game.data.agentStates):
            agent.configuration = Configuration(
                tuple(values["positions"][i].tolist()),
                PacmanAction(
                    int(values["directions"][i])
                ).to_berkeley(),
            )

            if i > 0:
                agent.scaredTimer = int(
                    values["scared_timers"][i - 1]
                )

        self._game = game
        self._length = 0
        self._terminated = False
        self._truncated = False

        return self.get_state(), self._info()

    def get_action_mask(self):
        mask = torch.zeros(1, 5, dtype=torch.bool)

        if self._terminated or self._truncated:
            mask[0, 0] = True
        else:
            for action in self._game.getLegalActions(0):
                index = int(PacmanAction.from_berkeley(action))
                mask[0, index] = True

        return mask

    def sample_actions(self):
        legal = self.get_action_mask()[0].nonzero().flatten().tolist()

        return torch.tensor([self._rng.choice(legal)])

    def _info(self):
        return {
            "action_mask": self.get_action_mask(),
            "episode_length": torch.tensor([self._length]),
            "episode_return": torch.tensor(
                [self._game.getScore()],
                dtype=torch.float32,
            ),
        }

    def render(self, env_index: int = 0):
        if env_index != 0:
            raise IndexError(env_index)

        from graphicsDisplay import PacmanGraphics, InfoPane
        from graphicsUtils import clear_screen, refresh

        data = self._game.data.deepCopy()

        data.layout.food = data.food
        data.layout.capsules = data.capsules

        if self._display is None:
            self._display = PacmanGraphics(frameTime=0)
            self._display.initialize(data)
        else:
            clear_screen()

            self._display.layout = data.layout
            self._display.infoPane = InfoPane(
                data.layout,
                self._display.gridSize,
            )

            self._display.drawStaticObjects(data)
            self._display.drawAgentObjects(data)

        self._display.infoPane.updateScore(data.score)

        refresh()

    def close(self):
        if self._display is not None:
            self._display.finish()
            self._display = None