import sys
from importlib.resources import files
from pathlib import Path

import torch

from pacman_wam.data.pacman.action import PacmanAction
from pacman_wam.data.pacman.dataset import ObjectSpatialDataset
from pacman_wam.data.pacman.observation import PacmanObservation
from pacman_wam.models.pacman.object_only import ObjectOnlyModel
from pacman_wam.world_models.pacman.dynamics import PacmanDynamics
from pacman_wam.world_models.pacman.world_model import PacmanWorldModel

PACKAGE = files("pacman_wam")
CHECKPOINT = PACKAGE.joinpath("assets", "nano_pacman_wam.pt")
BERKELEY = Path(__file__).resolve().parents[1] / "third_party/multiagent"


class PacmanEnv:
    """Batched Pac-Man environment with torch-native observations and actions."""

    def __init__(
        self,
        num_envs: int = 1,
        device: str = "cpu",
        checkpoint_path: str | Path | None = None,
        backend: str | None = None,
        max_episode_steps: int = 1000,
        validate_actions: bool = True,
    ):
        if num_envs < 1 or max_episode_steps < 1:
            raise ValueError("num_envs and max_episode_steps must be positive")

        self.num_envs = num_envs
        self.device = torch.device(device)
        self.max_episode_steps = max_episode_steps
        self.validate_actions = validate_actions

        self.backend = backend or (
            "cuda_graphs" if self.device.type == "cuda" else "eager"
        )

        if self.backend not in ("eager", "compiled", "cuda_graphs"):
            raise ValueError(f"Unknown backend: {self.backend}")

        if self.backend == "cuda_graphs" and self.device.type != "cuda":
            raise ValueError("cuda_graphs requires CUDA")

        if str(BERKELEY) not in sys.path:
            sys.path.insert(0, str(BERKELEY))

        from layout import Layout
        from pacman import GameState

        self._layout = Layout(
            (BERKELEY / "layouts/originalClassic.lay")
            .read_text()
            .splitlines()
        )

        game = GameState()
        game.initialize(self._layout, 4)

        initial = ObjectSpatialDataset.encode(
            PacmanObservation.from_state(game)
        )

        self._initial = {
            k: v.to(self.device)
            for k, v in initial.items()
        }

        path = CHECKPOINT if checkpoint_path is None else Path(checkpoint_path)

        with path.open("rb") as stream:
            checkpoint = torch.load(
                stream,
                map_location="cpu",
                weights_only=True,
            )

        if "state_dict" in checkpoint:
            weights = checkpoint["state_dict"]

            predictor_weights = {
                k.removeprefix("model."): v
                for k, v in weights.items()
                if k.startswith("model.")
            }

            spawn = weights["objective.dynamics.ghost_spawn_positions"]

        else:
            predictor_weights = checkpoint["predictor"]
            spawn = checkpoint["ghost_spawn_positions"]

        predictor = ObjectOnlyModel(
            height=self._layout.height,
            width=self._layout.width,
            num_ghosts=4,
            object_hidden_dim=16,
            object_dim=16,
            action_head_hidden_dim=8,
            use_backbone=False,
        )

        predictor.load_state_dict(predictor_weights, strict=True)

        if not torch.equal(spawn, initial["positions"][1:]):
            raise ValueError("Checkpoint ghost spawns do not match layout")

        self.world_model = PacmanWorldModel(
            predictor,
            PacmanDynamics(spawn),
        ).to(self.device).eval()

        self._transition = self._advance

        if self.backend != "eager":
            self._transition = torch.compile(
                self._advance,
                fullgraph=True,
                dynamic=False,
                mode=(
                    "reduce-overhead"
                    if self.backend == "cuda_graphs"
                    else "default"
                ),
            )

        self._display = None
        self.reset()

    def _advance(self, state, actions, terminated, truncated, lengths, scores):
        active = ~(terminated | truncated)
        state, reward, done = self.world_model.step(
            state, actions, active=active, validate_actions=False,
        )
        lengths = lengths + active.long()
        terminated = terminated | (done & active)
        truncated = truncated | (active & ~done & (lengths >= self.max_episode_steps))
        scores = scores + reward
        legal = self.world_model.dynamics.pacman_legal_actions(state)
        legal = self._mask_done(legal, terminated | truncated)
        return state, reward, terminated, truncated, lengths, scores, legal

    @staticmethod
    def _mask_done(legal, done):
        # STOP is the only exposed action for frozen rows.
        legal = legal & ~done[:, None]
        legal[:, 0] |= done
        return legal

    def _refresh_mask(self):
        self._legal = self._mask_done(
            self.world_model.dynamics.pacman_legal_actions(self._state),
            self._terminated | self._truncated,
        )

    @torch.no_grad()
    def reset(self, *, seed: int | None = None):
        if seed is not None:
            torch.manual_seed(seed)
        self._state = {
            k: v.unsqueeze(0).expand(self.num_envs, *v.shape).clone()
            for k, v in self._initial.items()
        }
        self._terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._truncated = torch.zeros_like(self._terminated)
        self._lengths = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._scores = torch.zeros(self.num_envs, device=self.device)
        self._refresh_mask()
        return self._state.copy(), self._info()

    def _info(self):
        return {"action_mask": self._legal, "episode_length": self._lengths,
                "episode_return": self._scores}

    @torch.no_grad()
    def step(self, actions):
        actions = torch.as_tensor(actions, device=self.device)
        if actions.ndim == 0 and self.num_envs == 1:
            actions = actions.unsqueeze(0)
        if actions.shape != (self.num_envs,) or actions.dtype not in (
            torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64
        ):
            raise ValueError("Expected integer actions of shape (num_envs,)")
        actions = actions.long()
        if self.validate_actions:
            valid = self._legal.gather(1, actions.clamp(0, 4)[:, None]).squeeze(1)
            valid = valid & (actions >= 0) & (actions < 5)
            if not (valid | self._terminated | self._truncated).all().item():
                raise ValueError("Illegal action in an active environment")
        if self.backend == "cuda_graphs":
            torch.compiler.cudagraph_mark_step_begin()
        result = self._transition(
            self._state, actions, self._terminated, self._truncated,
            self._lengths, self._scores,
        )
        state, reward, terminated, truncated, lengths, scores, legal = result
        # Keep graph outputs alive independently of subsequent replays.
        if self.backend == "cuda_graphs":
            state = {k: v.clone() for k, v in state.items()}
            reward, terminated, truncated, lengths, scores, legal = (
                v.clone() for v in (reward, terminated, truncated, lengths, scores, legal)
            )
        self._state = state
        self._terminated, self._truncated = terminated, truncated
        self._lengths, self._scores, self._legal = lengths, scores, legal
        return state.copy(), reward, terminated, truncated, self._info()

    @torch.no_grad()
    def reset_done(self):
        done = self._terminated | self._truncated
        self._state = {
            k: torch.where(done.reshape(-1, *([1] * (v.ndim - 1))), self._initial[k], v)
            for k, v in self._state.items()
        }
        self._lengths = self._lengths.masked_fill(done, 0)
        self._scores = self._scores.masked_fill(done, 0)
        self._terminated = torch.zeros_like(done)
        self._truncated = torch.zeros_like(done)
        self._refresh_mask()
        return self._state.copy(), self._info()

    def get_action_mask(self):
        return self._legal.clone()

    def sample_actions(self):
        return torch.rand(self._legal.shape, device=self.device).masked_fill(
            ~self._legal, -1
        ).argmax(dim=-1)

    def get_state(self):
        return {k: v.clone() for k, v in self._state.items()}

    @torch.no_grad()
    def set_state(self, state):
        """Start fresh rollouts from one or num_envs valid, nonterminal states."""
        if state.keys() != self._initial.keys():
            raise ValueError("Unexpected state fields")
        result = {}
        for k, template in self._initial.items():
            value = state[k].to(device=self.device, dtype=template.dtype)
            if value.shape == template.shape:
                value = value.unsqueeze(0)
            if value.shape[1:] != template.shape or value.shape[0] not in (1, self.num_envs):
                raise ValueError(f"Invalid shape for {k}: {value.shape}")
            result[k] = value.expand(self.num_envs, *template.shape).clone()
        self.reset()
        self._state = result
        self._refresh_mask()
        return self._state.copy(), self._info()

    @torch.no_grad()
    def warmup(self, steps: int = 10):
        """Compile/capture before timed rollouts; resets the environment afterwards."""
        self.reset()
        for _ in range(steps):
            self.step(self.sample_actions())
        self.reset()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def render(self, env_index: int = 0):
        """Draw one environment with Berkeley graphics (requires Tk/display)."""
        if not 0 <= env_index < self.num_envs:
            raise IndexError(env_index)
        from game import Configuration, Grid
        from pacman import GameState
        from graphicsDisplay import PacmanGraphics, InfoPane
        from graphicsUtils import clear_screen, refresh

        state = {k: v[env_index].cpu() for k, v in self._state.items()}
        game = GameState()
        game.initialize(self._layout, 4)
        data = game.data
        data.layout = self._layout.deepCopy()
        for channel, field in ((0, "walls"), (1, "food")):
            grid = Grid(self._layout.width, self._layout.height, False)
            grid.data = state["map"][channel].bool().T.tolist()
            setattr(data.layout, field, grid)
        data.food = data.layout.food
        data.capsules = [(x, y) for y, x in state["map"][2].nonzero().tolist()]
        data.layout.capsules = data.capsules
        data.score = int(self._scores[env_index].item())
        for i, agent in enumerate(data.agentStates):
            agent.configuration = Configuration(
                tuple(state["positions"][i].tolist()),
                PacmanAction(int(state["directions"][i])).to_berkeley(),
            )
            if i:
                agent.scaredTimer = int(state["scared_timers"][i - 1])
        if self._display is None:
            self._display = PacmanGraphics(frameTime=0)
            self._display.initialize(data)
        else:
            clear_screen()
            self._display.layout = data.layout
            self._display.infoPane = InfoPane(data.layout, self._display.gridSize)
            self._display.drawStaticObjects(data)
            self._display.drawAgentObjects(data)
        self._display.infoPane.updateScore(data.score)
        refresh()

    def close(self):
        if self._display is not None:
            self._display.finish()
            self._display = None
