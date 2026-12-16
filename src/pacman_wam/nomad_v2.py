"""State-aware NoMaD-inspired diffusion policy with distinct action embeddings.

V1 is preserved in nomad.py. V2 is a Pacman-specific adaptation: structured
current-state features, visit memory, and Gaussian DDPM over five action codes.
No teacher, forward simulation, or WAM rollout is called during inference.
"""

from collections import deque

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pacman_wam.nomad import Maze, NoMaDPacman


FEATURE_NAMES = (
    "legal", "stop", "food_next", "capsule_next", "food_distance",
    "capsule_distance", "visits", "danger_le_1", "danger_eq_2",
    "danger_eq_3", "danger_eq_4", "danger_distance", "goal_distance",
    "goal_progress", "capsules_present", "danger_near_7",
    "ghost_0_distance", "ghost_1_distance", "ghost_2_distance", "ghost_3_distance",
    "ghost_0_scared", "ghost_1_scared", "ghost_2_scared", "ghost_3_scared",
    "ghost_0_timer", "ghost_1_timer", "ghost_2_timer", "ghost_3_timer",
    "exits", "food_remaining", "capsule_proximity_when_threatened", "dangerous_present",
)


class FeatureEncoder:
    """Observable action descriptors, identical for teacher and learner rollouts."""

    def __init__(self, maze):
        self.maze = maze
        self.visits = np.zeros(len(maze.cells), dtype=np.float32)
        self.history = deque(maxlen=2)

    def observe(self, state):
        maze = self.maze
        p = maze.cell(state["positions"][0, 0])
        self.visits[p] += 1
        food = maze.targets(state, 1)
        capsules = maze.targets(state, 2)
        _, _, goal = maze.goal(state)
        positions = state["positions"][0, 1:].cpu().numpy()
        timers = state["scared_timers"][0].cpu().numpy()
        ghost_cells = [maze.cell(pos) for pos in positions]
        features = np.zeros((5, len(FEATURE_NAMES)), dtype=np.float32)
        maps = state["map"][0].cpu().numpy()
        for a in range(5):
            q = maze.next[p, a]
            x, y = maze.cells[q]
            gd = np.asarray([maze.dist[q, g] for g in ghost_cells], dtype=np.float32)
            # Exact fractional ghost positions remain visible through distances.
            gd += np.abs(positions - np.asarray([maze.cells[g] for g in ghost_cells])).sum(1)
            dangerous = gd[timers <= 1]
            danger = float(dangerous.min()) if len(dangerous) else 100.0
            # Teacher uses grid distances; preserve those discrete threat indicators.
            discrete = min((maze.dist[q, g] for g, t in zip(ghost_cells, timers) if t <= 1), default=100)
            fd = min((maze.dist[q, f] for f in food), default=0)
            cd = min((maze.dist[q, c] for c in capsules), default=0)
            features[a, :16] = [
                maze.legal[p, a], a == 0, maps[1, y, x], maps[2, y, x],
                min(fd, 100) / 20, min(cd, 100) / 20, min(self.visits[q], 100) / 10,
                discrete <= 1, discrete == 2, discrete == 3, discrete == 4,
                min(danger, 20) / 20, min(maze.dist[q, goal], 100) / 20,
                float(maze.dist[p, goal] - maze.dist[q, goal]), bool(capsules), discrete < 7,
            ]
            features[a, 16:20] = np.minimum(gd, 40) / 20
            features[a, 20:24] = timers > 0
            features[a, 24:28] = np.minimum(timers, 40) / 40
            features[a, 28:] = [maze.legal[q, 1:].sum() / 4, len(food) / 229,
                                (min(cd, 100) / 20) if capsules and discrete < 7 else 0,
                                bool(len(dangerous))]
        self.history.append(torch.from_numpy(features))
        while len(self.history) < self.history.maxlen:
            self.history.appendleft(self.history[0].clone())
        return torch.stack(list(self.history))


class NoMaDPacmanV2(nn.Module):
    """Gaussian action-code DDPM with x0 prediction and categorical supervision.

    Codes are +/-1 one-hot vectors; Stop is as distinct as every other action.
    Current observable state provides conditioning, not an inference-time expert.
    """

    def __init__(self, horizon=8, diffusion_steps=20, width=128, context=2,
                 feature_dim=len(FEATURE_NAMES)):
        super().__init__()
        if horizon < 1 or diffusion_steps < 2 or width < 8 or width % 2 or context != 2:
            raise ValueError("Expected positive horizon, steps >= 2, even width >= 8, context=2")
        self.config = dict(horizon=horizon, diffusion_steps=diffusion_steps, width=width,
                           context=context, feature_dim=feature_dim)
        self.action_encoder = nn.Sequential(nn.Linear(context * feature_dim, 96), nn.SiLU(),
                                            nn.Linear(96, 64), nn.SiLU())
        self.context_encoder = nn.Sequential(nn.Linear(5 * 64, width), nn.SiLU(),
                                             nn.Linear(width, width), nn.SiLU())
        self.action_prior = nn.Linear(64, 1)
        self.time = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.denoiser = nn.Sequential(nn.Linear(horizon * 5 + width * 2 + 5, width * 2), nn.SiLU(),
                                     nn.Linear(width * 2, width * 2), nn.SiLU(),
                                     nn.Linear(width * 2, horizon * 5))
        # Reuse the independently tested cosine DDPM coefficients from V1.
        schedule = NoMaDPacman(horizon=8, diffusion_steps=diffusion_steps)
        for name in ("beta", "abar", "posterior_variance", "posterior_x0", "posterior_xt"):
            self.register_buffer(name, getattr(schedule, name).clone())

    def condition(self, features, masked):
        features = features.clone()
        # Both goal distance and progress must disappear when the goal is hidden.
        features[..., 12:14] *= (~masked)[:, None, None, None]
        encoded = self.action_encoder(features.transpose(1, 2).flatten(2))
        prior = self.action_prior(encoded).squeeze(-1)
        condition = self.context_encoder(encoded.flatten(1))
        return condition, prior

    def predict_logits(self, noisy, timestep, condition, prior):
        width = self.config["width"]
        frequency = torch.exp(-np.log(10000) * torch.arange(width // 2, device=noisy.device) / (width // 2 - 1))
        angle = timestep[:, None] * frequency[None]
        time = self.time(torch.cat([angle.sin(), angle.cos()], 1))
        x = torch.cat([noisy.flatten(1), condition, time, prior], 1)
        logits = self.denoiser(x).reshape(-1, self.config["horizon"], 5)
        # A learned state-conditioned marginal prior helps anchor the first move.
        logits = logits + prior[:, None]
        return logits

    def loss(self, features, actions, valid, generator=None):
        batch = len(features)
        masked = torch.rand(batch, generator=generator, device=features.device) < 0.5
        cond, prior = self.condition(features, masked)
        t = torch.randint(len(self.beta), (batch,), generator=generator, device=features.device)
        noise = torch.randn(batch, self.config["horizon"], 5, generator=generator, device=features.device)
        clean = F.one_hot(actions, 5).float() * 2 - 1
        abar = self.abar[t, None, None]
        noisy = abar.sqrt() * clean + (1 - abar).sqrt() * noise
        logits = self.predict_logits(noisy, t, cond, prior)
        ce = F.cross_entropy(logits.transpose(1, 2), actions, reduction="none")
        weights = valid.float().clone()
        weights[:, 0] *= 4
        diffusion = (ce * weights).sum() / weights.sum().clamp_min(1)
        # Auxiliary next-action supervision is on the same learned features/prior.
        legal = features[:, -1, :, 0].bool()
        prior = prior.masked_fill(~legal, -1e4)
        auxiliary = F.cross_entropy(prior, actions[:, 0])
        return diffusion + auxiliary

    @torch.no_grad()
    def sample(self, features, samples=8, masked=False, generator=None):
        batch = len(features)
        hidden = torch.full((batch,), masked, dtype=torch.bool, device=features.device)
        cond, prior = self.condition(features, hidden)
        cond = cond.repeat_interleave(samples, 0)
        prior = prior.repeat_interleave(samples, 0)
        legal = features[:, -1, :, 0].bool().repeat_interleave(samples, 0)
        x = torch.randn(batch * samples, self.config["horizon"], 5, generator=generator, device=features.device)
        for step in reversed(range(len(self.beta))):
            t = torch.full((len(x),), step, device=x.device, dtype=torch.long)
            logits = self.predict_logits(x, t, cond, prior)
            logits[:, 0] = logits[:, 0].masked_fill(~legal, -1e4)
            clean = logits.softmax(-1) * 2 - 1
            x = self.posterior_x0[step] * clean + self.posterior_xt[step] * x
            if step:
                x += self.posterior_variance[step].sqrt() * torch.randn(x.shape, generator=generator, device=x.device)
        return x.reshape(batch, samples, self.config["horizon"], 5)


class DiffusionControllerV2:
    def __init__(self, model, maze, seed=0, samples=8, masked=False):
        self.model = model.eval()
        if model.config["feature_dim"] == len(FEATURE_NAMES) + 4:
            from pacman_wam.route_features import RoutedFeatureEncoder
            self.encoder = RoutedFeatureEncoder(maze)
        else:
            self.encoder = FeatureEncoder(maze)
        self.generator = torch.Generator().manual_seed(seed)
        self.samples, self.masked = samples, masked
        self.last_features = None

    @torch.no_grad()
    def act(self, state, legal):
        self.last_features = self.encoder.observe(state)
        codes = self.model.sample(self.last_features[None], self.samples, self.masked, self.generator)
        scores = codes[0, :, 0].mean(0).masked_fill(~legal[0], float("-inf"))
        return int(scores.argmax())


def load_policy(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != "nomad-pacman-v2":
        raise ValueError("Expected a NoMaD-Pacman v2 checkpoint")
    model = NoMaDPacmanV2(**checkpoint["config"])
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.eval(), checkpoint
