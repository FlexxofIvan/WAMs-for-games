"""Compact, goal-masked diffusion navigation policy for symbolic Pac-Man images.

Inspired by NoMaD (https://general-navigation-models.github.io/nomad/), not
checkpoint-compatible with the robot model. No external diffusion dependency.
"""

import math
from collections import deque

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


MOVES = np.array([[0, 0], [0, 1], [0, -1], [1, 0], [-1, 0]], dtype=np.float32)


def rasterize(state):
    """Encode maps, agents, scared state and ghost headings without RGB rendering."""
    maps = state["map"].float()
    batch, _, height, width = maps.shape
    result = maps.new_zeros(batch, 8, height, width)
    result[:, :3] = maps
    positions = state["positions"].round().long()
    directions = torch.as_tensor(MOVES, device=maps.device)[state["directions"]]
    for b in range(batch):
        x, y = positions[b, 0]
        result[b, 3, y, x] = 1
        for g in range(4):
            x, y = positions[b, g + 1]
            scared = state["scared_timers"][b, g] > 0
            result[b, 5 if scared else 4, y, x] += 1
            result[b, 6:8, y, x] += directions[b, g + 1]
    return result


class Maze:
    """Static shortest paths used by all controllers; no future ghost access."""

    def __init__(self, walls):
        walls = np.asarray(walls, dtype=bool)
        self.height, self.width = walls.shape
        self.cells = [tuple(p[::-1]) for p in np.argwhere(~walls)]
        self.index = {p: i for i, p in enumerate(self.cells)}
        self.dist = np.full((len(self.cells), len(self.cells)), 10000, dtype=np.int32)
        self.legal = np.zeros((len(self.cells), 5), dtype=bool)
        self.next = np.zeros((len(self.cells), 5), dtype=np.int64)
        for i, (x, y) in enumerate(self.cells):
            for a, (dx, dy) in enumerate(MOVES.astype(int)):
                j = self.index.get((x + dx, y + dy), i)
                self.next[i, a] = j
                self.legal[i, a] = (x + dx, y + dy) in self.index
        for i in range(len(self.cells)):
            self.dist[i, i] = 0
            queue = deque([i])
            while queue:
                j = queue.popleft()
                for k in self.next[j, 1:][self.legal[j, 1:]]:
                    if self.dist[i, k] > self.dist[i, j] + 1:
                        self.dist[i, k] = self.dist[i, j] + 1
                        queue.append(k)

    def cell(self, position):
        p = tuple(np.asarray(position).round().astype(int))
        if p in self.index:
            return self.index[p]
        nearest = min(self.index, key=lambda q: abs(q[0] - p[0]) + abs(q[1] - p[1]))
        return self.index[nearest]

    def targets(self, state, channel):
        return [self.index[(int(x), int(y))] for y, x in np.argwhere(state["map"][0, channel].cpu().numpy() > 0)]

    def goal(self, state):
        p = self.cell(state["positions"][0, 0])
        food = self.targets(state, 1)
        capsules = self.targets(state, 2)
        dangerous = [self.cell(pos) for pos, t in zip(state["positions"][0, 1:], state["scared_timers"][0]) if t <= 0]
        near = min((self.dist[p, g] for g in dangerous), default=100)
        targets = capsules if capsules and near < 6 else food or capsules
        target = min(targets, key=lambda t: self.dist[p, t]) if targets else p
        x, y = self.cells[target]
        image = state["map"].new_zeros(1, 1, self.height, self.width)
        image[0, 0, y, x] = 1
        return image, float(self.dist[p, target]), target

    def teacher(self, state, visits):
        """Shortest-food navigation with a local ghost-risk and revisit penalty."""
        p = self.cell(state["positions"][0, 0])
        food = self.targets(state, 1)
        caps = self.targets(state, 2)
        ghosts = [(self.cell(pos), float(t)) for pos, t in zip(state["positions"][0, 1:], state["scared_timers"][0])]
        scores = np.full(5, -1e9)
        for a in np.flatnonzero(self.legal[p]):
            q = self.next[p, a]
            food_dist = min((self.dist[q, f] for f in food), default=0)
            value = -float(food_dist) - 0.18 * visits[q] - 1.5 * (a == 0)
            x, y = self.cells[q]
            value += 3 * float(state["map"][0, 1, y, x])
            danger = min((self.dist[q, g] for g, t in ghosts if t <= 1), default=100)
            if caps and danger < 7:
                value -= 1.8 * min(self.dist[q, c] for c in caps)
            if q in caps:
                value += 18 if danger < 6 else 1
            else:
                value -= 100 * (danger <= 1) + 25 * (danger == 2) + 7 * (danger == 3) + 2 * (danger == 4)
            scores[a] = value
        return int(scores.argmax())


class FilmBlock(nn.Module):
    def __init__(self, width, condition):
        super().__init__()
        self.conv1 = nn.Conv1d(width, width, 3, padding=1)
        self.conv2 = nn.Conv1d(width, width, 3, padding=1)
        self.norm1 = nn.GroupNorm(4, width)
        self.norm2 = nn.GroupNorm(4, width)
        self.film = nn.Linear(condition, width * 2)

    def forward(self, x, condition):
        scale, bias = self.film(condition).unsqueeze(-1).chunk(2, dim=1)
        h = F.silu(self.norm1(self.conv1(x)) * (1 + scale) + bias)
        return x + F.silu(self.norm2(self.conv2(h)))


class NoMaDPacman(nn.Module):
    """Small image Transformer + conditional temporal U-Net, epsilon DDPM."""

    def __init__(self, horizon=8, diffusion_steps=10, context=2, width=64):
        super().__init__()
        if horizon % 2 or horizon < 2 or diffusion_steps < 2 or context < 1:
            raise ValueError("Expected even horizon >= 2, steps >= 2 and context >= 1")
        self.config = dict(horizon=horizon, diffusion_steps=diffusion_steps, context=context, width=width)
        self.encoder = nn.Sequential(nn.Conv2d(8, 16, 3, 2, 1), nn.SiLU(),
                                     nn.Conv2d(16, 32, 3, 2, 1), nn.SiLU(),
                                     nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(), nn.Linear(512, width))
        self.goal_encoder = nn.Sequential(nn.AdaptiveAvgPool2d((8, 8)), nn.Flatten(), nn.Linear(64, width))
        self.pos_embedding = nn.Parameter(torch.randn(1, context + 1, width) * 0.02)
        layer = nn.TransformerEncoderLayer(width, 4, width * 2, dropout=0, batch_first=True, norm_first=False)
        self.transformer = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.time_mlp = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.input = nn.Conv1d(2, 32, 3, padding=1)
        self.down_block = FilmBlock(32, width * 2)
        self.down = nn.Conv1d(32, 64, 4, stride=2, padding=1)
        self.mid = FilmBlock(64, width * 2)
        self.up = nn.ConvTranspose1d(64, 32, 4, stride=2, padding=1)
        self.up_block = FilmBlock(32, width * 2)
        self.output = nn.Conv1d(32, 2, 3, padding=1)
        self.distance = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))
        t = torch.linspace(0, diffusion_steps, diffusion_steps + 1, dtype=torch.float64) / diffusion_steps
        cumulative = torch.cos((t + 0.008) / 1.008 * math.pi / 2).square()
        cumulative = cumulative / cumulative[0]
        beta = (1 - cumulative[1:] / cumulative[:-1]).clamp(max=0.999).float()
        alpha = 1 - beta
        abar = alpha.cumprod(0)
        previous = F.pad(abar[:-1], (1, 0), value=1)
        self.register_buffer("beta", beta)
        self.register_buffer("abar", abar)
        self.register_buffer("posterior_variance", beta * (1 - previous) / (1 - abar))
        self.register_buffer("posterior_x0", beta * previous.sqrt() / (1 - abar))
        self.register_buffer("posterior_xt", (1 - previous) * alpha.sqrt() / (1 - abar))

    def condition(self, images, goal, masked):
        b, c = images.shape[:2]
        tokens = self.encoder(images.flatten(0, 1)).reshape(b, c, -1)
        goal_token = self.goal_encoder(goal) * (~masked[:, None]).float()
        tokens = torch.cat([tokens, goal_token[:, None]], dim=1) + self.pos_embedding
        padding = torch.zeros(b, c + 1, dtype=torch.bool, device=images.device)
        padding[:, -1] = masked
        return self.transformer(tokens, src_key_padding_mask=padding)[:, :c].mean(1)

    def predict_noise(self, noisy, timestep, condition):
        half = self.config["width"] // 2
        freq = torch.exp(-math.log(10000) * torch.arange(half, device=noisy.device) / (half - 1))
        angles = timestep[:, None] * freq[None]
        time = self.time_mlp(torch.cat([angles.sin(), angles.cos()], dim=1))
        cond = torch.cat([condition, time], dim=1)
        skip = self.down_block(self.input(noisy.transpose(1, 2)), cond)
        h = self.mid(self.down(skip), cond)
        h = self.up_block(self.up(h) + skip, cond)
        return self.output(h).transpose(1, 2)

    def loss(self, images, goals, actions, valid, distances, generator=None):
        b = images.shape[0]
        masked = torch.rand(b, device=images.device, generator=generator) < 0.5
        condition = self.condition(images, goals, masked)
        timestep = torch.randint(len(self.beta), (b,), device=images.device, generator=generator)
        noise = torch.randn(actions.shape, device=actions.device, generator=generator)
        abar = self.abar[timestep, None, None]
        noisy = abar.sqrt() * actions + (1 - abar).sqrt() * noise
        prediction = self.predict_noise(noisy, timestep, condition)
        mse = ((prediction - noise).square().mean(-1) * valid).sum() / valid.sum().clamp_min(1)
        distance_error = (self.distance(condition).squeeze(-1) - distances).square()
        visible = (~masked).float()
        distance_loss = (distance_error * visible).sum() / visible.sum().clamp_min(1)
        return 0.9999 * mse + 0.0001 * distance_loss

    @torch.no_grad()
    def sample(self, images, goal, samples=8, masked=False, generator=None):
        b = images.shape[0]
        hidden = torch.full((b,), masked, device=images.device, dtype=torch.bool)
        condition = self.condition(images, goal, hidden).repeat_interleave(samples, 0)
        x = torch.randn(b * samples, self.config["horizon"], 2, device=images.device, generator=generator)
        for t in reversed(range(len(self.beta))):
            timestep = torch.full((len(x),), t, device=x.device, dtype=torch.long)
            eps = self.predict_noise(x, timestep, condition)
            x0 = ((x - (1 - self.abar[t]).sqrt() * eps) / self.abar[t].sqrt()).clamp(-1, 1)
            x = self.posterior_x0[t] * x0 + self.posterior_xt[t] * x
            if t:
                x = x + self.posterior_variance[t].sqrt() * torch.randn(x.shape, device=x.device, generator=generator)
        return x.reshape(b, samples, self.config["horizon"], 2)


class DiffusionController:
    def __init__(self, model, maze, seed=0, samples=8, masked=False):
        self.model, self.maze = model.eval(), maze
        self.samples, self.masked = samples, masked
        self.generator = torch.Generator().manual_seed(seed)
        self.history = deque(maxlen=model.config["context"])

    @torch.no_grad()
    def act(self, state, legal):
        image = rasterize(state)[0]
        self.history.append(image)
        while len(self.history) < self.history.maxlen:
            self.history.appendleft(image)
        images = torch.stack(list(self.history))[None]
        goal, _, _ = self.maze.goal(state)
        trajectories = self.model.sample(images, goal, self.samples, self.masked, self.generator)
        # Project each first displacement onto legal discrete moves, then vote.
        moves = torch.as_tensor(MOVES)
        distances = (trajectories[0, :, 0, None] - moves[None]).square().sum(-1)
        distances[:, ~legal[0]] = float("inf")
        votes = torch.bincount(distances.argmin(-1), minlength=5)
        return int(votes.argmax())
