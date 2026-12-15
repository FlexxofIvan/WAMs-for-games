"""Reproducible CPU training and paired Berkeley evaluation for NoMaD-Pacman.

Run from the repository: PYTHONPATH=src python3 scripts/nomad_experiment.py --help
"""

import argparse
import copy
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from pacman_wam.envs.berkeley import BerkeleyEnv
from pacman_wam.envs.pacman import PacmanEnv
from pacman_wam.nomad import DiffusionController, MOVES, Maze, NoMaDPacman, rasterize


def collect(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    env = BerkeleyEnv(max_episode_steps=args.max_steps)
    state, _ = env.reset(seed=args.seed)
    maze = Maze(state["map"][0, 0])
    images, goals, distances, actions, valid, episode_ids = [], [], [], [], [], []
    returns = []
    started = time.perf_counter()
    for episode in range(args.episodes):
        state, info = env.reset(seed=args.seed + episode)
        visits = np.zeros(len(maze.cells))
        frames, goal_frames, ds, moves = [], [], [], []
        for step in range(args.max_steps):
            frames.append(rasterize(state)[0].to(torch.float16))
            goal, distance, _ = maze.goal(state)
            goal_frames.append(goal[0].to(torch.float16))
            ds.append(distance)
            visits[maze.cell(state["positions"][0, 0])] += 1
            action = maze.teacher(state, visits)
            if rng.random() < args.exploration:
                legal = info["action_mask"][0].nonzero().flatten().numpy()
                action = int(rng.choice(legal))
            moves.append(MOVES[action])
            state, _, terminated, truncated, info = env.step(torch.tensor([action]))
            if (terminated | truncated).item():
                break
        for t in range(len(moves)):
            images.append(torch.stack([frames[max(0, t - args.context + 1 + k)] for k in range(args.context)]))
            goals.append(goal_frames[t])
            distances.append(ds[t])
            length = min(args.horizon, len(moves) - t)
            sequence = np.zeros((args.horizon, 2), dtype=np.float32)
            sequence[:length] = moves[t:t + length]
            actions.append(torch.from_numpy(sequence))
            valid.append(torch.arange(args.horizon) < length)
            episode_ids.append(episode)
        returns.append(float(info["episode_return"].item()))
        if (episode + 1) % 10 == 0:
            print(f"Collected {episode + 1}/{args.episodes} episodes, {len(images)} windows", flush=True)
    output = dict(images=torch.stack(images), goals=torch.stack(goals), distances=torch.tensor(distances),
                  actions=torch.stack(actions), valid=torch.stack(valid), episode_ids=torch.tensor(episode_ids),
                  metadata=dict(seed=args.seed, episodes=args.episodes, max_steps=args.max_steps,
                                exploration=args.exploration, context=args.context, horizon=args.horizon,
                                returns=returns, seconds=time.perf_counter() - started))
    args.data.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, args.data)
    env.close()
    print(f"Saved {len(images)} examples to {args.data}", flush=True)


def train(args):
    torch.manual_seed(args.seed)
    data = torch.load(args.data, weights_only=True)
    n_episodes = data["metadata"]["episodes"]
    if n_episodes < 5:
        raise ValueError("At least five episodes required for episode-disjoint validation")
    split = int(n_episodes * 0.8)
    train_indices = (data["episode_ids"] < split).nonzero().flatten()
    val_indices = (data["episode_ids"] >= split).nonzero().flatten()
    context = data["images"].shape[1]
    horizon = data["actions"].shape[1]
    model = NoMaDPacman(horizon=horizon, context=context)
    ema = copy.deepcopy(model).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    train_rng = torch.Generator().manual_seed(args.seed + 10000)
    started = time.perf_counter()
    logs = []
    best = float("inf")
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        model.train()
        order = train_indices[torch.randperm(len(train_indices), generator=train_rng)]
        total, count = 0.0, 0
        for indices in order.split(args.batch_size):
            loss = model.loss(data["images"][indices].float(), data["goals"][indices].float(),
                              data["actions"][indices], data["valid"][indices], data["distances"][indices], train_rng)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            with torch.no_grad():
                for shadow, param in zip(ema.parameters(), model.parameters()):
                    shadow.lerp_(param, 0.01)
            total += float(loss.detach()) * len(indices)
            count += len(indices)
        scheduler.step()
        val_rng = torch.Generator().manual_seed(123456)
        val_total = 0.0
        with torch.no_grad():
            for indices in val_indices.split(args.batch_size):
                loss = ema.loss(data["images"][indices].float(), data["goals"][indices].float(),
                                data["actions"][indices], data["valid"][indices], data["distances"][indices], val_rng)
                val_total += float(loss) * len(indices)
        row = dict(epoch=epoch + 1, train_loss=total / count, val_loss=val_total / len(val_indices))
        logs.append(row)
        if row["val_loss"] < best:
            best = row["val_loss"]
            torch.save(dict(config=ema.config, model=ema.state_dict(), epoch=epoch + 1,
                            train_seed=args.seed, data_metadata=data["metadata"], validation_loss=best), args.checkpoint)
        print(f"Epoch {epoch + 1}/{args.epochs}: train={row['train_loss']:.4f} val(EMA)={row['val_loss']:.4f}", flush=True)
        args.checkpoint.with_suffix(".training.json").write_text(json.dumps(dict(
            logs=logs, seconds=time.perf_counter() - started, train_windows=len(train_indices),
            val_windows=len(val_indices), parameters=sum(p.numel() for p in model.parameters()),
            seed=args.seed, learning_rate=args.learning_rate, batch_size=args.batch_size), indent=2))


class WAMPlanner:
    """Equal allocation over legal first moves; stochastic WAM rollouts thereafter.

    Later actions follow a noisy shortest-path policy toward the common goal.
    Select by mean model return plus terminal distance shaping, no real-state lookahead.
    """

    def __init__(self, maze, seed, particles=40, horizon=8):
        if particles < 5 or horizon < 1:
            raise ValueError("WAM requires particles >= 5, horizon >= 1")
        self.maze, self.horizon = maze, horizon
        self.env = PacmanEnv(num_envs=particles, device="cpu", backend="eager", validate_actions=False)
        torch.manual_seed(seed)
        self.distances = torch.from_numpy(maze.dist.copy()).float()
        self.next = torch.from_numpy(maze.next.copy())
        lookup = torch.zeros(maze.height, maze.width, dtype=torch.long)
        for i, (x, y) in enumerate(maze.cells):
            lookup[y, x] = i
        self.lookup = lookup

    @torch.no_grad()
    def act(self, state, legal):
        _, _, goal = self.maze.goal(state)
        candidates = legal[0].nonzero().flatten()
        # Use exactly the same number of samples for each legal first action.
        n = self.env.num_envs // len(candidates)
        first = candidates.repeat_interleave(n)
        first = torch.cat([first, first[:1].expand(self.env.num_envs - len(first))])
        obs, info = self.env.set_state(state)
        action = first
        for step in range(self.horizon):
            obs, _, terminated, truncated, info = self.env.step(action)
            if step + 1 == self.horizon:
                break
            pos = obs["positions"][:, 0].round().long()
            cells = self.lookup[pos[:, 1], pos[:, 0]]
            neighbors = self.next[cells]
            cost = self.distances[neighbors, goal] + torch.rand(len(cells), 5) * 2
            action = cost.masked_fill(~info["action_mask"], float("inf")).argmin(-1)
        pos = obs["positions"][:, 0].round().long()
        cells = self.lookup[pos[:, 1], pos[:, 0]]
        value = info["episode_return"] - self.distances[cells, goal]
        # Ignore remainder particles so every first action has equal allocation.
        estimates = value[:len(candidates) * n].reshape(len(candidates), n).mean(1)
        return int(candidates[estimates.argmax()])

    def close(self):
        self.env.close()


def summarize(rows, bootstrap_seed=2026):
    result = {}
    controllers = list(dict.fromkeys(row["controller"] for row in rows))
    for name in controllers:
        r = [row for row in rows if row["controller"] == name]
        scores = np.array([x["return"] for x in r])
        times = [v for x in r for v in x["action_ms"]]
        result[name] = dict(episodes=len(r), mean_return=float(scores.mean()), median_return=float(np.median(scores)),
                            std_return=float(scores.std(ddof=1)) if len(scores) > 1 else 0,
                            wins=sum(x["win"] for x in r), deaths=sum(x["death"] for x in r),
                            truncations=sum(x["truncated"] for x in r),
                            mean_length=float(np.mean([x["length"] for x in r])),
                            mean_food_fraction=float(np.mean([x["food_fraction"] for x in r])),
                            mean_action_ms=float(np.mean(times)), p95_action_ms=float(np.percentile(times, 95)))
    if "nomad" in controllers and "wam" in controllers:
        lookup = {(r["controller"], r["seed"]): r["return"] for r in rows}
        seeds = [r["seed"] for r in rows if r["controller"] == "nomad" and ("wam", r["seed"]) in lookup]
        delta = np.array([lookup["nomad", s] - lookup["wam", s] for s in seeds])
        rng = np.random.default_rng(bootstrap_seed)
        bootstrap = rng.choice(delta, (10000, len(delta)), replace=True).mean(1)
        result["paired_nomad_minus_wam"] = dict(mean=float(delta.mean()),
            bootstrap_95_ci=np.percentile(bootstrap, [2.5, 97.5]).tolist(),
            better=int((delta > 0).sum()), tied=int((delta == 0).sum()), worse=int((delta < 0).sum()))
    return result


def evaluate(args):
    checkpoint = torch.load(args.checkpoint, weights_only=True)
    training = checkpoint["data_metadata"]
    training_seeds = set(range(training["seed"], training["seed"] + training["episodes"]))
    evaluation_seeds = set(range(args.eval_seed, args.eval_seed + args.episodes))
    if training_seeds & evaluation_seeds:
        raise ValueError("Evaluation seeds must not overlap demonstration seeds")
    model = NoMaDPacman(**checkpoint["config"])
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    env = BerkeleyEnv(max_episode_steps=args.max_steps)
    state, _ = env.reset(seed=args.eval_seed)
    maze = Maze(state["map"][0, 0])
    rows = []
    started = time.perf_counter()
    metadata = dict(eval_seed=args.eval_seed, episodes=args.episodes, max_steps=args.max_steps,
                    wam_particles=args.particles, wam_horizon=args.horizon, nomad_samples=args.samples,
                    checkpoint=str(args.checkpoint), checkpoint_epoch=checkpoint["epoch"],
                    checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                    utc_started=datetime.now(timezone.utc).isoformat(),
                    layout="originalClassic", initial_food=229,
                    training_seed=checkpoint["train_seed"], model_config=checkpoint["config"],
                    torch=torch.__version__, numpy=np.__version__, python=platform.python_version(),
                    device="cpu", threads=torch.get_num_threads(), controllers=args.controllers)
    args.results.parent.mkdir(parents=True, exist_ok=True)
    for name in args.controllers:
        for episode in range(args.episodes):
            seed = args.eval_seed + episode
            state, info = env.reset(seed=seed)
            torch.manual_seed(seed + 1000000)
            visits = np.zeros(len(maze.cells))
            controller = None
            if name == "wam":
                controller = WAMPlanner(maze, seed + 1000000, args.particles, args.horizon)
            elif name in ("nomad", "nomad_masked"):
                controller = DiffusionController(model, maze, seed + 1000000, args.samples, name == "nomad_masked")
            rng = np.random.default_rng(seed + 1000000)
            initial_food = float(state["map"][0, 1].sum())
            times = []
            # Warm up without advancing the real environment or consuming its RNG.
            if controller is not None:
                controller.act(state, info["action_mask"])
                if isinstance(controller, DiffusionController):
                    controller = DiffusionController(model, maze, seed + 1000000, args.samples, name == "nomad_masked")
                else:
                    torch.manual_seed(seed + 1000000)
            for step in range(args.max_steps):
                begin = time.perf_counter()
                if controller is not None:
                    action = controller.act(state, info["action_mask"])
                elif name == "teacher":
                    visits[maze.cell(state["positions"][0, 0])] += 1
                    action = maze.teacher(state, visits)
                elif name == "random":
                    action = int(rng.choice(info["action_mask"][0].nonzero().flatten().numpy()))
                else:
                    raise ValueError(f"Unknown controller: {name}")
                times.append((time.perf_counter() - begin) * 1000)
                state, _, terminated, truncated, info = env.step(torch.tensor([action]))
                if (terminated | truncated).item():
                    break
            food = float(state["map"][0, 1].sum())
            # Berkeley terminates only on a win or death; a win removes all food.
            row = dict(controller=name, seed=seed, return_=float(info["episode_return"].item()),
                       length=int(info["episode_length"].item()), win=bool(terminated.item() and food == 0),
                       death=bool(terminated.item() and food > 0), truncated=bool(truncated.item()),
                       food_fraction=(initial_food - food) / initial_food, action_ms=times)
            row["return"] = row.pop("return_")
            rows.append(row)
            if isinstance(controller, WAMPlanner):
                controller.close()
            output = dict(metadata=metadata, seconds=time.perf_counter() - started,
                          summary=summarize(rows), episodes=rows)
            args.results.write_text(json.dumps(output, indent=2))
            print(f"{name} seed={seed} return={row['return']:.0f} steps={row['length']} win={row['win']}", flush=True)
    env.close()
    print(json.dumps(summarize(rows), indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["collect", "train", "evaluate"])
    parser.add_argument("--data", type=Path, default=Path("artifacts/nomad/demonstrations.pt"))
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/nomad/policy.pt"))
    parser.add_argument("--results", type=Path, default=Path("artifacts/nomad/results.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-seed", type=int, default=20000)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--context", type=int, default=2)
    parser.add_argument("--exploration", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--particles", type=int, default=40)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--controllers", nargs="+", default=["random", "teacher", "nomad", "nomad_masked", "wam"],
                        choices=["random", "teacher", "nomad", "nomad_masked", "wam"])
    args = parser.parse_args()
    if args.episodes < 1 or args.max_steps < 1 or args.samples < 1 or args.epochs < 1:
        parser.error("episodes, max-steps, samples and epochs must be positive")
    torch.set_num_threads(args.threads)
    {"collect": collect, "train": train, "evaluate": evaluate}[args.stage](args)


if __name__ == "__main__":
    main()
