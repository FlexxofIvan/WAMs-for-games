"""Train and evaluate the state-aware v2 policy; V1 artifacts stay untouched.

Examples (from repository root):
  PYTHONPATH=src python3 scripts/improve_nomad.py collect --episodes 400
  PYTHONPATH=src python3 scripts/improve_nomad.py train --epochs 60
  PYTHONPATH=src python3 scripts/improve_nomad.py evaluate --episodes 20
"""

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from pacman_wam.envs.berkeley import BerkeleyEnv
from pacman_wam.nomad import DiffusionController, MOVES, Maze, NoMaDPacman
from pacman_wam.nomad_v2 import DiffusionControllerV2, FeatureEncoder, NoMaDPacmanV2, load_policy
from pacman_wam.strong_teacher import StrongMaze
from pacman_wam.routed_teacher import RoutedMaze
from pacman_wam.route_features import RoutedFeatureEncoder
from nomad_experiment import WAMPlanner, summarize


FORMAT = "nomad-pacman-v2"


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


def collect(args):
    rng = np.random.default_rng(args.seed)
    env = BerkeleyEnv(max_episode_steps=args.max_steps)
    state, _ = env.reset(seed=args.seed)
    maze = {"original": Maze, "strong": StrongMaze, "routed": RoutedMaze}[getattr(args, "teacher", "original")](state["map"][0, 0])
    learner = load_policy(args.behavior)[0] if args.behavior else None
    features, actions, valid, ids, returns, stats = [], [], [], [], [], []
    started = time.perf_counter()
    for episode in range(args.episodes):
        state, info = env.reset(seed=args.seed + episode)
        controller = DiffusionControllerV2(learner, maze, args.seed + episode + 1000000, args.samples) if learner else None
        encoder_class = RoutedFeatureEncoder if getattr(args, "teacher", "original") == "routed" else FeatureEncoder
        encoder = controller.encoder if controller else encoder_class(maze)
        episode_features, episode_labels = [], []
        executed_stop, disagreements = 0, 0
        for step in range(args.max_steps):
            if controller:
                learner_action = controller.act(state, info["action_mask"])
                feat = controller.last_features
            else:
                feat = encoder.observe(state)
                learner_action = None
            teacher = maze.teacher(state, encoder.visits)
            episode_features.append(feat)
            episode_labels.append(teacher)
            if controller and rng.random() >= args.teacher_mix:
                action = learner_action
            else:
                action = teacher
            # Exploratory actions affect state coverage but never corrupt expert labels.
            if rng.random() < args.exploration:
                action = int(rng.choice(info["action_mask"][0].nonzero().flatten().numpy()))
            disagreements += int(learner_action is not None and learner_action != teacher)
            executed_stop += int(action == 0)
            state, _, done, truncated, info = env.step(torch.tensor([action]))
            if (done | truncated).item():
                break
        # Expert action chunks are valid only while the expert drove the episode.
        # DAgger/exploratory rollouts get first-action-only counterfactual labels.
        chunks = learner is None and args.exploration == 0
        for step, feat in enumerate(episode_features):
            sequence = torch.zeros(args.horizon, dtype=torch.long)
            mask = torch.zeros(args.horizon, dtype=torch.bool)
            length = min(args.horizon, len(episode_labels) - step) if chunks else 1
            sequence[:length] = torch.tensor(episode_labels[step:step + length])
            mask[:length] = True
            features.append(feat)
            actions.append(sequence)
            valid.append(mask)
            ids.append(episode)
        returns.append(float(info["episode_return"].item()))
        stats.append(dict(steps=len(episode_labels), stop=executed_stop, disagreements=disagreements))
        if (episode + 1) % 20 == 0:
            print(f"collect {episode + 1}/{args.episodes}: windows={len(features)} recent_return={np.mean(returns[-20:]):.1f}", flush=True)
    metadata = dict(format=FORMAT, seed=args.seed, episodes=args.episodes, max_steps=args.max_steps,
                    behavior=str(args.behavior) if args.behavior else "teacher", teacher_mix=args.teacher_mix,
                    teacher=getattr(args, "teacher", "original"),
                    exploration=args.exploration, horizon=args.horizon,
                    seconds=time.perf_counter() - started, returns=returns, stats=stats)
    output = dict(features=torch.stack(features), actions=torch.stack(actions), valid=torch.stack(valid),
                  episode_ids=torch.tensor(ids), metadata=metadata)
    args.data.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output, args.data)
    print(f"Saved {len(features)} expert-labelled states to {args.data} in {metadata['seconds']:.1f}s", flush=True)
    env.close()


def validate(model, data, indices, batch_size):
    generator = torch.Generator().manual_seed(8317)
    total, correct, stop, count = 0., 0, 0, 0
    model.eval()
    with torch.no_grad():
        for idx in indices.split(batch_size):
            feat = data["features"][idx]
            loss = model.loss(feat, data["actions"][idx], data["valid"][idx], generator)
            _, logits = model.condition(feat, torch.zeros(len(idx), dtype=torch.bool))
            logits = logits.masked_fill(~feat[:, -1, :, 0].bool(), -1e4)
            predicted = logits.argmax(-1)
            total += float(loss) * len(idx)
            correct += int((predicted == data["actions"][idx, 0]).sum())
            stop += int((predicted == 0).sum())
            count += len(idx)
    return dict(loss=total / count, prior_accuracy=correct / count, prior_stop_rate=stop / count)


def training_signature(args):
    digests = []
    for path in [args.data] + args.extra_data:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        digests.append(digest.hexdigest())
    return dict(dataset_sha256=digests, batch_size=args.batch_size, seed=args.seed,
                learning_rate=args.learning_rate, threads=torch.get_num_threads(),
                torch_version=str(torch.__version__))


def train(args):
    torch.manual_seed(args.seed)
    run_config = training_signature(args)
    datasets = [torch.load(p, weights_only=True) for p in [args.data] + args.extra_data]
    # Reject overlapping seed ranges even across different behavior policies.
    used_seeds = set()
    for dataset in datasets:
        metadata = dataset["metadata"]
        seeds = set(range(metadata["seed"], metadata["seed"] + metadata["episodes"]))
        if used_seeds & seeds:
            raise ValueError("Data sources contain overlapping episode seeds; use disjoint collection seeds")
        used_seeds.update(seeds)
    # Split every source by entire episodes before concatenating, including DAgger.
    train_indices, val_indices, offset = [], [], 0
    for dataset in datasets:
        split = int(dataset["metadata"]["episodes"] * 0.8)
        if split < 1 or split >= dataset["metadata"]["episodes"]:
            raise ValueError("Every data source needs >= 2 episodes for episode-level validation")
        train_indices.append((dataset["episode_ids"] < split).nonzero().flatten() + offset)
        val_indices.append((dataset["episode_ids"] >= split).nonzero().flatten() + offset)
        offset += len(dataset["features"])
    data = {key: torch.cat([d[key] for d in datasets]) for key in ("features", "actions", "valid")}
    train_idx, val_idx = torch.cat(train_indices), torch.cat(val_indices)
    model = NoMaDPacmanV2(horizon=data["actions"].shape[1], diffusion_steps=args.diffusion_steps,
                          feature_dim=data["features"].shape[-1])
    if args.initialize:
        pretrained, _ = load_policy(args.initialize)
        model.load_state_dict(pretrained.state_dict(), strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    ema = copy.deepcopy(model).eval()
    generator = torch.Generator().manual_seed(args.seed + 10000)
    start_epoch, logs, best = 0, [], float("inf")
    if args.resume:
        resume = torch.load(args.resume, weights_only=True)
        if resume["config"] != model.config or resume["epochs_planned"] != args.epochs:
            raise ValueError("Resume configuration/epoch budget must match original training")
        if resume.get("run_config") is None:
            raise ValueError("Legacy resume snapshot lacks data fingerprints; use --initialize for a new fine-tuning run")
        if resume["run_config"] != run_config:
            raise ValueError("Resume data, batch size, seed, learning rate, threads and PyTorch version must match")
        model.load_state_dict(resume["raw_model"])
        ema.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        generator.set_state(resume["generator_state"])
        torch.set_rng_state(resume["torch_rng_state"])
        start_epoch, logs, best = resume["epoch"], resume["logs"], resume["best_loss"]
    started = time.perf_counter()
    for epoch in range(start_epoch, args.epochs):
        model.train()
        order = train_idx[torch.randperm(len(train_idx), generator=generator)]
        total = 0.
        for indices in order.split(args.batch_size):
            loss = model.loss(data["features"][indices], data["actions"][indices], data["valid"][indices], generator)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            with torch.no_grad():
                for shadow, param in zip(ema.parameters(), model.parameters()):
                    shadow.lerp_(param, 0.02)
            total += float(loss.detach()) * len(indices)
        scheduler.step()
        validation = validate(ema, data, val_idx, args.batch_size)
        row = dict(epoch=epoch + 1, train_loss=total / len(train_idx), **{f"val_{k}": v for k, v in validation.items()})
        logs.append(row)
        better = validation["loss"] < best
        best = min(best, validation["loss"])
        checkpoint = dict(format=FORMAT, config=model.config, model=ema.state_dict(), epoch=epoch + 1,
                          validation=validation, seed=args.seed, data_metadata=[d["metadata"] for d in datasets],
                          best_loss=best)
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        if better:
            torch.save(checkpoint, args.checkpoint)
        torch.save(dict(checkpoint, raw_model=model.state_dict(), optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(), generator_state=generator.get_state(),
                        torch_rng_state=torch.get_rng_state(), logs=logs, epochs_planned=args.epochs,
                        run_config=run_config),
                   args.checkpoint.with_name(args.checkpoint.stem + ".last.pt"))
        save_json(args.checkpoint.with_suffix(".training.json"), dict(
            logs=logs, train_windows=len(train_idx), val_windows=len(val_idx),
            parameters=sum(p.numel() for p in model.parameters()), seed=args.seed,
            seconds_this_invocation=time.perf_counter() - started, epochs_planned=args.epochs,
            learning_rate=args.learning_rate, batch_size=args.batch_size,
            data=[str(p) for p in [args.data] + args.extra_data]))
        print(f"epoch {epoch + 1}/{args.epochs}: train={row['train_loss']:.4f} val={validation['loss']:.4f} prior_acc={validation['prior_accuracy']:.3f} stop={validation['prior_stop_rate']:.3f}", flush=True)


def evaluate(args):
    model, checkpoint = load_policy(args.checkpoint)
    data_seeds = set()
    for metadata in checkpoint["data_metadata"]:
        data_seeds.update(range(metadata["seed"], metadata["seed"] + metadata["episodes"]))
    if data_seeds & set(range(args.eval_seed, args.eval_seed + args.episodes)):
        raise ValueError("Evaluation seeds overlap demonstration seeds")
    v1_checkpoint = torch.load(args.v1_checkpoint, weights_only=True)
    v1 = NoMaDPacman(**v1_checkpoint["config"])
    v1.load_state_dict(v1_checkpoint["model"])
    env = BerkeleyEnv(max_episode_steps=args.max_steps)
    state, _ = env.reset(seed=args.eval_seed)
    maze = {"original": Maze, "strong": StrongMaze, "routed": RoutedMaze}[getattr(args, "teacher", "original")](state["map"][0, 0])
    rows, started = [], time.perf_counter()
    metadata = dict(checkpoint=str(args.checkpoint), checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                    checkpoint_epoch=checkpoint["epoch"], eval_seed=args.eval_seed, episodes=args.episodes,
                    teacher=getattr(args, "teacher", "original"),
                    max_steps=args.max_steps, samples=args.samples, controllers=args.controllers,
                    wam_particles=args.particles, wam_horizon=args.wam_horizon, threads=torch.get_num_threads(),
                    torch=str(torch.__version__), device="cpu", protocol="v2-improvement")
    for name in args.controllers:
        for episode in range(args.episodes):
            seed = args.eval_seed + episode
            state, info = env.reset(seed=seed)
            if name in ("v2", "v2_masked", "v2_prior"):
                controller = DiffusionControllerV2(model, maze, seed + 1000000, args.samples, name == "v2_masked")
            elif name == "v1":
                controller = DiffusionController(v1, maze, seed + 1000000, args.samples)
            elif name == "wam":
                controller = WAMPlanner(maze, seed + 1000000, args.particles, args.wam_horizon)
            else:
                controller = None
            visits = np.zeros(len(maze.cells))
            times, executed = [], []
            initial_food = float(state["map"][0, 1].sum())
            for step in range(args.max_steps):
                begin = time.perf_counter()
                if name == "teacher":
                    visits[maze.cell(state["positions"][0, 0])] += 1
                    action = maze.teacher(state, visits)
                elif name == "v2_prior":
                    features = controller.encoder.observe(state)[None]
                    with torch.no_grad():
                        _, logits = model.condition(features, torch.tensor([False]))
                    action = int(logits.masked_fill(~info["action_mask"], -1e4).argmax())
                else:
                    action = controller.act(state, info["action_mask"])
                times.append((time.perf_counter() - begin) * 1000)
                executed.append(action)
                state, _, done, truncated, info = env.step(torch.tensor([action]))
                if (done | truncated).item():
                    break
            food = float(state["map"][0, 1].sum())
            row = dict(controller=name, seed=seed, **{"return": float(info["episode_return"].item())},
                       length=int(info["episode_length"].item()), win=bool(done.item() and food == 0),
                       death=bool(done.item() and food > 0), truncated=bool(truncated.item()),
                       food_fraction=(initial_food - food) / initial_food, action_ms=times,
                       stop_fraction=executed.count(0) / len(executed), actions=executed)
            rows.append(row)
            if isinstance(controller, WAMPlanner):
                controller.close()
            summary = summarize(rows)
            for controller_name in args.controllers:
                subset = [r for r in rows if r["controller"] == controller_name]
                if subset:
                    summary[controller_name]["mean_stop_fraction"] = float(np.mean([r["stop_fraction"] for r in subset]))
            for baseline in ("v1", "wam", "teacher", "v2_prior"):
                primary = {r["seed"]: r["return"] for r in rows if r["controller"] == "v2"}
                reference = {r["seed"]: r["return"] for r in rows if r["controller"] == baseline}
                shared = sorted(primary.keys() & reference.keys())
                if shared:
                    delta = np.asarray([primary[s] - reference[s] for s in shared])
                    bootstrap = np.random.default_rng(2026).choice(delta, (10000, len(delta))).mean(1)
                    summary[f"paired_v2_minus_{baseline}"] = dict(episodes=len(shared), mean=float(delta.mean()),
                        bootstrap_95_ci=np.percentile(bootstrap, [2.5, 97.5]).tolist(),
                        better=int((delta > 0).sum()), worse=int((delta < 0).sum()), tied=int((delta == 0).sum()))
            save_json(args.results, dict(metadata=metadata, summary=summary, episodes=rows, seconds=time.perf_counter() - started))
            print(f"{name} seed={seed} return={row['return']:.0f} steps={row['length']} food={row['food_fraction']:.1%} stop={row['stop_fraction']:.1%}", flush=True)
    env.close()
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["collect", "train", "evaluate"])
    parser.add_argument("--data", type=Path, default=Path("artifacts/nomad_v2/expert.pt"))
    parser.add_argument("--extra-data", type=Path, nargs="*", default=[])
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/nomad_v2/policy.pt"))
    parser.add_argument("--v1-checkpoint", type=Path, default=Path("artifacts/nomad/policy.pt"))
    parser.add_argument("--results", type=Path, default=Path("artifacts/nomad_v2/results.json"))
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--eval-seed", type=int, default=5000)
    parser.add_argument("--episodes", type=int, default=400)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--diffusion-steps", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--behavior", type=Path)
    parser.add_argument("--teacher", choices=["original", "strong", "routed"], default="original")
    parser.add_argument("--teacher-mix", type=float, default=0.2)
    parser.add_argument("--exploration", type=float, default=0)
    parser.add_argument("--initialize", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--particles", type=int, default=40)
    parser.add_argument("--wam-horizon", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--controllers", nargs="+", choices=["v2", "v2_masked", "v2_prior", "v1", "wam", "teacher"],
                        default=["v2", "v2_prior", "v1", "wam", "teacher"])
    args = parser.parse_args()
    if min(args.episodes, args.max_steps, args.epochs, args.batch_size, args.samples, args.threads) < 1:
        parser.error("Episode, step, epoch, batch, sample and thread counts must be positive")
    if not (0 <= args.teacher_mix <= 1 and 0 <= args.exploration <= 1):
        parser.error("Mixture and exploration probabilities must be in [0,1]")
    torch.set_num_threads(args.threads)
    {"collect": collect, "train": train, "evaluate": evaluate}[args.stage](args)


if __name__ == "__main__":
    main()
