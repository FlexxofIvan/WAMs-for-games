"""Compare greedy PPO with short WAM rollouts on matched episode seeds."""

import argparse
import csv
import random
from functools import partial
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import torch

from pacman_wam.envs import PacmanEnv
from pacman_wam.envs.berkeley import BerkeleyEnv
from pacman_wam.ppo.models import ActorCritic, prediction_horizon
from pacman_wam.ppo.obs import NUM_ACTIONS, encode_obs


def search_action(env, obs, legal, policy, encode, config, depth, samples):
    # One independent batch row per legal first move and stochastic continuation.
    candidates = legal[0].nonzero().flatten()
    actions = candidates.repeat_interleave(samples)
    state = {k: v.expand(actions.numel(), *v.shape[1:]).clone() for k, v in obs.items()}
    active = torch.ones_like(actions, dtype=torch.bool)
    total = torch.zeros_like(actions, dtype=torch.float)
    discount = 1.0
    for step in range(depth):
        if step:
            mask = env.world_model.dynamics.pacman_legal_actions(state)
            # Finished branches are frozen by the world model.
            mask[:, 0] |= ~active
            actions, _, _ = policy.act(encode(state), mask, deterministic=True)
        state, reward, done = env.world_model.step(
            state, actions, active=active, validate_actions=False)
        total += discount * config["reward_scale"] * reward
        active &= ~done
        discount *= config["gamma"]
    total += discount * active * policy.value(encode(state))
    scores = total.reshape(-1, samples).mean(1)
    return candidates[scores.argmax()].reshape(1)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--depths", nargs="+", type=int, default=[0, 1, 3])
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--csv", type=Path, help="write one row per evaluation episode")
    parser.add_argument("--env", choices=["wam", "berkeley"], default="wam")
    args = parser.parse_args()
    if args.episodes < 1 or args.samples < 1 or min(args.depths) < 0:
        parser.error("episodes and samples must be positive, depths nonnegative")

    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    config = checkpoint["args"]
    if config["no_action_mask"]:
        parser.error("comparison requires a policy trained with action masking")
    limit = config["max_episode_steps"] if args.max_steps is None else args.max_steps
    if args.env == "berkeley":
        if args.device != "cpu" or any(args.depths):
            parser.error("Berkeley evaluation requires CPU and direct policy execution")
        env = BerkeleyEnv(max_episode_steps=limit)
    else:
        env = PacmanEnv(device=args.device, backend="eager", max_episode_steps=limit)
    encode = partial(encode_obs, ghost_features=config.get("ghost_features", False))
    policy = ActorCritic(*encode(env.get_state()).shape[1:], NUM_ACTIONS, upscale=config["upscale"],
                         future_horizon=prediction_horizon(config))
    policy.load_state_dict(checkpoint["model"])
    policy.to(args.device).eval()
    cuda_devices = [torch.cuda.current_device()] if args.device == "cuda" else []
    rows = []
    try:
        for depth in args.depths:
            returns = []
            seconds = 0.0
            moves = 0
            for seed in range(args.seed, args.seed + args.episodes):
                obs, info = env.reset(seed=seed)
                planner_rng = random.Random(seed + 2**32)
                for step in range(limit):
                    if cuda_devices:
                        torch.cuda.synchronize()
                    start = perf_counter()
                    legal = info["action_mask"]
                    if depth:
                        # Keep simulated ghost draws independent of actual game draws.
                        with torch.random.fork_rng(devices=cuda_devices):
                            generator = torch.cuda.default_generators[cuda_devices[0]] if cuda_devices else torch.default_generator
                            generator.manual_seed(planner_rng.getrandbits(63))
                            action = search_action(env, obs, legal, policy, encode, config,
                                                   min(depth, limit - step), args.samples)
                    else:
                        action, _, _ = policy.act(encode(obs), legal, deterministic=True)
                    if cuda_devices:
                        torch.cuda.synchronize()
                    seconds += perf_counter() - start
                    moves += 1
                    obs, _, terminated, truncated, info = env.step(action)
                    if (terminated | truncated).item():
                        break
                returns.append(info["episode_return"].item())
                rows.append((str(args.checkpoint), checkpoint["global_step"], depth, seed,
                             returns[-1], info["episode_length"].item()))
            print(f"depth={depth} episodes={len(returns)} mean_return={mean(returns):.1f} "
                  f"median={median(returns):.1f} ms/action={1000 * seconds / moves:.2f}", flush=True)
        if args.csv:
            args.csv.parent.mkdir(parents=True, exist_ok=True)
            with args.csv.open("w", newline="") as out:
                writer = csv.writer(out)
                writer.writerow(("checkpoint", "training_step", "depth", "seed", "return", "length"))
                writer.writerows(rows)
    finally:
        env.close()


if __name__ == "__main__":
    main()
