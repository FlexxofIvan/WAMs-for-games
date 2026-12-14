"""Train a discrete PPO policy in the batched Pac-Man world model."""

from __future__ import annotations

import argparse
from functools import partial
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pacman_wam.ppo.buffer import RolloutBuffer
from pacman_wam.ppo.models import ActorCritic, prediction_horizon
from pacman_wam.ppo.obs import NUM_ACTIONS, NUM_CHANNELS, encode_obs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--mini-batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--entropy-coef", type=float, default=0.01)
    p.add_argument("--value-loss-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--num-envs", type=int, default=16, help="parallel envs inside ONE batched PacmanEnv")
    p.add_argument("--total-timesteps", type=int, default=1_000_000)
    p.add_argument("--reward-scale", type=float, default=0.01,
                   help="raw rewards are in [-500, +500] (food +10, step -1, ghost +200, death -500)")
    p.add_argument("--max-episode-steps", type=int, default=1000)
    p.add_argument("--upscale", type=int, default=3, help="nearest-neighbour zoom before Nature-CNN")
    p.add_argument("--no-action-mask", action="store_true", help="disable legal-action masking")
    p.add_argument("--no-lr-anneal", action="store_true")
    p.add_argument("--backend", default=None, choices=[None, "eager", "compiled", "cuda_graphs"])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-name", default=None)
    p.add_argument("--log-dir", default="outputs/ppo")
    p.add_argument("--save-every", type=int, default=50, help="checkpoint every N updates")
    p.add_argument("--init-from", help="initialize actor and critic from a PPO checkpoint")
    p.add_argument("--ghost-features", action="store_true", help="encode ghost heading and expiring scare timers")
    p.add_argument("--profile-env", action="store_true", help="time environment calls with CUDA synchronization")
    p.add_argument("--future-actions", action="store_true", help="predict the next two rollout actions as auxiliary targets")
    p.add_argument("--future-horizon", type=int, help="predict rollout actions at offsets 1 through H")
    args = p.parse_args()
    if args.future_horizon is not None and not 1 <= args.future_horizon < args.rollout_steps:
        p.error("--future-horizon must be positive and smaller than --rollout-steps")
    return args


class _NullWriter:  # fallback if tensorboard is not installed
    def add_scalar(self, *a, **k): ...
    def close(self): ...


def make_writer(path: Path):
    try:
        from torch.utils.tensorboard import SummaryWriter
        return SummaryWriter(str(path))
    except Exception as exc:  # pragma: no cover
        print(f"[warn] TensorBoard unavailable ({exc}); logging to stdout only")
        return _NullWriter()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    from pacman_wam.envs.pacman import PacmanEnv

    # Training uses the environment’s native batch dimension.
    env = PacmanEnv(num_envs=args.num_envs, device=args.device, backend=args.backend,
                    max_episode_steps=args.max_episode_steps, validate_actions=False)
    env.warmup()  # compile / CUDA-graph capture, then resets the env

    obs_dict, info = env.reset(seed=args.seed)
    checkpoint = None
    if args.init_from:
        checkpoint = torch.load(args.init_from, map_location="cpu", weights_only=True)
        args.ghost_features |= checkpoint["args"].get("ghost_features", False)
        if checkpoint["args"]["upscale"] != args.upscale:
            raise ValueError("--upscale must match the source checkpoint")
    old_horizon = prediction_horizon(checkpoint["args"]) if checkpoint else 0
    if args.future_horizon is None:
        args.future_horizon = old_horizon or (2 if args.future_actions else 0)
    args.future_actions = bool(args.future_horizon)
    encode = partial(encode_obs, ghost_features=args.ghost_features)
    obs = encode(obs_dict)
    mask = info["action_mask"].clone()
    _, C, H, W = obs.shape

    model = ActorCritic(C, H, W, NUM_ACTIONS, upscale=args.upscale, future_horizon=args.future_horizon).to(device)
    if checkpoint is not None:
        weights = checkpoint["model"]
        kernel = weights["conv.0.weight"]
        if args.ghost_features and kernel.shape[1] == NUM_CHANNELS:
            # Preserve the old policy exactly until the new channels learn weights.
            weights["conv.0.weight"] = F.pad(kernel, (0, 0, 0, 0, 0, C - NUM_CHANNELS))
        if args.future_horizon != old_horizon:
            # Keep rows for shared offsets; extra rows retain their fresh initialization.
            shared_rows = min(old_horizon, args.future_horizon) * NUM_ACTIONS
            for key, tensor in model.future_actor.state_dict().items():
                name = f"future_actor.{key}"
                expanded = tensor.cpu().clone()
                if shared_rows:
                    expanded[:shared_rows].copy_(weights[name][:shared_rows])
                weights[name] = expanded
        model.load_state_dict(weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    buf = RolloutBuffer(args.rollout_steps, args.num_envs, (C, H, W), NUM_ACTIONS, device)

    run_name = args.run_name or f"pacman_ppo_{int(time.time())}"
    run_dir = Path(args.log_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
    writer = make_writer(run_dir)

    batch = args.rollout_steps * args.num_envs
    num_updates = max(1, args.total_timesteps // batch)
    print(f"device={device} backend={env.backend} obs=({C},{H},{W}) params={sum(p.numel() for p in model.parameters()):,} "
          f"batch={batch} minibatches/epoch={(batch + args.mini_batch_size - 1) // args.mini_batch_size} updates={num_updates}")

    initial_step = checkpoint["global_step"] if checkpoint is not None else 0
    global_step = initial_step
    recent_returns: deque[float] = deque(maxlen=100)
    recent_lengths: deque[float] = deque(maxlen=100)
    start = time.time()

    for update in range(1, num_updates + 1):
        if not args.no_lr_anneal:  # linear lr decay (standard PPO trick)
            for g in optimizer.param_groups:
                g["lr"] = args.lr * (1.0 - (update - 1) / num_updates)

        # ------------------------------------------------------------- rollout
        raw_rewards = torch.zeros((), device=device)
        t_env = 0.0
        t_roll = time.time()
        model.eval()
        for t in range(args.rollout_steps):
            buf.obs[t] = obs
            buf.masks[t] = mask
            action, logp, value = model.act(obs, None if args.no_action_mask else mask)
            buf.actions[t], buf.logprobs[t], buf.values[t] = action, logp, value

            if args.profile_env and device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.time()
            next_dict, reward, terminated, truncated, info = env.step(action)
            if args.profile_env and device.type == "cuda":
                torch.cuda.synchronize(device)
            t_env += time.time() - t0
            global_step += args.num_envs

            done = terminated | truncated
            raw_rewards += reward.sum()
            reward = reward * args.reward_scale

            if done.any():
                # Log finished episodes BEFORE reset_done() wipes the counters.
                for r, l in zip(info["episode_return"][done].tolist(), info["episode_length"][done].tolist()):
                    recent_returns.append(r)
                    recent_lengths.append(l)
                    writer.add_scalar("charts/episode_return", r, global_step)
                    writer.add_scalar("charts/episode_length", l, global_step)

                # time-limit truncation is not a real terminal state -> bootstrap from V(s_final)
                timeout = truncated & ~terminated
                if timeout.any():
                    v_final = model.value(encode(next_dict))
                    reward = reward + args.gamma * v_final * timeout.float()

                if args.profile_env and device.type == "cuda":
                    torch.cuda.synchronize(device)
                t0 = time.time()
                next_dict, info = env.reset_done()  # env freezes finished rows until this call
                if args.profile_env and device.type == "cuda":
                    torch.cuda.synchronize(device)
                t_env += time.time() - t0

            buf.rewards[t] = reward
            buf.dones[t] = done.float()
            obs = encode(next_dict)
            mask = info["action_mask"].clone()
        t_roll = time.time() - t_roll

        # ------------------------------------------------------- GAE + targets
        with torch.no_grad():
            last_value = model.value(obs)
        buf.compute_gae(last_value, args.gamma, args.gae_lambda)

        # ---------------------------------------------------------- PPO update
        t_upd = time.time()
        model.train()
        stats = []
        for _ in range(args.ppo_epochs):
            for mb in buf.minibatches(args.mini_batch_size, future_horizon=args.future_horizon):
                inputs = (mb["obs"], None if args.no_action_mask else mb["masks"], mb["actions"])
                if args.future_actions:
                    new_logp, entropy, new_value, logits = model.evaluate_with_future(*inputs)
                    targets = mb["future_actions"].flatten()
                    aux_loss = F.cross_entropy(logits.flatten(0, 1), targets, reduction="sum")
                    aux_loss = aux_loss / (targets != -100).sum().clamp_min(1)
                else:
                    new_logp, entropy, new_value = model.evaluate(*inputs)

                log_ratio = new_logp - mb["logprobs"]
                ratio = log_ratio.exp()
                adv = mb["advantages"]
                pg_loss = torch.max(-adv * ratio,
                                    -adv * ratio.clamp(1 - args.clip_eps, 1 + args.clip_eps)).mean()
                v_loss = F.mse_loss(new_value, mb["returns"])           # critic loss
                ent = entropy.mean()                                    # discrete entropy
                loss = pg_loss + args.value_loss_coef * v_loss - args.entropy_coef * ent

                if args.future_actions:
                    loss = loss + 0.1 * aux_loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()

                with torch.no_grad():
                    stats.append(torch.stack((pg_loss, v_loss, ent,
                                              ((ratio - 1) - log_ratio).mean(),
                                              ((ratio - 1).abs() > args.clip_eps).float().mean())))
        pg, value_loss, entropy_mean, kl, clipfrac = torch.stack(stats).mean(0).tolist()
        t_upd = time.time() - t_upd

        # -------------------------------------------------------------- logging
        y_pred, y_true = buf.values.flatten(), buf.returns.flatten()
        var_y = y_true.var(unbiased=False)
        ev = float("nan") if var_y == 0 else (1 - (y_true - y_pred).var(unbiased=False) / var_y).item()
        sps = int((global_step - initial_step) / (time.time() - start))
        log = {
            "losses/policy": pg, "losses/value": value_loss,
            "losses/entropy": entropy_mean, "losses/approx_kl": kl,
            "losses/clipfrac": clipfrac, "losses/explained_variance": ev,
            "charts/lr": optimizer.param_groups[0]["lr"], "perf/sps": sps,
            "perf/update_time_s": t_upd, "perf/reward_per_step": raw_rewards.item() / batch,
        }
        if args.profile_env:
            log["perf/env_time_frac"] = t_env / max(t_roll, 1e-9)
        if device.type == "cuda":
            log["perf/cuda_max_mem_mb"] = torch.cuda.max_memory_allocated(device) / 2**20
        for k, v in log.items():
            writer.add_scalar(k, v, global_step)
        if recent_returns:
            writer.add_scalar("charts/episode_return_mean100", float(np.mean(recent_returns)), global_step)
            writer.add_scalar("charts/episode_length_mean100", float(np.mean(recent_lengths)), global_step)

        if update % 5 == 0 or update == 1:
            mem = f" mem={log['perf/cuda_max_mem_mb']:.0f}MB" if device.type == "cuda" else ""
            env_time = f" env%={100 * t_env / t_roll:.0f}" if args.profile_env else ""
            print(f"upd {update}/{num_updates} step={global_step} sps={sps} "
                  f"ret100={np.mean(recent_returns) if recent_returns else float('nan'):.1f} "
                  f"len100={np.mean(recent_lengths) if recent_lengths else float('nan'):.0f} "
                  f"ent={log['losses/entropy']:.3f} kl={log['losses/approx_kl']:.4f} "
                  f"clip={log['losses/clipfrac']:.2f} ev={ev:.2f}{env_time}{mem}")

        if update % args.save_every == 0 or update == num_updates:
            torch.save({"model": model.state_dict(), "args": vars(args), "global_step": global_step},
                       run_dir / "model.pt")

    writer.close()
    env.close()
    print(f"done in {time.time() - start:.0f}s; checkpoint: {run_dir / 'model.pt'}")


if __name__ == "__main__":
    main()
