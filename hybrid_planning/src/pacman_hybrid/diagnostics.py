"""Compare MC and PPO at Berkeley states using independent WAM reevaluation."""

import argparse
import json
from pathlib import Path

import torch
from pacman_sampling.planners import MonteCarlo
from pacman_sampling.rollout import Config, rollout, zero_value
from pacman_wam.envs.berkeley import BerkeleyEnv

from . import CHECKPOINT
from .ppo import PPO


def diagnose_state(agent, reference, ppo, state, action_mask, seed, step):
    """Record short-search rankings and independent finite-horizon estimates."""
    probabilities = ppo.policy(state, action_mask)[0]

    # Evaluation draws must not change subsequent search or real-episode draws.
    with torch.random.fork_rng():
        torch.manual_seed(100000 + seed + step)
        selected = agent.plan(state, action_mask, remaining_steps=1000 - step)
        short = list(agent.diagnostics)

        torch.manual_seed(200000 + seed + step)
        reference.plan(state, action_mask, remaining_steps=1000 - step)
        estimates = list(reference.diagnostics)

        # This omits the continuation after H50 and is not a calibration target.
        result = rollout(
            reference.wam, state, action_mask, reference.config,
            rollout_policy=ppo.policy, terminal_value=zero_value,
            remaining_steps=1000 - step, generator=reference.generator,
        )

    return dict(
        seed=seed, turn=step, ppo_action=int(probabilities.argmax()), mc_action=selected,
        probabilities=probabilities.tolist(), short=short, reference=estimates,
        critic=float(ppo.value(state).item()),
        truncated_mc_mean=float(result.returns.mean()),
        truncated_mc_se=float(result.returns.std() / 64**.5),
        reference_horizon=50, reference_budget=64,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(10)))
    args = parser.parse_args()

    torch.set_num_threads(1)
    ppo = PPO(CHECKPOINT)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open('x') as stream:
        for seed in args.seeds:
            env = BerkeleyEnv(max_episode_steps=1000)
            agent = MonteCarlo(
                Config(horizon=5, budget=32, gamma=ppo.gamma, seed=100000 + seed),
                rollout_policy=ppo.policy, terminal_value=ppo.value,
            )
            reference = MonteCarlo(
                Config(horizon=50, budget=64, gamma=ppo.gamma, seed=200000 + seed),
                rollout_policy=ppo.policy,
            )
            agent.collect_diagnostics = True
            reference.collect_diagnostics = True

            try:
                state, info = env.reset(seed=seed)
                for step in range(1000):
                    probabilities = ppo.policy(state, info['action_mask'])[0]
                    action = int(probabilities.argmax())

                    if step in (0, 50, 200):
                        record = diagnose_state(
                            agent, reference, ppo, state, info['action_mask'], seed, step,
                        )
                        print(json.dumps(record), file=stream, flush=True)

                    state, _, done, truncated, info = env.step(action)
                    if (done | truncated).item():
                        break
            finally:
                env.close()
                agent.wam.close()
                reference.wam.close()


if __name__ == '__main__':
    main()
