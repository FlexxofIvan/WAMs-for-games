"""Compare MC and PPO at Berkeley states using independent WAM reevaluation."""

import argparse
import json
from pathlib import Path

import torch
from pacman_sampling.planners import MonteCarlo
from pacman_sampling.rollout import Config, rollout, zero_value
from pacman_wam.envs.berkeley import BerkeleyEnv
from hybrid import PPO


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(10)))
    args = parser.parse_args()
    torch.set_num_threads(1)
    ppo = PPO(Path('ppo-h2.pt'))
    with args.output.open('x') as stream:
        for seed in args.seeds:
            env = BerkeleyEnv(max_episode_steps=1000)
            agent = MonteCarlo(Config(horizon=5, budget=32, gamma=ppo.gamma, seed=100000+seed),
                               rollout_policy=ppo.policy, terminal_value=ppo.value)
            agent.collect_diagnostics = True
            reference = MonteCarlo(Config(horizon=50, budget=64, gamma=ppo.gamma, seed=200000+seed),
                                   rollout_policy=ppo.policy)
            try:
                state, info = env.reset(seed=seed)
                reference.collect_diagnostics = True
                for step in range(1000):
                    probabilities = ppo.policy(state, info['action_mask'])[0]
                    action = int(probabilities.argmax())
                    if step in (0, 50, 200):
                        # Isolate evaluation randomness so it cannot change the short search.
                        with torch.random.fork_rng():
                            torch.manual_seed(100000+seed+step)
                            selected = agent.plan(state, info['action_mask'], remaining_steps=1000-step)
                            short = list(agent.diagnostics)
                            torch.manual_seed(200000+seed+step)
                            reference.plan(state, info['action_mask'], remaining_steps=1000-step)
                            estimates = list(reference.diagnostics)
                            # Critic calibration under stochastic PPO, starting at this root.
                            result = rollout(reference.wam, state, info['action_mask'], reference.config,
                                             rollout_policy=ppo.policy, terminal_value=zero_value,
                                             remaining_steps=1000-step, generator=reference.generator)
                        record = dict(seed=seed, turn=step, ppo_action=action, mc_action=selected,
                                      probabilities=probabilities.tolist(), short=short, reference=estimates,
                                      critic=float(ppo.value(state).item()),
                                      truncated_mc_mean=float(result.returns.mean()),
                                      truncated_mc_se=float(result.returns.std()/64**.5),
                                      reference_horizon=50, reference_budget=64)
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
