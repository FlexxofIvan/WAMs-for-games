"""Evaluate one configuration or the matched MC pilot in Berkeley."""

import argparse
from functools import partial
import json
from pathlib import Path

import torch
from pacman_sampling.evaluation import run_episode
from pacman_sampling.planners import PLANNERS
from pacman_sampling.rewards import REWARDS
from pacman_sampling.rollout import Config, uniform_policy, zero_value

from .ppo import DirectPPO, PPO


PILOT = [
    ('direct', 'greedy', 'zero'),
    ('mc', 'uniform', 'zero'),
    ('mc', 'stochastic', 'zero'),
    ('mc', 'uniform', 'critic'),
    ('mc', 'stochastic', 'critic'),
    ('mc', 'greedy', 'critic'),
]


def evaluate(config, seed, method, policy, value, ppo=None, *, max_steps=1000,
             diagnostics=None, reward='native'):
    """Run one real episode with independent Berkeley and planning seeds."""
    if method == 'direct':
        config = Config(
            device=config.device, seed=config.seed, gamma=config.gamma, horizon=0, budget=0,
        )
        policy = 'greedy'

    if method == 'cem' and policy != 'uniform':
        raise ValueError('CEM uses its own proposal')
    if method == 'direct' and (value != 'zero' or reward != 'native'):
        raise ValueError('Direct PPO does not use a planning objective')
    if value == 'critic' and reward != 'native':
        raise ValueError('The critic requires native rewards')
    if ppo is None and (policy != 'uniform' or value == 'critic'):
        raise ValueError('PPO inference requires --checkpoint')

    actor = uniform_policy
    if policy != 'uniform':
        actor = ppo.greedy if policy == 'greedy' else ppo.policy

    planner = DirectPPO if method == 'direct' else PLANNERS[method]
    row = run_episode(
        method, config, environment_seed=seed, max_steps=max_steps,
        planner_factory=partial(planner, rollout_policy=actor),
        terminal_value=ppo.value if value == 'critic' else zero_value,
        reward_fn=REWARDS[reward], diagnostics=diagnostics,
    )
    row.update(
        environment_seed=seed, policy=policy, value=value,
        loss=row['terminated'] and not row['win'],
        checkpoint=ppo.provenance if ppo else None,
        threads=torch.get_num_threads(), layout='originalClassic',
    )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=['pilot', 'direct', 'mc', 'shooting', 'cem'], default='mc')
    parser.add_argument('--policy', choices=['uniform', 'stochastic', 'greedy'], default='uniform')
    parser.add_argument('--value', choices=['zero', 'critic'], default='zero')
    parser.add_argument('--reward', choices=REWARDS, default='native')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    parser.add_argument('--planning-offset', type=int, default=100000)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--horizon', type=int, default=5)
    parser.add_argument('--budget', type=int, default=32)
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--diagnostics', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()

    iterations = 2 if args.method == 'cem' else 1
    if min(args.horizon, args.repeats, args.budget) < 1 or args.budget % (iterations * args.repeats):
        parser.error('Use positive H, repeats and B divisible by iterations × repeats')
    if args.method in ('pilot', 'mc') and (args.budget < 5 or args.repeats != 1):
        parser.error('MC needs capacity for all five actions and repeats=1')
    if args.method == 'pilot' and args.reward != 'native':
        parser.error('The pilot uses native rewards')

    torch.set_num_threads(1)
    ppo = PPO(args.checkpoint, args.device) if args.checkpoint else None
    methods = PILOT if args.method == 'pilot' else [(args.method, args.policy, args.value)]
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open('x') as stream:
        for seed in args.seeds:
            config = Config(
                horizon=args.horizon, budget=args.budget, repeats=args.repeats,
                gamma=ppo.gamma if ppo else 0.99, device=args.device,
                seed=seed + args.planning_offset,
            )
            for method, policy, value in methods:
                diagnostics = None
                if args.diagnostics and method == 'mc':
                    diagnostics = args.diagnostics / f'{policy}-{value}'

                row = evaluate(config, seed, method, policy, value, ppo,
                               diagnostics=diagnostics, reward=args.reward)
                print(json.dumps(row), file=stream, flush=True)
                print(seed, method, policy, value, row['score'], row['wall_seconds'], flush=True)


if __name__ == '__main__':
    main()
