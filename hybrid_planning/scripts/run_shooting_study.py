"""Food-based Shooting horizon, budget and repeats comparisons."""

import argparse

from pacman_hybrid import RESULTS
from pacman_hybrid.studies import run_study


SETTINGS = [
    ('shooting-h10-b32-r2', 'shooting', 'stochastic', 'critic', 'native', 10, 32, 2),
    ('shooting-h5-b64-r4', 'shooting', 'stochastic', 'critic', 'native', 5, 64, 4),
    ('shooting-h10-b64-r4', 'shooting', 'stochastic', 'critic', 'native', 10, 64, 4),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    study = parser.add_mutually_exclusive_group()
    study.add_argument('--larger-budget', action='store_true')
    study.add_argument('--horizon', type=int, help='Test this horizon at B128 repeats4')
    args = parser.parse_args()
    if args.horizon is not None and args.horizon < 1:
        parser.error('Horizon must be positive')

    settings = SETTINGS
    destination = 'shooting-study'
    baseline_paths = [RESULTS / 'food-sweep/episodes.jsonl']
    baseline_settings = ['ppo', 'hybrid-shooting']

    if args.larger_budget:
        settings = [
            ('shooting-h10-b128-r4', 'shooting', 'stochastic', 'critic', 'native', 10, 128, 4),
            ('shooting-h10-b256-r4', 'shooting', 'stochastic', 'critic', 'native', 10, 256, 4),
        ]
        destination = 'shooting-budget-study'
        baseline_paths.append(RESULTS / 'shooting-study/episodes.jsonl')
        baseline_settings.append('shooting-h10-b64-r4')

    if args.horizon is not None:
        settings = [(f'shooting-h{args.horizon}-b128-r4', 'shooting', 'stochastic',
                     'critic', 'native', args.horizon, 128, 4)]
        destination = f'shooting-h{args.horizon}-study'
        baseline_paths.append(RESULTS / 'shooting-budget-study/episodes.jsonl')
        baseline_settings.append('shooting-h10-b128-r4')

    run_study(settings, RESULTS / destination, baseline_paths=baseline_paths,
              baseline_settings=baseline_settings)


if __name__ == '__main__':
    main()
