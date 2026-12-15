"""Paired development-set summaries in native score and food units."""

import argparse
import json
from pathlib import Path

import numpy as np


def bootstrap_mean_interval(differences):
    """Exploratory paired percentile interval, with a fixed resampling seed."""
    samples = np.random.default_rng(42).choice(differences, (10000, len(differences)))
    return np.percentile(samples.mean(axis=1), [2.5, 97.5]).tolist()


def summarize_food(rows):
    """Rank paired configurations by mean food fraction, retaining other costs."""
    groups = {}
    for row in rows:
        episodes = groups.setdefault(row['setting'], {})
        seed = row['environment_seed']
        if seed in episodes:
            raise ValueError('Duplicate setting and seed')
        episodes[seed] = row

    baseline = groups['ppo']
    summary = []
    for setting, episodes in groups.items():
        if episodes.keys() != baseline.keys():
            raise ValueError('Incomplete pairing against PPO')

        seeds = sorted(episodes)
        fractions = np.array([episodes[seed]['food_fraction'] for seed in seeds])
        delta = fractions - [baseline[seed]['food_fraction'] for seed in seeds]
        result = dict(
            setting=setting, n=len(seeds),
            mean_food_fraction=float(fractions.mean()),
            median_food_fraction=float(np.median(fractions)),
            delta_food_fraction_vs_ppo=float(delta.mean()),
        )
        if len(seeds) > 1:
            result['delta_ci95'] = bootstrap_mean_interval(delta)

        for field in (
            'initial_food', 'food_collected', 'food_remaining', 'score', 'win',
            'length', 'planning_ms', 'wall_seconds', 'active_transitions',
            'allocated_transitions', 'active_per_decision', 'allocated_per_decision',
        ):
            result['mean_' + field] = float(np.mean([episodes[seed][field] for seed in seeds]))
        summary.append(result)

    return sorted(summary, key=lambda row: -row['mean_food_fraction'])


def summarize_scores(path):
    """Summarize historical score-based results and pair against direct PPO."""
    groups = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = (
            row['method'], row['policy'], row['value'], row['planning_reward'],
            row['horizon'], row['budget'], row['repeats'], row['gamma'],
            (row['checkpoint'] or {}).get('sha256'),
        )
        episodes = groups.setdefault(key, {})
        seed = row['environment_seed']
        if seed in episodes:
            raise ValueError(f'Duplicate episode for {key}, seed {seed}')
        episodes[seed] = row

    direct = [episodes for key, episodes in groups.items() if key[0] == 'direct']
    if len(direct) > 1:
        raise ValueError('Expected one direct PPO baseline')

    summary = []
    for key, episodes in groups.items():
        seeds = sorted(episodes)
        scores = np.array([episodes[seed]['score'] for seed in seeds])
        result = dict(
            configuration=key, n=len(scores), mean=scores.mean(), median=np.median(scores),
        )
        for field in (
            'win', 'planning_ms', 'wall_seconds', 'active_per_decision', 'allocated_per_decision',
        ):
            result[field] = np.mean([row[field] for row in episodes.values()])

        if direct and key[0] != 'direct':
            baseline = direct[0]
            if episodes.keys() != baseline.keys():
                raise ValueError('Incomplete seed pairing')

            differences = scores - [baseline[seed]['score'] for seed in seeds]
            result['mean_delta'] = differences.mean()
            if len(seeds) > 1:
                result['delta_ci95'] = bootstrap_mean_interval(differences)
        summary.append(result)

    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('--food', action='store_true', help='Rank by mean food fraction')
    args = parser.parse_args()

    if args.food:
        rows = [json.loads(line) for line in args.path.read_text().splitlines()]
        summary = summarize_food(rows)
    else:
        summary = summarize_scores(args.path)

    for row in summary:
        print(json.dumps(row))


if __name__ == '__main__':
    main()
