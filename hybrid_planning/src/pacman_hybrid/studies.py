"""Run small paired food-based studies through the existing evaluator."""

import json

import torch
from pacman_sampling.rollout import Config

from . import CHECKPOINT
from .analysis import summarize_food
from .evaluation import evaluate
from .ppo import PPO


def read_records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def run_study(settings, output, *, baseline_paths=(), baseline_settings=(),
              seeds=range(10), checkpoint=CHECKPOINT, max_steps=1000):
    """Evaluate (name, method, policy, value, reward, H, B, repeats) settings.

    Seeds refer to Berkeley episodes. Planning seeds add 100000. Existing
    result directories are preserved, and completed episodes survive failures.
    """
    output.mkdir()
    rows = []

    try:
        torch.set_num_threads(1)
        ppo = PPO(checkpoint)
        baseline = [
            row
            for path in baseline_paths
            for row in read_records(path)
            if row['setting'] in baseline_settings
        ]
        seeds = list(seeds)

        # Missing or repeated seeds invalidate paired differences.
        for setting in baseline_settings:
            observed = sorted(row['environment_seed'] for row in baseline
                              if row['setting'] == setting)
            if observed != sorted(seeds):
                raise ValueError(f'Incomplete baseline seeds for {setting}')

        provenance = dict(
            settings=settings, seeds=seeds, device='cpu', threads=1,
            planning_offset=100000, gamma=ppo.gamma, checkpoint=ppo.provenance,
            primary_metric='mean_food_fraction', max_steps=max_steps,
            layout='originalClassic', baseline_paths=[str(path) for path in baseline_paths],
        )
        (output / 'settings.json').write_text(json.dumps(provenance, indent=2) + '\n')

        with (output / 'episodes.jsonl').open('x') as stream:
            for setting, method, policy, value, reward, horizon, budget, repeats in settings:
                for seed in seeds:
                    config = Config(
                        horizon=horizon, budget=budget, repeats=repeats,
                        gamma=ppo.gamma, seed=100000 + seed,
                    )
                    model = ppo if policy != 'uniform' or value == 'critic' else None
                    row = evaluate(config, seed, method, policy, value, model,
                                   reward=reward, max_steps=max_steps)
                    row['setting'] = setting
                    rows.append(row)

                    print(json.dumps(row), file=stream, flush=True)
                    print(setting, seed, row['food_collected'], row['initial_food'],
                          row['score'], round(row['planning_ms'], 2), flush=True)

                progress = dict(completed=len(rows), setting=setting)
                (output / 'progress.json').write_text(json.dumps(progress))

        summary = summarize_food(baseline + rows)
        (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')

    except Exception as error:
        status = dict(success=False, completed=len(rows), error=str(error))
        (output / 'status.json').write_text(json.dumps(status))
        raise

    status = dict(success=True, completed=len(rows))
    (output / 'status.json').write_text(json.dumps(status))
