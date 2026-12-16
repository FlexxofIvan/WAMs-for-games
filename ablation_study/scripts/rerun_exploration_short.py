"""Rerun the short exploration-reward studies with the historical penalties."""
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/pacman-ablation-matplotlib')
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), *[str(ROOT.parent/p) for p in ('src', 'sampling/src', 'hybrid_planning/src')]]
from pacman_ablation.pipeline import Run, evaluate
from pacman_ablation.storage import publish
from review_completed_jobs import audit_episodes, episode_figures, interval, save, table, SEED


def plot_studies(output, records, profiles):
    import numpy as np
    import matplotlib.pyplot as plt
    for name, profile in profiles.items():
        directory = output/name
        directory.mkdir()
        publish(directory/'profile.json', profile)
        labels = {c['label'] for c in profile['planner_configs']}
        selected = []
        for path in (output/'data/evaluations').glob('*.json'):
            record = json.loads(path.read_text())
            if record['settings']['label'] in labels:
                record['episode']['trace_ref'] = str((output/'data'/record['episode']['trace_ref']).resolve())
                publish(directory/'data/evaluations'/path.name, record)
                selected.append(record)
        figures = directory/'figures'
        figures.mkdir()
        if name == 'reward_components':
            episode_figures(directory, figures, profile)
        else:
            audit_episodes(directory, selected)
            rng = np.random.default_rng(SEED)
            statistics = []
            fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout='constrained')
            for col,(metric,scale,title) in enumerate((('food_fraction',100.,'Food collected (%)'),
                    ('native_score',1.,'Native score'),('turns',1.,'Episode length (turns)'))):
                values = {}
                for i,(label,color) in enumerate((('exploration_H5','#287c9e'),('exploration_H20','#d17831'))):
                    group = sorted((r['episode'] for r in selected if r['settings']['label']==label), key=lambda r:r['seed'])
                    x = np.array([r[metric] for r in group])*scale
                    values[label] = x
                    mean,low,high = interval(x,rng)
                    axes[0,col].scatter(i+np.linspace(-.12,.12,len(x)),x,color=color,alpha=.6,s=20)
                    axes[0,col].errorbar(i,mean,yerr=[[mean-low],[high-mean]],fmt='ko',capsize=3)
                delta = values['exploration_H20']-values['exploration_H5']
                mean,low,high = interval(delta,rng)
                axes[1,col].errorbar(mean,0,xerr=[[mean-low],[high-mean]],fmt='o',capsize=3,color='#287c9e')
                axes[1,col].axvline(0,color='grey',ls='--',lw=.8)
                axes[1,col].set_yticks([0],['H20 − H5'] if col==0 else [''])
                axes[1,col].set_xlabel('Food change (pp)' if col==0 else 'Change in '+title.lower())
                axes[0,col].set_xticks([0,1],['H5','H20'])
                axes[0,col].set_title(title)
                for ax in axes[:,col]: ax.grid(alpha=.2)
                statistics.append(dict(metric=metric,scale=scale,mean=mean,low=low,high=high,seeds=profile["episodes_per_controller"]))
            fig.suptitle(f'Exploration reward · B=16 · {profile["episodes_per_controller"]} matched seeds\nWaiting cost 2 · death cost 50 + 1000/dt · pointwise 95% bootstrap intervals')
            save(fig,figures,'performance_and_paired_effects')
            table(figures/'paired_effects.csv',statistics)


def main(output):
    import numpy as np
    import matplotlib.pyplot as plt
    output.mkdir(exist_ok=False)
    source = ROOT/'runs/short-hypotheses-20261215-001'
    profiles = {}
    configs = {}
    for name in ('native_caution', 'reward_components'):
        profile = deepcopy(json.loads((source/name/'profile.json').read_text()))
        profile.update(seed_start=10, episodes_per_controller=10)
        profile['planner_configs'] = [c for c in profile['planner_configs'] if c.get('reward') == 'exploration']
        for case in profile['planner_configs']:
            # Specific removals override the corrected reference settings.
            parameters = dict(inactivity_penalty=2., death_penalty=50., early_death_penalty=1000.)
            parameters.update(case.get('reward_parameters', {}))
            case['reward_parameters'] = parameters
            assert case['config']['budget'] == 16
            label = case['label']
            assert label not in configs or configs[label] == case
            configs[label] = case
        profiles[name] = profile
    combined = dict(profiles['reward_components'], name='corrected_exploration', planner_configs=list(configs.values()))
    assert len(configs) == 8
    publish(output/'profile.json', combined)
    hashes = {}
    for folder in ('src', 'scripts'):
        for p in (ROOT/folder).rglob('*.py'):
            target = output/'code_snapshot'/p.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, target)
            hashes[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    publish(output/'provenance.json', dict(code_hashes=hashes, source=str(source), device='cpu', threads=1,
            checkpoint_sha256=hashlib.sha256(Path(combined['ppo_checkpoint']).read_bytes()).hexdigest(),
            seeds=list(range(10,20)), unique_configurations=8, expected_episodes=80,
            shared_H5_evaluated_once=True, no_native_reward_configurations_rerun=True))
    try:
        print('START 80 episodes: 8 exploration configurations, seeds 10–19, B=16', flush=True)
        evaluate(Run(combined, output/'data', 'cpu', backend='wam'))
        records = [json.loads(p.read_text()) for p in (output/'data/evaluations').glob('*.json')]
        assert len(records) == 80
        audit_episodes(output, records)
        for label in configs:
            assert sorted(r['episode']['seed'] for r in records if r['settings']['label']==label) == list(range(10,20))
        plot_studies(output, records, profiles)
        publish(output/'result.json',dict(status='complete',episodes=80,seeds_per_configuration=10,
                trace_audit='passed',studies=list(profiles)))
        print('COMPLETE: 80 episodes audited; both studies plotted',flush=True)
    except BaseException:
        publish(output/'failure.json',dict(status='failed',traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output.resolve())
