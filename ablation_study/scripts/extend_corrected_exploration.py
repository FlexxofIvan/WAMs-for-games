"""Extend the corrected exploration studies and regenerate both paired reviews."""
import json
from pathlib import Path
import subprocess
import sys
import traceback
from rerun_exploration_short import ROOT, plot_studies

output = ROOT/'runs/exploration-corrected-extension30-001'
try:
    subprocess.run([sys.executable,'-Bu',str(ROOT/'scripts/extend_reward_components.py'),
        '--source',str(ROOT/'runs/exploration-corrected-short-001'),
        '--output',str(output),'--count','30'],check=True)
    pooled = output/'combined/corrected_exploration'
    records = [json.loads(p.read_text()) for p in (pooled/'data/evaluations').glob('*.json')]
    profiles = {}
    for name in ('native_caution','reward_components'):
        profile = json.loads((ROOT/'runs/exploration-corrected-short-001'/name/'profile.json').read_text())
        profile['episodes_per_controller'] = 40
        profiles[name] = profile
    plot_studies(pooled,records,profiles)
    (output/'study_reviews_complete.json').write_text(json.dumps(dict(status='complete',seeds=40,episodes=320)))
    print('COMPLETE both corrected exploration studies: 40 matched seeds',flush=True)
except BaseException:
    if output.exists():
        (output/'study_reviews_failure.txt').write_text(traceback.format_exc())
    raise
