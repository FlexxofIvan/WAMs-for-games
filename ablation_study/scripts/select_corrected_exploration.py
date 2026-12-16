"""Install the audited 40-seed corrected exploration figures in the selection."""
import hashlib
import json
from pathlib import Path
import shutil
from style_selected_figures import combined, setup, COLORS, INPUTS, ROOT

selected = ROOT/'runs/selected-figures-001'
source = ROOT/'runs/exploration-corrected-extension30-001'
assert json.loads((source/'study_reviews_complete.json').read_text())['status']=='complete'
assert json.loads((source/'result.json').read_text())['review']['audit']=='passed'
output = ROOT/'runs/selected-corrected-exploration-001'
output.mkdir(exist_ok=False)
setup()
order = [('exploration_H5','Exploration reward')]
terms = [('food_reward','food reward'),('ghost_reward','ghost reward'),('win_reward','win reward'),
         ('inactivity_penalty','inactivity penalty'),('turn_penalty','turn penalty'),('early_death_penalty','early-death penalty')]
order += [('exploration_without_'+term,'Without '+name) for term,name in terms]
pairs = [('exploration_without_'+term,'exploration_H5','Remove '+name,'Remove '+term) for term,name in terms]
for label,_ in order:
    COLORS[label] = '#d17831' if label=='exploration_H5' else '#287c9e'
pooled = source/'combined/corrected_exploration'
combined(output,'reward_components','Exploration reward components',pooled/'reward_components/figures/episodes.csv',order,pairs,[],
         subtitle='40 matched seeds (10–49) · H=5, B=16 · waiting cost 2 · death cost 50 + 1000/dt')
horizon = output/'exploration_horizon'
horizon.mkdir()
for p in (pooled/'native_caution/figures').iterdir():
    shutil.copy2(p,horizon/p.name)
(output/'provenance.json').write_text(json.dumps(dict(source=str(source),inputs=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(INPUTS)],
    seeds=list(range(10,50)),simulations_run=0),indent=2)+'\n')
backup=ROOT/'runs/selected-figures-before-corrected-exploration-001'
shutil.copytree(selected,backup)
manifest=json.loads((selected/'sources.json').read_text())
manifest=[r for r in manifest if not r['file'].startswith(('reward_components/','exploration_horizon/'))]
for name in ('reward_components','exploration_horizon'):
    target=selected/name
    if target.exists(): shutil.rmtree(target)
    shutil.copytree(output/name,target)
    for p in (output/name).iterdir():
        destination=target/p.name
        assert p.read_bytes()==destination.read_bytes()
        manifest.append(dict(file=str(destination.relative_to(selected)),source=str(p.relative_to(ROOT)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
(selected/'sources.json').write_text(json.dumps(manifest,indent=2)+'\n')
with (selected/'README.md').open('a') as f:
    f.write('\nCorrected exploration update replaces the reward-component figure and adds exploration_horizon using 40 matched seeds 10–49, B16, waiting cost 2 and death cost 50+1000/dt. Designated reward ablations override their respective coefficients. The early-death ablation retains the fixed death cost of 50. Only exploration-reward variants are included in these new figures. Original native-reward controls were not rerun and are excluded from the corrected component figure. All 320 unique episodes passed trace audits. The broad model-comparison figures still describe the earlier configurations and should not be read as comparisons of these corrected settings. Earlier selected figures are archived under runs/selected-figures-before-corrected-exploration-001. Current corrected plot sources are under runs/selected-corrected-exploration-001.\n')
for r in manifest:
    assert (selected/r['file']).read_bytes()==(ROOT/r['source']).read_bytes()
print(selected)
