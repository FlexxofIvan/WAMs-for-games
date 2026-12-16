import argparse, json, sys
from pathlib import Path
import torch
from pacman_wam.envs.pacman import PacmanEnv

parser = argparse.ArgumentParser()
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--attempt', type=int, default=1)
args = parser.parse_args()
OUT = Path(__file__).resolve().parents[2] / f'experiments/llm_gameplay/luna6/seed_{args.seed}/attempt_{args.attempt:02d}'
OUT.mkdir(parents=True, exist_ok=False)
trajectory = OUT / 'trajectory.jsonl'
torch.set_num_threads(1)
env = PacmanEnv(num_envs=1, device='cpu', backend='eager', max_episode_steps=1000)
state, info = env.reset(seed=args.seed)
step = 0
food0 = int(state['map'][0, 1].sum().item())

def obs():
    s = env.get_state()
    m = s['map'][0]
    h, w = m.shape[-2:]
    pos = s['positions'][0]
    chars=[]
    ghosts=[]
    for i in range(1, pos.shape[0]):
        xy=[round(float(v),1) for v in pos[i].tolist()]
        ghosts.append({'id':i-1,'xy':xy,'direction':int(s['directions'][0,i]),'scared':int(s['scared_timers'][0,i-1])})
    px,py=[int(round(float(v))) for v in pos[0].tolist()]
    for y in range(h-1,-1,-1):
        row=[]
        for x in range(w):
            if m[0,y,x]: c='#'
            elif (x,y)==(px,py): c='P'
            elif any(tuple(map(lambda q:int(round(q)),g['xy']))==(x,y) for g in ghosts): c='G'
            elif m[2,y,x]: c='o'
            elif m[1,y,x]: c='.'
            else: c=' '
            row.append(c)
        chars.append(''.join(row).rstrip())
    legal=info['action_mask'][0].nonzero().flatten().tolist()
    return {'step':step,'score':float(info['episode_return'][0]),'food_remaining':int(m[1].sum()),'capsules_remaining':int(m[2].sum()),'pacman_xy':[px,py],'direction':int(s['directions'][0,0]),'ghosts':ghosts,'legal_actions':legal,'terminated':bool(done[0]) if step else False,'maze':'\n'.join(chars)}

def emit(): print(json.dumps(obs(),separators=(',',':')),flush=True)
done=torch.tensor([False])
print('READY',flush=True); emit()
for line in sys.stdin:
    cmd=json.loads(line)
    if cmd.get('quit'): break
    acts=cmd['actions']
    for a in acts:
        pre=obs(); ss=env.get_state()
        _, reward, term, trunc, info=env.step(int(a)); step+=1
        done=term|trunc
        s=env.get_state(); m=s['map'][0]
        post=obs()
        rec={'step':step,'before':pre,'action':int(a),'after':post,'reward':float(reward[0]),'score':float(info['episode_return'][0]),'food_remaining':int(m[1].sum()),'food_collected':food0-int(m[1].sum()),'capsules_remaining':int(m[2].sum()),'terminated':bool(term[0]),'truncated':bool(trunc[0]),'ghosts_eaten':None}
        with trajectory.open('a') as f: f.write(json.dumps(rec)+'\n')
        if bool(done[0]): break
    emit()
    if bool(done[0]): print('EPISODE_DONE',flush=True); break
env.close()
