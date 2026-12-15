"""Watch one Berkeley hybrid Shooting trajectory live or save it as a GIF."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

import torch
from pacman_sampling.planners import RandomShooting
from pacman_sampling.rollout import Config
from pacman_wam.envs.berkeley import BerkeleyEnv

from . import CHECKPOINT, RESULTS, ROOT
from .ppo import PPO

# Reuse the PPO branch's headless Berkeley-style board renderer.
sys.path.insert(0, str(ROOT.parent / 'scripts'))
from watch_ppo import GifBoard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--horizon', type=int, default=10)
    parser.add_argument('--budget', type=int, default=128)
    parser.add_argument('--repeats', type=int, default=4)
    parser.add_argument('--max-steps', type=int, default=1000)
    parser.add_argument('--delay', type=float, default=.08, help='Playback seconds per move')
    parser.add_argument('--gif', type=Path, default=RESULTS / 'demos/shooting-seed0.gif')
    parser.add_argument('--live', action='store_true', help='Also open the Berkeley Tk window')
    args = parser.parse_args()
    if min(args.horizon, args.budget, args.repeats, args.max_steps) < 1 or args.budget % args.repeats:
        parser.error('Use positive settings and a budget divisible by repeats')
    if args.delay <= 0:
        parser.error('Playback delay must be positive')

    metadata = args.gif.with_suffix('.json')
    if args.gif.exists() or metadata.exists():
        raise FileExistsError('Choose a new --gif path to preserve the existing trajectory')

    torch.set_num_threads(1)
    ppo = PPO(args.checkpoint)
    config = Config(
        horizon=args.horizon, budget=args.budget, repeats=args.repeats,
        gamma=ppo.gamma, seed=100000 + args.seed,
    )

    env = BerkeleyEnv(max_episode_steps=args.max_steps)
    agent = None
    frames = []
    decisions = []

    try:
        torch.manual_seed(config.seed)
        agent = RandomShooting(config, rollout_policy=ppo.policy, terminal_value=ppo.value)

        state, info = env.reset(seed=args.seed)
        initial_food = int(state['map'][:, 1].sum())
        board = GifBoard(state['map'][0, 0])
        frames.append(board.frame(state, 0))
        if args.live:
            env.render()

        for step in range(args.max_steps):
            action = agent.plan(state, info['action_mask'], remaining_steps=args.max_steps - step)
            state, _, done, truncated, info = env.step(action)
            remaining = int(state['map'][:, 1].sum())
            score = float(info['episode_return'].item())

            decisions.append(dict(
                turn=step + 1, action=action, food_collected=initial_food - remaining,
                score=score, active_transitions=agent.active_transitions,
                allocated_transitions=agent.allocated_transitions,
            ))
            frames.append(board.frame(state, score))
            if args.live:
                env.render()
                time.sleep(args.delay)
            if (done | truncated).item():
                break

        args.gif.parent.mkdir(parents=True, exist_ok=True)
        frames[0].save(
            args.gif, save_all=True, append_images=frames[1:],
            duration=round(args.delay * 1000), loop=0,
        )

        record = dict(
            environment_seed=args.seed, config=asdict(config), checkpoint=ppo.provenance,
            reward='native', policy='stochastic', value='critic', layout='originalClassic',
            initial_food=initial_food, food_collected=initial_food - remaining,
            food_fraction=(initial_food - remaining) / initial_food, score=score,
            length=len(decisions), terminated=bool(done.item()),
            truncated=bool(truncated.item()), win=bool(done.item() and remaining == 0),
            playback_seconds_per_move=args.delay, decisions=decisions,
        )
        metadata.write_text(json.dumps(record, indent=2) + '\n')
        print(json.dumps({key: record[key] for key in ('food_collected', 'score', 'length', 'win')}))
        print(args.gif)
    finally:
        if agent is not None:
            agent.wam.close()
        env.close()


if __name__ == '__main__':
    main()
