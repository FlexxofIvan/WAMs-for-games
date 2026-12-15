"""Bounded MC sensitivity study and independent model-based diagnostic."""

import json
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parents[2]
    output = root / 'results/mc-study'
    output.mkdir()
    commands = []
    settings = [(5, 64, 'native', 'critic'), (10, 32, 'native', 'critic'),
                (10, 64, 'native', 'critic'), (5, 32, 'exploration', 'zero')]
    try:
        with (output / 'run.log').open('x') as log:
            commands.append([sys.executable, 'scripts/diagnose.py', '--output', 'results/mc-study/diagnostic.jsonl'])
            subprocess.run(commands[-1], cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
            for horizon, budget, reward, value in settings:
                name = f'h{horizon}-b{budget}-{reward}-{value}'
                command = [sys.executable, 'scripts/evaluate.py', '--method', 'mc', '--checkpoint', 'checkpoints/ppo-h2.pt',
                           '--policy', 'stochastic', '--value', value, '--reward', reward,
                           '--horizon', str(horizon), '--budget', str(budget),
                           '--seeds', *map(str, range(10)), '--output', f'results/mc-study/{name}.jsonl']
                commands.append(command)
                subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
        with (output / 'comparison.jsonl').open('x') as stream:
            stream.write((root / 'results/trained-pilot.jsonl').read_text())
            for horizon, budget, reward, value in settings:
                stream.write((output / f'h{horizon}-b{budget}-{reward}-{value}.jsonl').read_text())
        with (output / 'summary.jsonl').open('x') as stream:
            subprocess.run([sys.executable, 'scripts/summarize.py', 'results/mc-study/comparison.jsonl'],
                           cwd=root, stdout=stream, check=True)
    except Exception as error:
        (output / 'status.json').write_text(json.dumps(dict(success=False, error=str(error), commands=commands)))
        raise
    (output / 'status.json').write_text(json.dumps(dict(success=True, commands=commands)))


if __name__ == '__main__':
    main()
