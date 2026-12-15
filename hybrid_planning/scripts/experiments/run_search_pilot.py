"""Matched Berkeley Shooting/PPO and CEM/critic development pilot."""

import json
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parents[2]
    output = root / 'results/search-pilot'
    output.mkdir()  # Preserve earlier results.
    commands = []
    try:
        with (output / 'run.log').open('x') as log:
            for method, policy in [('shooting', 'stochastic'), ('cem', 'uniform')]:
                command = [sys.executable, 'scripts/evaluate.py', '--checkpoint', 'checkpoints/ppo-h2.pt',
                           '--method', method, '--policy', policy, '--value', 'critic',
                           '--horizon', '5', '--budget', '32', '--repeats', '2',
                           '--seeds', *map(str, range(10)),
                           '--output', f'results/search-pilot/{method}.jsonl']
                commands.append(command)
                subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT,
                               check=True)
        rows = [json.loads(line) for line in (root / 'results/trained-pilot.jsonl').read_text().splitlines()]
        baseline = [row for row in rows if row['method'] == 'direct']
        if len(baseline) != 10:
            raise ValueError('Expected ten direct PPO baseline episodes')
        with (output / 'comparison.jsonl').open('x') as stream:
            for row in baseline:
                print(json.dumps(row), file=stream)
            for method in ('shooting', 'cem'):
                stream.write((output / f'{method}.jsonl').read_text())
        with (output / 'summary.jsonl').open('x') as stream:
            subprocess.run([sys.executable, 'scripts/summarize.py', 'results/search-pilot/comparison.jsonl'],
                           cwd=root, stdout=stream, check=True)
    except Exception as error:
        (output / 'status.json').write_text(json.dumps(dict(success=False,
            error=str(error), commands=commands), indent=2))
        raise
    (output / 'status.json').write_text(json.dumps(dict(success=True, commands=commands), indent=2))


if __name__ == '__main__':
    main()
