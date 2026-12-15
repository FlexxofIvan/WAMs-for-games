"""Run the remaining development seeds after trained-smoke.jsonl completes."""

import json
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parents[2]
    smoke = root / 'results/trained-smoke.jsonl'
    if len(smoke.read_text().splitlines()) != 6:
        raise ValueError('Complete the six seed-0 smoke episodes first')
    result = root / 'results/trained-pilot-rest.jsonl'
    log = root / 'results/pilot.log'
    status = root / 'results/pilot-status.json'
    if any(path.exists() for path in (result, log, status)):
        raise FileExistsError('Pilot artifacts already exist')
    with log.open('x') as stream:
        command = [sys.executable, 'scripts/evaluate.py', '--checkpoint', 'checkpoints/ppo-h2.pt',
                   '--method', 'pilot', '--seeds', *map(str, range(1, 10)),
                   '--diagnostics', 'results/pilot-decisions', '--output', str(result)]
        process = subprocess.run(command, cwd=root, stdout=stream, stderr=subprocess.STDOUT)
    status.write_text(json.dumps({'returncode': process.returncode, 'command': command}))
    if process.returncode:
        raise SystemExit(process.returncode)
    combined = root / 'results/trained-pilot.jsonl'
    with combined.open('x') as stream:
        stream.write(smoke.read_text())
        stream.write(result.read_text())
    with (root / 'results/pilot-summary.jsonl').open('x') as stream:
        subprocess.run([sys.executable, 'scripts/summarize.py', str(combined)], cwd=root,
                       stdout=stream, check=True)


if __name__ == '__main__':
    main()
