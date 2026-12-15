"""Run the remaining development seeds after trained-smoke.jsonl completes."""

import json
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    smoke = root / 'trained-smoke.jsonl'
    if len(smoke.read_text().splitlines()) != 6:
        raise ValueError('Complete the six seed-0 smoke episodes first')
    result = root / 'trained-pilot-rest.jsonl'
    log = root / 'pilot.log'
    status = root / 'pilot-status.json'
    if any(path.exists() for path in (result, log, status)):
        raise FileExistsError('Pilot artifacts already exist')
    with log.open('x') as stream:
        command = [sys.executable, 'evaluate.py', '--checkpoint', 'ppo-h2.pt',
                   '--method', 'pilot', '--seeds', *map(str, range(1, 10)),
                   '--diagnostics', 'pilot-decisions', '--output', result.name]
        process = subprocess.run(command, cwd=root, stdout=stream, stderr=subprocess.STDOUT)
    status.write_text(json.dumps({'returncode': process.returncode, 'command': command}))
    if process.returncode:
        raise SystemExit(process.returncode)
    combined = root / 'trained-pilot.jsonl'
    with combined.open('x') as stream:
        stream.write(smoke.read_text())
        stream.write(result.read_text())
    with (root / 'pilot-summary.jsonl').open('x') as stream:
        subprocess.run([sys.executable, 'summarize.py', combined.name], cwd=root,
                       stdout=stream, check=True)


if __name__ == '__main__':
    main()
