# Hybrid Berkeley planning

Run these commands in `hybrid_planning/` on `feature/hybrid-planning`.
The sampling lockfile installs both local packages into the same Python 3.12+ environment.

```bash
uv sync --project ../sampling --locked
PY=../sampling/.venv/bin/python
$PY -m pytest -q -p no:cacheprovider test_hybrid.py ../sampling/tests
$PY evaluate.py --seeds {0..9} --output uniform-replay.jsonl
$PY summarize.py uniform-replay.jsonl
```

## Release and evaluation

Use the separate [ppo-h2.pt asset](https://github.com/FlexxofIvan/WAMs-for-games/releases/download/ppo-policies-v2/ppo-h2.pt)
from tag `ppo-policies-v2` (c229954), training run `future_gpu_01`.
Place it here. The source tarball contains only the WAM weights.
[Training report](../docs/ppo.md) specifies seed 0, 11 planes, 128 games,
64 steps, minibatches of 256, 9,994,240 transitions and two auxiliary
action predictions. Each JSONL row with a checkpoint records the file SHA-256,
training arguments and step. The release test checks the published seed 1000
score and length. Synthetic tests use an untrained network only for correctness.

```bash
$PY evaluate.py --checkpoint ppo-h2.pt --method direct --seeds 1000 --output reproduction.jsonl
$PY evaluate.py --checkpoint ppo-h2.pt --method pilot --seeds {0..9} --diagnostics decisions --output pilot.jsonl
$PY summarize.py pilot.jsonl
$PY evaluate.py --checkpoint ppo-h2.pt --method shooting --policy stochastic --value critic --repeats 2 --output shooting.jsonl
$PY evaluate.py --checkpoint ppo-h2.pt --method cem --value critic --repeats 2 --output cem.jsonl
```

Each decision executes one action in Berkeley originalClassic (1,000 turns).
Berkeley uses a private Python RNG. WAM ghosts use global Torch draws and
actions use a dedicated generator, both seeded with the environment seed
plus `--planning-offset` (100000). The JSON field `seed` is the planning seed.
Default CPU runs use one Torch thread. Latency includes neural inference.
Allocated work counts all rows per WAM step, active work excludes stopped rows.
Direct PPO uses neither trajectories nor WAM transitions.

MC balances legal starts within one trajectory. Each surviving rollout receives
the discounted native score increments and gamma^L times the critic divided
by reward_scale at horizon or truncation. True terminals receive no bootstrap.
Gamma comes from the checkpoint, provisionally 0.99 without it. The critic
approximates stochastic PPO continuation. Greedy or optimized future actions
can change that return. Shooting shares sampled actions across repeats using
the first survivor. One realization can favor lucky trajectories. CEM uses
its own categorical proposal and splits B over two iterations including repeats.
The standalone PPO search script remains independent.

## Study design and status

Use seeds 0–9 for development. The pilot runs greedy PPO and five MC variants
at H=5 B=32. Summaries give episode means for cost metrics and paired mean
score differences against direct PPO with 10,000 percentile bootstrap draws
(seed 42). Intervals are exploratory and conditional on one checkpoint.
Review the last 15 decisions per episode for deaths and action rankings before
increasing work. Compare H=1 (actor unused) and H=3 via `--horizon` and
B=16/32/64 via `--budget` selectively, comparing actual costs as well as H×B.
Historical baselines include native MC and exploration CEM at H=5 B=192.
Use `--reward exploration` only without the critic and check the recorded
coefficients against the historical experiment. Reserve seeds 2000–2099
for a frozen comparison if pilot evidence and resources warrant it.
See [scientific notes](../sampling/docs/scientific_content.md) for measurements.

## Local checkpoint verification

The user supplied the H=2 release asset. Its SHA-256 is
`0ca3511872c6b051d131dfb7eaa7196fedc2e9fd071a81738a55054d5d8bedb6`.
[Checkpoint metadata](docs/checkpoint.json) records all saved training arguments.
The release test reproduced the published seed-1000 Berkeley score of 2804
and length of 296. All 21 focused tests passed with the real asset present.

After the six seed-0 episodes in `trained-smoke.jsonl` finish, run
`$PY run_pilot.py` to execute seeds 1–9 with logs and explicit failure status.
It writes a combined `trained-pilot.jsonl` and `pilot-summary.jsonl`.
Full episode files and diagnostics are ignored by Git and must be retained
locally or regenerated with the recorded commands.
