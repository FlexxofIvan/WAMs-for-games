# Pac-Man ablation pipeline

Run from ablation_study using the parent project's Python environment.
The package reuses pacman_sampling and pacman_hybrid. Install matplotlib and
Pillow in that environment for plots and GIF replay. Select a real compatible
PPO checkpoint explicitly.

## Commands

Inspect a profile before running it.

```bash
../.venv/bin/python scripts/study.py inspect --profile smoke --checkpoint ../hybrid_planning/checkpoints/ppo-h2.pt
../.venv/bin/python scripts/study.py campaign --profile smoke --checkpoint ../hybrid_planning/checkpoints/ppo-h2.pt --device cpu --backend both --output runs/smoke
```

All stages can be called separately with the same profile, checkpoint and output.
Stages are collect, bank, risk, evaluate, summarize, mine and replay.
Use --resume when continuing collection or campaign. Completed task outputs
are retained. Partial collection and evaluation attempts use new directories.
Existing analysis outputs are retained, so use a new analysis directory when
inputs change.

Supply --config path.json for a complete explicit profile. JSON paths are
resolved relative to the current working directory. Final profiles require
provenance review and frozen=true. Default profiles provide only three small
planner configurations and must be expanded for the scientific studies in goals.md.

CPU and GPU campaign interfaces are executable, with efficiency limitations below.

```bash
../.venv/bin/python scripts/study.py campaign --profile pilot --checkpoint ../hybrid_planning/checkpoints/ppo-h2.pt --device cpu --backend both --output runs/pilot-cpu
../.venv/bin/python scripts/study.py campaign --profile pilot --checkpoint ../hybrid_planning/checkpoints/ppo-h2.pt --device cuda --backend both --output runs/pilot-cuda
../.venv/bin/python scripts/study.py benchmark --profile smoke --device cpu --output runs/benchmark
../.venv/bin/python -B -m unittest discover -s tests -v
```

Use --shard 0/2 and --shard 1/2 for simulation stages with separate outputs.
Each collection shard needs a compatible manifest. Merge into a new output with
merge --inputs path/to/shard0 path/to/shard1. Root selection must use the combined
source episodes before sharding risk tasks. Manifest identity includes scientific
profile and backend but excludes device. Completed task publication is atomic.
Concurrent writers to the same output directory are unsupported.

## Current support and limits

MC, Shooting and CEM use the existing shared algorithms with WAM or Berkeley
rollouts. Execution uses Berkeley. Berkeley replicas have private ghost RNG and
remaining-time limits. Planner calls preserve external Torch RNG. Exact trusted
Berkeley snapshots include game, RNG, elapsed time and terminal flags. Snapshot
pickle files must only be loaded from trusted runs. Capture and capsule events
are recorded during every agent transition before immediate respawn can hide them.

Collection and evaluation save complete decision observations. Risk preserves
sample loss times and prefix native score/food. Risk sampling is currently serial
per replica. Workers above one are unsupported in collection, and process-based
simulation parallelism is unfinished. Batch/chunk arguments are reserved and
currently do not change risk execution. WAM planner batches and PPO inference can
use CUDA. CUDA performance and correctness have not been validated locally.

Offline summary exports exploratory risk averages without uncertainty intervals.
Mining detects native-turn-cost streaks. GIF replay uses a bounded schematic
view of saved states. Full event galleries, MP4 overlays, reward/value studies,
independent selection evaluation and episode-bootstrap analysis remain unfinished.
The general completion suite deliberately requires richer artifacts than this
development pipeline currently emits.

No full scientific campaign has been run. Three-turn integration runs verify
stage wiring, not scientific behavior or benchmark performance.

## Bounded first checks

Run the independent preview script in a new output directory.

```bash
../.venv/bin/python -u scripts/first_checks.py \
  --checkpoint ../hybrid_planning/checkpoints/ppo-h2.pt \
  --output runs/first-checks-new
```

This uses two previously inspected development seeds (10 and 11), four source
episodes with a 1,000-turn limit, four ordinary roots and eight risk replicas
per legal action. Planner previews use a 120-turn limit. The configurations
include both-backend MC/Shooting/CEM baselines and WAM-only reward, value,
repeat and actor/critic checks. All settings are saved as JSON in the run.

Figures and raw tables are under figures/. Runtime estimates project measured
serial CPU rates to 50 or 100 episodes of 1,000 turns. These projections assume
similar per-turn costs, include amortized preview startup cost, and must be
revised after batching or parallelism changes. They are planning estimates.

Read requirements_checks.csv for the coverage gaps. A completed preview
does not satisfy the final scientific acceptance criteria. Very small numbers
of roots, episodes and replicas limit interpretation. Late-stage risk is not
represented adequately by the current state-bank selection.

## Independent jobs below 20 minutes

```bash
../.venv/bin/python -u scripts/run_short_jobs.py \
  --checkpoint ../hybrid_planning/checkpoints/ppo-h2.pt \
  --output runs/short-hypotheses-new
```

This queues seven independent hypothesis jobs sequentially on CPU. Each is
estimated below 20 minutes from the first preview, with a 19-minute runtime
limit. The total queue estimate is about 80 minutes. Logs, exact profiles, code
snapshots, progress and individual completion statuses are saved in the queue
directory. Each completed job exports PDF/SVG/PNG and raw CSV tables. Failed
or time-limited jobs preserve partial data and do not prevent subsequent jobs
from starting. Always choose a new output directory.

## Longer development pilots

```bash
../.venv/bin/python -u scripts/start_longer_pilots.py \
  --output runs/longer-pilots-new
```

This launches risk precision, discount-matched actor/critic and learned-versus-real
MC sampling pilots sequentially on CPU. Exact settings are saved in plan.json
and per-job profile.json files. Rough total runtime is two to four hours,
with a two-hour limit per job. Logs, partial records, status and basic plots are
retained. Use a new output directory. These jobs use development seeds and
do not launch a frozen final campaign.
