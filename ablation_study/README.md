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
