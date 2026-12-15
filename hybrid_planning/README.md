# Hybrid Berkeley planning

PPO-guided Monte Carlo, Random Shooting and CEM use the existing
`pacman_sampling` rollout engine. Actions execute in Berkeley Pac-Man, with
WAM used for planning. Work is on `feature/hybrid-planning`.

## Layout

```text
src/pacman_hybrid/     PPO adapter, evaluation, summaries, diagnostics and study runner
scripts/              Thin evaluation/demo entry points and explicit study settings
scripts/experiments/  Earlier score-based pilots retained for reproducibility
tests/                Numerical and integration checks
docs/                 Technical handoff and checkpoint provenance
checkpoints/          Local pretrained PPO files, excluded from Git
results/              Experiment records, summaries, logs, diagnostics and demos
```

## Shared environment

From `hybrid_planning/`, use Python 3.12 and the same environment as sampling.
The lockfile resolves both local packages as editable dependencies. `--inexact`
retains the additional sampling development tools already in this environment.

```bash
UV_PROJECT_ENVIRONMENT=../sampling/.venv uv sync --locked --inexact
PY=../sampling/.venv/bin/python
$PY -m pytest -q tests ../sampling/tests
```

## Checkpoint

Place the user-supplied H=2 checkpoint in `checkpoints/ppo-h2.pt`.
It is the `future_gpu_01` release asset at tag `ppo-policies-v2` (c229954),
with SHA-256 `0ca3511872c6b051d131dfb7eaa7196fedc2e9fd071a81738a55054d5d8bedb6`.
[Saved training configuration](docs/checkpoint.json) records the source metadata.
The adapter restores 11 planes, upscale 3, two auxiliary action offsets,
gamma .99 and reward scale .01. The release integration test reproduces
Berkeley seed 1000 at 2804 points over 296 turns. Other checkpoints remain in
`checkpoints/` for reference. No PPO retraining is performed.

## Evaluation and summaries

```bash
$PY scripts/evaluate.py --checkpoint checkpoints/ppo-h2.pt --method direct \
  --seeds 1000 --output results/reproduction.jsonl

$PY scripts/evaluate.py --checkpoint checkpoints/ppo-h2.pt --method shooting \
  --policy stochastic --value critic --horizon 10 --budget 128 --repeats 4 \
  --seeds 0 1 2 --output results/shooting-example.jsonl

$PY scripts/evaluate.py --checkpoint checkpoints/ppo-h2.pt --method mc \
  --policy stochastic --value critic --horizon 5 --budget 32 \
  --seeds 0 1 2 --output results/mc-example.jsonl

$PY scripts/evaluate.py --checkpoint checkpoints/ppo-h2.pt --method cem \
  --value critic --horizon 5 --budget 32 --repeats 2 \
  --seeds 0 1 2 --output results/cem-example.jsonl

$PY scripts/summarize.py --food results/food-sweep/episodes.jsonl
$PY scripts/summarize.py results/trained-pilot.jsonl
```

`pacman-hybrid` in the shared environment also runs the evaluator. `--policy`
and `--value` independently select the actor and critic, with uniform/zero as
defaults. CEM uses its existing proposal. Exploration reward requires zero value
because the PPO critic predicts native-score returns. The checkpoint's reward
scale converts critic values to native units by division.

The shared evaluator logs initial food, remaining food, collected food and food
fraction. Food means ordinary pellets, excluding capsules. Mean food fraction
is the primary selection criterion. Win rate, native score and inference cost
are secondary outcomes. All originalClassic episodes start with 229 pellets.
Older score-only records do not supply reliable food counts.

Planning seeds add 100000 to Berkeley seeds. Berkeley uses a private Python RNG,
while WAM transitions and sampled actions use Torch streams. CPU studies use
one thread. Latency includes neural inference. Allocated transitions count all
simulator rows per step, and active transitions exclude stopped trajectories.
Bootstrapping applies at horizon and truncation, with the actual rollout length,
and never after true termination. Greedy continuations and optimized sequences
with the stochastic-policy critic remain approximations.

## Small development studies

The study scripts define their configurations explicitly and share one simple
episode/logging loop in `pacman_hybrid.studies`. They preserve existing output
directories. Save or choose a separate destination before rerunning a completed
study. No script replaces an existing result directory automatically.

```bash
$PY scripts/food_sweep.py
$PY scripts/run_shooting_study.py
$PY scripts/run_shooting_study.py --larger-budget
$PY scripts/run_shooting_study.py --horizon 15
```

Outputs go to `results/food-sweep/`, `results/shooting-study/`,
`results/shooting-budget-study/` and `results/shooting-h15-study/` respectively.
Each contains settings, episode records, progress, summary and completion/failure
status. Only summaries and small metadata belong in Git. Raw records, logs,
checkpoints and GIFs remain local. Per-episode records are flushed on completion
so partial work survives failure. Food summaries require paired Berkeley seeds
and use exploratory 10000-draw percentile bootstrap intervals with seed 42.
Intervals are uncorrected for multiple comparisons.

The earlier score-based pilots are in `scripts/experiments/`. Their historical
settings and recorded commands retain the paths used at execution time.
Completed experiment directories formerly at the project root have moved under
`results/`. Root JSONL records have likewise moved there. Results and checkpoint
contents were preserved during reorganization. The H15 run was paused at the user's request after seeds 0–5 completed.
Its partial results and pause status are in `results/shooting-h15-study/`.

Ten reused development seeds and one checkpoint limit scientific conclusions.
No held-out comparison or fitted critic calibration has been completed.
[Scientific observations](../sampling/docs/scientific_content.md) remain in the
existing user-curated file. Current code interfaces and status are summarized
in [the technical handoff](docs/project_context.md).

## Diagnostics and demo

```bash
$PY scripts/diagnose.py --seeds 0 --output results/diagnostic-seed0.jsonl
$PY scripts/demo.py --seed 0 --gif results/demos/shooting-seed0.gif
$PY scripts/demo.py --live --seed 1 --gif results/demos/shooting-seed1.gif
```

The diagnostic compares short MC and PPO action choices at PPO-visited Berkeley
states with independent finite H50 WAM returns. These have model error, sampling
error and an omitted return tail. They do not establish Berkeley counterfactual
improvement or critic calibration.

The demo defaults to Shooting H10 B128 repeats4 with native reward and PPO actor
and critic. It reuses the PPO branch's Berkeley-style GIF renderer. The movie
shows executed Berkeley actions. Playback defaults to .08 seconds per move,
independent of planner latency. The adjacent JSON stores the configuration,
checkpoint hash, actions, food counts, score and simulation work. `--live` opens
the native Berkeley Tk window in a graphical session. Both modes preserve existing
GIF and JSON files. The earlier complete seed-0 demo is in
`results/demos/shooting-h10-b128-r4-seed0.gif`.
