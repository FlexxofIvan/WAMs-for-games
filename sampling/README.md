# Pac-Man sampling planners

The rollout engine, random baseline, Random Shooting, Monte Carlo, CEM and single-episode evaluation are implemented.
Run from `sampling/` after `uv sync --frozen`.

```sh
uv run pytest -v -k Interfaces
```

Replace `Interfaces` with the stage name below. Omit `-k Interfaces` for all tests.

| Stage | Completion check |
|---|---|
| Interfaces | Berkeley root broadcasts into the installed CPU WAM |
| Rollouts | Default policy/value, changing masks, discount, truncation, termination and work counts |
| Shooting | Rank candidates by mean over repeats |
| MonteCarlo | Balance legal starts with an indivisible budget |
| CEM | Normalize smoothed elite counts and ignore padding |
| Integration | All four planners select legal actions, preserve the root and account for work |
| Evaluation | Two-step Berkeley episodes produce comparable metric records |

The algorithm tests cover individual calculations. Run Integration as well to check planner wiring.

```sh
.venv/bin/python scripts/evaluate.py --help
.venv/bin/python scripts/demo.py --help
```

Watch the implemented random baseline play one episode with Berkeley's renderer.

```sh
uv run python scripts/demo.py --seed 42 --delay 0.15
```

The default method is `random`. A graphical display is required.
Watch Random Shooting with 24 trajectories split into 8 candidates with 3 repeats.

```sh
uv run python scripts/demo.py --method shooting --horizon 10 --budget 24 --repeats 3
```

Watch Monte Carlo action evaluation with 24 trajectories balanced across legal starts.

```sh
uv run python scripts/demo.py --method mc --horizon 10 --budget 24
```

Monte Carlo uses independent continuations and ignores `--repeats`. Its budget
must cover every legal initial action.
The demo uses CPU with one PyTorch thread. Use `--max-steps` for a shorter episode.
Evaluate one episode and save a new CSV.

```sh
uv run python scripts/evaluate.py --method mc --horizon 10 --budget 24 --seed 42 --output results/mc_seed42.csv
```

Use `--max-steps 20` for a short check. Output paths must be new.
JSON is printed to stdout. Planning latency is mean milliseconds per decision,
and transition counts include both totals and per-decision averages.
Wall time includes setup and cleanup, plus rendering when requested. CPU CLI
execution uses one PyTorch thread. MC records its effective repeats=1 setting.

The full `--comparison results/comparison.csv` runner is still unimplemented. Verify 30 unique method/configuration/seed records and summarize
score, win rate, length, latency and transition counts. No ranking is required.

Watch CEM or evaluate it on CPU.

```sh
uv run python scripts/demo.py --method cem --horizon 10 --budget 96 --iterations 4 --repeats 3
uv run python scripts/evaluate.py --method cem --horizon 10 --budget 96 --iterations 4 --repeats 3 --max-steps 20
```

CEM divides the total trajectory budget equally across iterations. The budget
must be divisible by `iterations * repeats`. For the example above, each
iteration evaluates 8 candidates with 3 realizations each, using at most
960 model transitions per decision across all iterations.
Proposal probabilities start uniform at each real decision, are masked to legal
actions during rollout, and use executed elite actions for updates.
The best evaluated candidate across iterations supplies the selected action.
`--elite-fraction` defaults to 1/3, rounded up to at least one elite.
`--smoothing` is the weight of the elite frequencies, default 0.7.
Use a value strictly between 0 and 1 to retain support for all legal sequences.
Timesteps with no surviving elite actions retain their previous distribution.
CEM uses its own proposal and ignores the optional rollout policy.
With repeats=1, candidate evaluation uses a single stochastic realization.

### Custom planning rewards

By default all planners use the WAM score change. For an experimental objective,
pass a named Python function to a planner, rollout, or run_episode. For example:

```python
from pacman_sampling.evaluation import run_episode
from pacman_sampling.rewards import exploration_reward
from pacman_sampling.rollout import Config

row = run_episode("mc", Config(seed=42), reward_fn=exploration_reward)
```

A custom callback receives `state, actions, next_state, events, terminated,
truncated, dt` and returns one reward per trajectory. The native reward is
not passed to this callback. `events["ghosts_eaten"]` contains capture counts
recorded before respawning. Treat inputs as read-only and use the input device.
Direct calls to rollout with a custom reward require
`RolloutEnv(..., track_events=True)` from pacman_sampling.simulator.
Planners enable this adapter automatically.

The engine masks inactive rows and applies gamma. The flags come from the WAM,
so a planning horizon or external step limit can end a rollout without a
truncation flag. Use consistent units for any terminal value. Berkeley always
scores the real game. The record includes the function name in
`planning_reward`. Save any custom parameters separately.
The CLI defaults to native rewards.

### Score distributions across seeds

Evaluate one method at fixed settings across a list of episode seeds.

```sh
uv run python scripts/evaluate.py --method cem --horizon 10 --budget 96 --iterations 4 --repeats 3 --seeds 42 43 44 45 46 --output results/cem_seeds42_46.csv
```

The JSON summary includes individual scores, mean, sample standard deviation,
minimum, quartiles, median, maximum, win rate and mean episode length.
Quartiles use linear interpolation. Standard deviation is null for one episode.
The CSV retains one complete record per seed. The seed list overrides --seed.
Runs are sequential with one CPU thread. Small seed sets provide descriptive
statistics with limited evidence about performance on other episodes.

The Python interface also supports custom planning rewards.

```python
from pacman_sampling.evaluation import run_seeds, summarize_scores
from pacman_sampling.rollout import Config

records = run_seeds("mc", Config(horizon=10, budget=24), [42, 43, 44])
summary = summarize_scores(records)
```

### Histogram notebook

Open `notebooks/score_histograms.ipynb` with the sampling virtual environment
as the Python kernel. It contains executed histogram grids for the main
comparison, horizon sweep and budget sweep, plus a configuration summary table.
Run all cells to refresh from the ongoing CSV checkpoint. Each panel labels its
completed episode count, and all panels use common 100-point score bins.
The notebook supports launching from sampling/ or sampling/notebooks/.
Notebook and plotting tools are included in the development dependencies.

### Exploration reward

Use `--reward exploration` with demo.py or evaluate.py, for example:

```sh
uv run python scripts/demo.py --method mc --horizon 5 --budget 192 --reward exploration
uv run python scripts/evaluate.py --method mc --horizon 5 --budget 192 --reward exploration --seeds 0 1 2 --output results/mc_exploration.csv
```

This optional objective removes the native movement cost. An unchanged Pac-Man
position incurs a −2 penalty. A change in the stored Pac-Man heading incurs
an additional −1, including reversals. STOP preserves the WAM heading and
receives only the inactivity penalty. A loss incurs
−1000/sqrt(dt), where dt starts at 1 from each new planning root.
Food, ghost-eating and win bonuses are retained. The inactivity penalty also
applies on losing turns when Pac-Man stays still. The engine applies gamma
after this transformation, so use gamma=1 for the stated undiscounted formula.
Win and truncation do not receive a death penalty. Real scores remain native.
This discourages standing still and encourages delaying predicted death.
It does not explicitly reward visiting new locations, so revisiting cells can
remain attractive. Custom callbacks receive event counts as their fourth argument and dt as
their last argument. Older callbacks receiving the native reward must be updated.
The explicit alternative reward is
10 × food eaten + 200 × ghosts eaten + 500 × win − 2 × stationary
− 1 × turn − 1000/√dt × loss.
