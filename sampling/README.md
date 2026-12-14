# Pac-Man sampling planners

This package implements Random Shooting, Monte Carlo Action Evaluation (MC),
and the discrete Cross-Entropy Method (CEM), alongside a random baseline.
The planners use the Pac-Man WAM for batched simulations and execute one
selected action at a time in the Berkeley environment.

## Setup

From the `sampling/` directory, with Python 3.12 or newer:

```sh
uv sync --frozen
uv run pytest
```

The WAM dependency and development tools are specified in `pyproject.toml`.

## Run a demo

The demo requires a graphical display. For example, watch CEM with the
exploration reward:

```sh
uv run python scripts/demo.py --method cem --reward exploration \
  --horizon 5 --budget 192 --iterations 2 --seed 0
```

Use `--method random`, `shooting`, `mc`, or `cem`. The demo defaults to
the random baseline. Adjust `--delay` and `--max-steps` as needed.

## Evaluate

Run an episode or evaluate the same settings across multiple seeds:

```sh
uv run python scripts/evaluate.py --method mc --horizon 5 --budget 192 \
  --reward exploration --seeds 0 1 2 --output results/mc.csv
```

The output path must not already exist. The CSV contains one record per
episode, including native game score, win, length, planning latency, and active
and allocated model transitions. Multi-seed runs print score statistics as
JSON. Real game scores always come from Berkeley, including when a custom
planning reward is used. Use `--help` for all options. The `--comparison`
entry point is currently unimplemented.

## Planner parameters

- `--horizon` sets the maximum simulated steps and `--budget` the total
  trajectories per decision, including all CEM iterations and repeats.
- `--repeats` controls stochastic realizations per candidate for Shooting and
  CEM. MC uses independent continuations per initial action and sets repeats
  to one. Its budget must cover all legal initial actions.
- CEM splits its budget across `--iterations`. The budget must be divisible
  by iterations × repeats. `--elite-fraction` selects the elite proportion,
  and `--smoothing` controls the weight of their action frequencies.
- `--gamma` sets the rollout discount. Evaluation also exposes `--device`.
  CPU execution uses one PyTorch thread.

Rollouts stop accumulating rewards after termination or truncation. A terminal
value is added after truncation or at the horizon, but not after genuine
termination. Default rollout actions are uniformly sampled among legal actions,
and the default terminal value is zero. CEM uses its own proposal.

## Planning rewards

The default `native` reward uses WAM score changes. Experimental rewards
are selected with `--reward`.

| Name | Planning objective |
|---|---|
| `exploration` | 20 per food, 400 per ghost, 500 for a win, −2 for inactivity, −1 for a heading change, and −(1000/dt + 50) for a loss |
| `half_turn_cost` | Exploration reward with a −0.5 heading-change cost |
| `reversal_only` | Exploration reward with a −1 cost only for a 180° reversal |
| `visitation` | Exploration-style reward without the heading-change cost, plus −1 per recorded real visit to the predicted cell |
| `visitation_decay` | Same visitation reward with coefficient 0.5 and decay 1, so past visits currently do not fade |

Here `dt` starts at one at each planning root. Visitation counts include
stationary real turns and are updated once per decision. Simulated visits do
not update them. In Python, use `functools.partial(exploration_reward, food_reward=30)`
to override individual weights. Pass the callable as `reward_fn` or as
`VisitationReward(base_reward=..., penalty=..., decay=...)` to add memory.

Custom reward callbacks receive `state, actions, next_state, events, terminated,
truncated, dt` and return one value per trajectory. The event dictionary
contains `ghosts_eaten`. Planners enable event tracking for custom rewards.
Direct rollout calls require `RolloutEnv(..., track_events=True)`.

## Results and limitations

In a 20-seed comparison at horizon 5 and budget 192, CEM with the exploration
reward achieved a median native score of 1,261. No episodes in that
comparison were wins. These results are exploratory and do not establish a
ranking across unseen seeds. See `docs/scientific_content.md` for conditions
and other findings.

`notebooks/score_histograms.ipynb` visualizes the planned comparison when its
local CSV is available. The `results/` and `scripts/job_runners/`
directories are ignored locally, so those experiment artifacts may be absent
from a checkout.
