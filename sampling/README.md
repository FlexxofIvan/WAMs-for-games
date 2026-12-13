# Pac-Man sampling planners

Scaffold only. The completion tests deliberately raise `NotImplementedError` until
each stage is implemented. Run from `sampling/` after `uv sync --frozen`.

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
After implementation, manually check `scripts/demo.py --method shooting` on a display.
Run `scripts/evaluate.py --comparison results/comparison.csv` with the project Python
for the final pilot. Verify 30 unique method/configuration/seed records and summarize
score, win rate, length, latency and transition counts. No ranking is required.
