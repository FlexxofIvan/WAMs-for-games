# Hybrid technical handoff

## Scope and interfaces

Work is confined to hybrid_planning/ on feature/hybrid-planning, except the
minimal shared sampling integration already performed. Sampling c12eea5 and
PPO c229954 are merged. Standalone sampling and PPO implementations remain.
`src/pacman_hybrid/ppo.py` loads the checkpoint and exposes batched policy and
native-unit value callbacks. `evaluation.py` injects them into the shared
sampling evaluator through its planner factory and independent Berkeley seed.
One rollout engine remains in pacman_sampling. H=2 auxiliary predictions do
not provide an autoregressive action sequence.

## Layout and environment

The structure follows sampling/, with src/, scripts/, tests/, docs/ and
results/. `pyproject.toml` and uv.lock install both local packages as editable
dependencies in the existing sampling/.venv. Use the README setup command.
Checkpoints moved to checkpoints/ and completed output directories to results/.
Recorded artifact contents and historical command/provenance strings are kept
unchanged. Old path references in scientific notes map to the same paths under
results/. Earlier standalone Python entry points are now in scripts/.
The pre-refactor H15 process was interrupted at the user's request after six
complete episodes (seeds0–5). Partial records, run.log and pause status are in
results/shooting-h15-study/. No process remains running.

## Scientific conventions

Primary selection uses mean fraction of ordinary food pellets collected in
Berkeley originalClassic, excluding capsules. All games begin with229 pellets.
The turn limit is1000. Native score, wins and inference costs remain secondary.
WAM is used exclusively for planning. Seeds0–9 are reused development seeds,
with planning offset100000. One CPU thread is used. Intervals use10000 paired
bootstrap draws with seed42 and no multiple-comparison correction.

The user supplied all four PPO assets. H=2 metadata and SHA-256 are in
checkpoint.json. Encoding has11 planes, upscale3 and two auxiliary offsets.
Gamma=.99 and reward_scale=.01. Critic values divide by reward_scale. Native
reward/critic and exploration/zero remain separate objectives. Exploration
uses current sampling coefficients, including inactivity=300. No weights have
been retrained or calibrated.

## Measurements and limitations

See the existing sampling/docs/scientific_content.md for provisional findings.
Food-sweep PPO mean was191.1 pellets, original Shooting185.0. H10B128R4
Shooting collected192.5, versus185.4 at B256. B128's paired PPO food difference
+1.4 [−8.1,10.1] is uncertain and costs221ms/decision versus.92ms for PPO.
All completed pilot episodes lost. There is no established held-out advantage.
H15B128R4 is paused with seeds6–9 outstanding. Its partial records must be
preserved if the run is resumed.
Diagnostics at30 PPO-visited states found14 MC overrides,11 with actor
confidence above.9. Independent finite WAM returns gave mixed support. These
references omit future tails and do not establish calibration or causality.

## Refactor validation

The package keeps evaluation formulas, seeds and planner parameters unchanged.
Tests cover release inference, native scaling, terminal/truncation semantics,
legal actions, immutability, budget counts, food logging and paired summaries.
Saved score/food summaries are compared directly with their recomputation.
Study integration checks preserve completed records and reject overwrites.
The release test reproduces published Berkeley seed1000 (2804 points,296 turns).
The GIF demo uses the PPO branch renderer, and its short headless smoke passes.

## Paused handoff

User requested pausing work. The directory refactor is in place and the locked
shared environment setup succeeded. Twenty-five tests passed, including the
original sampling tests, release inference, saved-summary equality and study
output preservation. A short demo passed after relocation. Hashes verified
104 historical artifact files unchanged after moving them. Final checks passed with25 tests. The relocated CLI food summary and
seed0 diagnostic reproduce the saved results. Checkpoints, raw episodes, logs
and demo artifacts stay local, while source and small summaries are versioned. The standalone H15 experiment needs seeds6–9 in a new
output directory, then combination with the six preserved episode records.
Do not rerun a study into an existing result directory or overwrite its data.
