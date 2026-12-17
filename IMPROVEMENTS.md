# Training an improved Pacman diffusion policy (v2)

V1 code, checkpoint, and original benchmark remain in `nomad.py` and
`artifacts/nomad/`. All experiments here stay in the separate `NoMaD-Pacman`
checkout, not the original `WAMs-for-games` directory.

## Why v1 needed more than additional epochs

V1's demonstrations contain only 304 Stop actions among 12,166 first-action
labels (2.5%), but closed-loop seed 20000 selected Stop 22 times in 32 actions.
An unmasked sample of 256 held-out demonstration windows gave approximately
39.8% next-action agreement before legal projection. This diagnostic uses a
fixed subset and four samples, not a standalone accuracy benchmark. A legal
projection of an uncertain displacement can pick Stop; coarse rasterization and
missing visit memory also make the teacher's behavior harder to imitate.

## What v2 changes

`src/pacman_wam/nomad_v2.py` implements a **Pacman-specific NoMaD-inspired policy**,
not an exact reproduction of the robot model:

- Two frames of structured action descriptors: candidate legality, food and
  capsule occupancy, shortest-path distances, ghost proximity, exact scared
  timers, previous cell visit counts, and goal distance/progress. Shortest-path
  features use the current static maze, never future ghost draws.
- All five actions have equidistant +/-1 one-hot codes. Stop remains legal and
  trainable, but no longer sits at the center of a 2D displacement mixture.
- A learned MLP conditions a **20-step cosine Gaussian DDPM** over eight future
  action codes. It predicts x0 through categorical probabilities instead of
  predicting epsilon. Cross-entropy supervision for denoised codes and a learned
  next-action prior provide a strong discrete-control learning signal.
- Random goal masking (50%) removes explicit goal distance and progress. The
  policy still sees food/capsule features; masked mode is not blind exploration.
- EMA weights and episode-disjoint validation; the best validation-loss
  checkpoint is selected without examining final test outcomes.
- Candidate logits are masked for legality. Inference averages final diffusion
  codes over eight samples and chooses the best legal first action. No Stop ban,
  teacher override, WAM rollout, or search is used at inference.

These handcrafted features and auxiliary supervision are significant changes.
Any improvement cannot be attributed to diffusion alone. A `v2_prior` ablation
runs the learned marginal next-action head without diffusion to test whether
iterative denoising adds value. This is explicitly labelled separately.

## Data and DAgger

Initial collection uses 400 teacher episodes, seeds 1000–1399, each capped at 500
steps. The teacher is the same local ghost-avoidance/food-seeking heuristic from
v1; it is not an optimal expert and cannot teach strategies it does not know.
The first 80% of each data source's episodes train; the last 20% validate. Windows
never cross episode boundaries. Pure expert rollouts provide eight-step action
chunks, excluding padded timesteps from the loss.

Optional DAgger collection runs a mixture of learner and teacher actions, labels
**every visited state with the expert's action**, and aggregates those states
with the original dataset. Future actions in a learner-driven rollout are not
counterfactual expert trajectories: therefore DAgger sources supervise **only
the first action**. Random exploration, if enabled, is handled the same way.

## Reproduce the initial model

From `NoMaD-Pacman`, using the existing CPU PyTorch/NumPy environment:

```bash
PYTHONPATH=src python3 scripts/improve_nomad.py collect \
  --episodes 400 --max-steps 500 --seed 1000
PYTHONPATH=src python3 scripts/improve_nomad.py train \
  --epochs 60 --seed 1000

# Development/validation gameplay seeds, not final test seeds
PYTHONPATH=src python3 scripts/improve_nomad.py evaluate \
  --episodes 20 --eval-seed 5000 --max-steps 500 \
  --controllers v2 v2_prior teacher \
  --results artifacts/nomad_v2/validation_initial.json
```

## Collect recovery states and fine-tune

```bash
PYTHONPATH=src python3 scripts/improve_nomad.py collect \
  --behavior artifacts/nomad_v2/policy.pt --teacher-mix 0.2 \
  --episodes 120 --seed 6000 --max-steps 500 \
  --data artifacts/nomad_v2/dagger1.pt
PYTHONPATH=src python3 scripts/improve_nomad.py train \
  --extra-data artifacts/nomad_v2/dagger1.pt \
  --initialize artifacts/nomad_v2/policy.pt \
  --checkpoint artifacts/nomad_v2/dagger_policy.pt \
  --learning-rate 0.0003 --epochs 40 --seed 1001
```

This is supervised imitation/DAgger, not reward-trained reinforcement learning.

## Play and test

```bash
PYTHONPATH=src python3 scripts/play_nomad.py \
  --checkpoint artifacts/nomad_v2/policy.pt --seed 20000 --render --delay 0.15
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

The player automatically detects v1/v2 from the checkpoint. Both formats are
supported. The old checkpoint is not overwritten. GPU is not required.

## Resume interrupted training

Each epoch saves an EMA-selected `policy.pt`, a full resumable `policy.last.pt`,
and `policy.training.json`. A resume run must repeat the original data/config and
epoch budget, for example:

```bash
PYTHONPATH=src python3 scripts/improve_nomad.py train \
  --epochs 60 --seed 1000 --resume artifacts/nomad_v2/policy.last.pt
```

The resume snapshot includes optimizer, scheduler, raw and EMA weights, RNG
states, epoch, and logs. The current trainer also fingerprints data contents and
checks batch size, seed, learning rate, thread count, and PyTorch version before
resuming; changed inputs are rejected instead of silently altering the run.
Overlapping collection-seed ranges across data sources are rejected to prevent
cross-source train/validation leakage. The local full snapshots from this
completed experiment were annotated with verified configuration fingerprints;
no inference checkpoint weights or benchmark outcomes were changed.

Training for a new epoch budget is a fine-tuning run via `--initialize`, not
`--resume`. Data archives and full resumable snapshots are excluded from Git;
selected policy checkpoints and reports remain pushable.

## Freeze the selected checkpoint and run a fresh test

After evaluating both candidates on development seeds 5000–5019:

```bash
PYTHONPATH=src python3 scripts/improve_nomad.py evaluate \
  --checkpoint artifacts/nomad_v2/dagger_policy.pt \
  --episodes 20 --eval-seed 5000 --max-steps 500 \
  --controllers v2 v2_prior teacher \
  --results artifacts/nomad_v2/validation_dagger.json
python3 scripts/select_nomad_v2.py \
  artifacts/nomad_v2/validation_initial.json \
  artifacts/nomad_v2/validation_dagger.json
PYTHONPATH=src python3 scripts/improve_nomad.py evaluate \
  --checkpoint artifacts/nomad_v2/best.pt \
  --episodes 30 --eval-seed 30000 --max-steps 500 \
  --controllers v2 v2_prior v2_masked v1 wam teacher \
  --results artifacts/nomad_v2/results.json
python3 scripts/report_nomad_v2.py
```

The selector accepts only the designated development seeds, checks checkpoint
fingerprints, and chooses the higher mean game return. It refuses to overwrite
an existing selection; use new output paths for a new experiment. The final
report checks that the tested checkpoint matches the frozen selection.

Once `best.pt` exists, `scripts/play_nomad.py` uses it by default, so the original
play command runs the improved selected model. Its JSON output includes the
checkpoint path and version. To replay v1 explicitly, use
`--checkpoint artifacts/nomad/policy.pt`.

## Evaluation discipline

Use seeds 5000–5019 for development gameplay. Once a model is selected, evaluate
on fresh seeds 30000–30029 without further tuning against them. Compare v1,
v2, v2's learned prior, WAM planning, and the teacher, all in the original
Berkeley simulator. Record game return, food eaten, wins/deaths, Stop fraction,
and CPU action latency. Use paired-seed bootstrap intervals, and distinguish
one trained run from evidence across multiple training seeds.

More training is not guaranteed to beat WAM or win games. The teacher, observable
features, and training distribution limit performance. Report negative results
and any diffusion-versus-prior ablation honestly.
