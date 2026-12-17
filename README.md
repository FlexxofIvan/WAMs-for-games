# Pacman Navigation: Diffusion Policies vs WAM Planning

Train, play, and evaluate a **NoMaD-inspired diffusion policy** in the original
Berkeley Pacman simulator, alongside the repository's pretrained World Action
Model (WAM).

**Branch:** [`nomad-pacman`](https://github.com/FlexxofIvan/WAMs-for-games/tree/nomad-pacman)

The selected **risk-aware v3 policy is included and is now the player default**.
**No training or dataset download is needed to play.** On 30 fresh held-out
seeds, it achieved mean score **+2,170.20**, versus **+1,064.47** for the preserved
v2 checkpoint on those same seeds: **+103.9%**, with **5/30 wins** versus 0/30.
The requested 2,000 sample-mean target was reached, but the agent still died in
25/30 games; this is not a solved Pacman agent or a guarantee of future scores.

The earlier v2 benchmark scored **+1,020.10** versus **−416.33** for v1 and
**+164.37** for the specified WAM planner on a *different* test range. Both
experiments are preserved below; their seed ranges must not be mixed.

> **Scope:** this is a Pacman-specific adaptation of NoMaD's goal-masked diffusion
> idea, not the original robot architecture or pretrained robot checkpoint.
> V3 combines more demonstrations/training with a stronger teacher and engineered
> risk-weighted graph features, including static graph search during inference.
> No teacher action query, WAM rollout, or forward game simulation is used by the
> learned controller. Neither experiment establishes a diffusion-specific advantage
> over its learned-prior-only ablation.

## Contents

- [1. Setup](#1-setup)
- [2. Play with the trained policy](#2-play-with-the-trained-policy)
- [3. Run the tests](#3-run-the-tests)
- [4. Reproduce the gameplay benchmark](#4-reproduce-the-gameplay-benchmark)
- [5. Measured results and all aggregate metrics](#5-measured-results-and-all-aggregate-metrics)
- [6. Train and improve a policy](#6-train-and-improve-a-policy)
- [7. Model and baseline definitions](#7-model-and-baseline-definitions)
- [8. Artifacts and repository layout](#8-artifacts-and-repository-layout)
- [9. Troubleshooting](#9-troubleshooting)
- [10. Limitations and references](#10-limitations-and-references)

## 1. Setup

### Clone this branch

```bash
git clone --branch nomad-pacman --single-branch \
  https://github.com/FlexxofIvan/WAMs-for-games.git
cd WAMs-for-games
```

If you already have this branch locally, use its repository root; do not clone
again. All commands below assume that working directory.

### Install the minimal environment

Use **Python 3.10, 3.11, or 3.12**. The recorded experiment used Python 3.10.12,
NumPy 1.26.4, and PyTorch 2.9.1+cu128, with all inference/training on **CPU**.
The CPU-only PyTorch build below avoids downloading unnecessary CUDA libraries.

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install -r requirements-nomad.txt

# Verify the environment and source imports
PYTHONPATH=src python3 -c \
  'import numpy, torch, pacman_wam; print("NumPy:", numpy.__version__, "PyTorch:", torch.__version__)'
```

An existing environment containing those dependencies can be used instead.
Only NumPy, PyTorch, and the Python standard library are required for the
NoMaD play/training/test scripts. Lightning, Hydra, Matplotlib, GPUs, external
model downloads, and an API account are **not** required.

**Why `PYTHONPATH=src`?** The original WAM `pyproject.toml` and lock file are
preserved, including their different minimum Python/dependency versions. For
this experiment, use the tested requirements above and run from source; do not
use `pip install -e .` or `uv sync` as a substitute for these instructions.
The CPU-only wheel is the recommended installation route; the recorded numeric
latencies came from the installed CUDA-enabled wheel running on CPU.

### Optional graphical display

Tkinter and an active desktop display are needed only for `--render`. On
Debian/Ubuntu, the usual system packages are:

```bash
sudo apt-get install python3-venv python3-tk
```

The benchmark and tests run headlessly without Tkinter. The graphical path is
provided but was not exercised in the headless experiment environment.

## 2. Play with the trained policy

### Watch the selected risk-aware v3 model

```bash
PYTHONPATH=src python3 scripts/play_nomad.py \
  --seed 20000 --render --delay 0.15
```

The player prefers `artifacts/nomad_v3/best.pt`, then falls back to
`artifacts/nomad_v2/best.pt`, then v1 if the newer checkpoints are absent.
**Check `checkpoint` in the printed JSON to see which model ran.** V3 retains
the `nomad-pacman-v2` checkpoint format, so its output still says
`policy_format: v2`; the path and 36-feature configuration distinguish it.
To require the new model explicitly:

```bash
PYTHONPATH=src python3 scripts/play_nomad.py \
  --checkpoint artifacts/nomad_v3/best.pt --seed 20000 --render
```

The window closes when the game ends. Increase `--delay` to slow the animation.

### Run headlessly and save a trace

```bash
PYTHONPATH=src python3 scripts/play_nomad.py \
  --checkpoint artifacts/nomad_v3/best.pt --seed 20000 \
  --trace artifacts/nomad_v3/my_episode.json
```

For comparison, the **preserved old v2 checkpoint**
(`--checkpoint artifacts/nomad_v2/best.pt`) on seed `20000` produces the
historical example below. This is **not a v3 replay result**:

```json
{
  "seed": 20000,
  "policy_format": "v2",
  "stop_actions": 2,
  "steps": 303,
  "score": 1457.0,
  "food_remaining": 23,
  "win": false,
  "death": true,
  "truncated": false
}
```

The actual output also includes `masked` and `checkpoint`. This example improves
on v1's **−432 score, 32 actions, 22 Stops, and 219 food pellets remaining**, but
still ends in death. The initial map contains 229 food pellets.

### Other modes

```bash
# New v3 weights, explicit goal features masked (not a published v3 benchmark)
PYTHONPATH=src python3 scripts/play_nomad.py \
  --checkpoint artifacts/nomad_v3/best.pt --seed 20000 --masked

# Preserved old v2 checkpoint
PYTHONPATH=src python3 scripts/play_nomad.py \
  --checkpoint artifacts/nomad_v2/best.pt --seed 20000

# Original v1 checkpoint, preserved for comparison
PYTHONPATH=src python3 scripts/play_nomad.py \
  --checkpoint artifacts/nomad/policy.pt --seed 20000

# List all player options
PYTHONPATH=src python3 scripts/play_nomad.py --help
```

Useful options: `--max-steps` (default 500), `--samples` (8), `--threads` (2),
`--render`, `--delay`, `--masked`, and `--trace`.

## 3. Run the tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

**Recorded result: 26 tests passed.** Tests cover:

- Maze distances, observation features, and legal-action masks.
- Goal masking, finite losses/gradients, DDPM coefficients and reproducible sampling.
- Distinct action codes, including Stop, without banning it.
- WAM planning leaving the real simulator state and its private RNG unchanged.
- V2/v3 inference not calling the demonstration teacher.
- Risk-aware feature shape/history, finite 36-feature gradients, and teacher
  legality/determinism without mutating observations.
- Bit-exact interrupted/resumed training under identical settings.
- Rejection of changed training data/batch sizes and overlapping collection seeds.
- Development-only model selection, fingerprint checks, and protection against
  overwriting a frozen selection.

Tests do not retrain the full model or run the 180-episode benchmark; they include
small synthetic training checks. Passing tests does not imply that Pacman always
wins.

## 4. Reproduce the gameplay benchmark

### Current v3 benchmark: fresh paired comparison

The new policy and its prior-only ablation are recorded in
[`artifacts/nomad_v3/results.json`](artifacts/nomad_v3/results.json), with the
old v2 rerun on the same seeds in
[`baseline_fresh.json`](artifacts/nomad_v3/baseline_fresh.json).
To reproduce all **90 episodes** without overwriting published results:

```bash
PYTHONPATH=src python3 scripts/improve_nomad.py evaluate \
  --checkpoint artifacts/nomad_v3/best.pt \
  --episodes 30 --eval-seed 40000 --max-steps 500 --samples 8 --threads 2 \
  --controllers v2 v2_prior --results artifacts/nomad_v3/results_rerun.json
PYTHONPATH=src python3 scripts/improve_nomad.py evaluate \
  --checkpoint artifacts/nomad_v2/best.pt \
  --episodes 30 --eval-seed 40000 --max-steps 500 --samples 8 --threads 2 \
  --controllers v2 --results artifacts/nomad_v3/baseline_fresh_rerun.json
```

`--controllers v2` names the shared diffusion-controller implementation, not
the experiment generation; the checkpoint selects old v2 or new risk-aware v3.
Likewise, result metadata retains the shared `protocol: v2-improvement` label.
The metadata field `teacher: original` is the unused teacher-baseline option in
these evaluations, **not** the new model's training teacher (which is `routed`).
No teacher controller was evaluated in this fresh test.

The recorded v3 diffusion/prior evaluation took **169.26 seconds** and the old
v2 comparison **81.37 seconds**, totaling **250.63 seconds** on this workstation.
These timings are not guaranteed on another machine. Use new development and
fresh test ranges for future model changes; replaying these published test seeds
is reproduction, not a new held-out experiment.

### Archived v2 benchmark: WAM and v1 comparison

The original results are in
[`artifacts/nomad_v2/results.json`](artifacts/nomad_v2/results.json). To rerun the
same protocol **without overwriting those results**:

```bash
PYTHONPATH=src python3 scripts/improve_nomad.py evaluate \
  --checkpoint artifacts/nomad_v2/best.pt \
  --episodes 30 --eval-seed 30000 --max-steps 500 \
  --samples 8 --particles 40 --wam-horizon 8 --threads 2 \
  --controllers v2 v2_prior v2_masked v1 wam teacher \
  --results artifacts/nomad_v2/results_rerun.json
```

This runs **180 episodes**: 30 seeds for each of six controllers. The recorded
benchmark took approximately **566 seconds** on an Intel Core i7-8550U. Actual
runtime and latency depend on the machine and concurrent workload.

For a quick smoke test, rather than a statistically meaningful comparison:

```bash
PYTHONPATH=src python3 scripts/improve_nomad.py evaluate \
  --checkpoint artifacts/nomad_v2/best.pt \
  --episodes 2 --eval-seed 31000 --max-steps 100 \
  --controllers v2 v1 wam \
  --results artifacts/nomad_v2/smoke_results.json
```

To regenerate the published Markdown report from its recorded results:

```bash
python3 scripts/report_nomad_v2.py
```

The report generator checks the frozen checkpoint fingerprint and refuses to
report an incomplete experiment. For a complete rerun, use `--results` and
`--output` to write a separate report.

## 5. Measured results and all aggregate metrics

### Current v3: fresh-test protocol and interpretation

- **Environment:** unchanged Berkeley `originalClassic`, four directional ghosts,
  229 initial food pellets, original reward, **500-action cap**.
- **Fresh test:** **40000–40029**, 30 episodes for each of the three controllers
  below. Candidate weights and selection were frozen before examining outcomes.
- **Development:** **5000–5019**, 20 episodes per candidate; not final-test seeds.
- **Training:** demonstration seeds **100000–100799**, disjoint from both ranges.
- **Inference:** CPU, two PyTorch threads, eight samples, 20 diffusion steps,
  eight-action horizon. The prior-only ablation skips denoising.
- **Software:** recorded PyTorch 2.9.1+cu128, running on CPU, not GPU.
- Same seeds pair initial conditions and private ghost RNG streams, not identical
  ghost trajectories after different player actions. Controller RNG is separate.

**The new model achieved a 2170.20 sample mean, exceeding the 2000 target.**
Its fair paired baseline is **1064.47**, not the historical 1020.10, which used
seeds 30000–30029. This is **+1105.73 points (+103.9%)** on the same fresh seeds.
No WAM, v1, goal-masked v3, or teacher controller was rerun on this new test range;
do not treat the archived WAM/v1 values below as matched v3 comparisons.

### Current v3: all fresh-test gameplay aggregates

Standard deviation is the sample standard deviation across episode returns,
not a confidence interval. Food, length and Stop fraction are episode means;
Stop fraction is not pooled over actions. A cap is a truncation, not a win.

| Metric | New v3 diffusion | New v3 prior only | Preserved old v2 diffusion |
|---|---:|---:|---:|
| Episodes | 30 | 30 | 30 |
| Mean return | **2170.20** | 2022.47 | 1064.47 |
| Median return | 2307.50 | 2234.00 | 1035.50 |
| Return std. dev. | 1362.11 | 1244.36 | 614.22 |
| Wins | **5 (16.7%)** | 2 (6.7%) | 0 (0.0%) |
| Deaths | 25 (83.3%) | 28 (93.3%) | 30 (100.0%) |
| Action-cap truncations | 0 | 0 | 0 |
| Mean food eaten | **70.47%** | 67.51% | 63.64% |
| Mean episode actions | 273.47 | 260.20 | 219.53 |
| Mean Stop fraction | 0.00% | 0.00% | 1.42% |
| Mean action time | 13.24 ms | 4.39 ms | 10.74 ms |
| p95 action time | 16.00 ms | 5.48 ms | 11.59 ms |

Action latency includes feature preprocessing and action selection, but excludes
simulator stepping and controller construction. Mean/p95 use pooled action
timings, including cold first actions. They are shared-workstation measurements,
not isolated microbenchmarks. Zero observed Stops does not mean Stop is banned.
Scores reward food, edible-ghost captures and wins; a score increase is not
purely a food-collection improvement.

### Current v3: paired comparisons and diffusion ablation

Differences are **new diffusion minus reference**, paired by seed. Intervals use
10,000 paired-seed bootstrap resamples, RNG seed 2026, percentile 95% bounds.

| Reference | Mean difference | 95% bootstrap interval | Higher / tied / lower seeds |
|---|---:|---:|---:|
| Preserved old v2 diffusion | **+1105.73** | **[+611.48, +1598.34]** | 24 / 0 / 6 |
| New learned prior, no diffusion | +147.73 | [−157.43, +502.55] | 9 / 13 / 8 |

The interval supports improvement over the old checkpoint in this experiment.
It **does not establish a diffusion-specific benefit** over the new learned
prior: that interval includes zero. The observed 2170.20 is not a guarantee that
the true or future mean exceeds 2000. Survival remains limited (25/30 deaths),
returns vary substantially, and bootstrap intervals cover evaluation-seed
variation, not variation across independent training runs or maps.

### Current v3: all development gameplay aggregates

These are **development** outcomes, not additional held-out evidence. The old
v2 development mean was **1089.15**; the new mean **1598.50** is **46.8% higher**.
Teacher experiments on the same development range scored 1519.05 (initial local
chase), 1549.85 (stronger chase), and 1758.30 (risk-weighted routing); each had
0 wins and 20 deaths. Routing was retained for demonstration collection.
Teacher scores are not learned-policy scores.

| Metric | New v3 diffusion | New v3 prior only |
|---|---:|---:|
| Episodes | 20 | 20 |
| Mean return | 1598.50 | 1587.10 |
| Median return | 1508.00 | 1359.50 |
| Return std. dev. | 1458.70 | 1371.83 |
| Wins / deaths / caps | 2 / 18 / 0 | 1 / 19 / 0 |
| Mean food eaten | 55.28% | 56.07% |
| Mean episode actions | 222.50 | 216.90 |
| Mean Stop fraction | 0.00% | 0.00% |
| Mean action time | 13.45 ms | 4.49 ms |
| p95 action time | 15.13 ms | 5.70 ms |

Development diffusion-minus-prior difference: **+11.40**, 95% bootstrap interval
**[−337.97, +347.55]**, higher/tied/lower **5 / 8 / 7**. The 40-episode development
evaluation took **94.00 seconds**. The larger fresh-test mean must not be used
to retroactively tune the model or choose another controller.

### Current v3: training, validation, and selection metrics

| Metric | New risk-aware v3 |
|---|---:|
| Demonstration episodes / action cap | 800 / 500 |
| Demonstration seed range | 100000–100799 |
| Total labelled states / windows | 208,700 |
| Training / validation episodes | 640 / 160 |
| Training / validation windows | 166,208 / 42,492 |
| Mean demonstration return (collection, not held-out) | 1985.95 |
| Collection wall time | 2146.51 s (35.78 min) |
| Network parameters | 257,289 |
| Features per candidate action / context frames | 36 / 2 |
| Model width / action horizon / diffusion steps | 128 / 8 / 20 |
| Epochs completed / selected epoch | 100 / 98 |
| Training seed | 2026 |
| Batch size / initial learning rate | 256 / 0.001 |
| Training wall time | 797.39 s (13.29 min) |
| Selected-epoch training loss | 0.153593 |
| Best EMA validation objective | 0.193653 |
| Selected-epoch learned-prior validation accuracy | 99.3058% |
| Selected-epoch validation prior Stop fraction | 0.00% |
| Final-epoch training / validation loss | 0.154724 / 0.193681 |
| Final-epoch prior validation accuracy / Stop fraction | 99.3081% / 0.00% |

Training is **supervised imitation**, not reward-trained reinforcement learning.
It starts from scratch on the new demonstrations; no DAgger round or old v2
initialization was used. Complete episodes determine the 80/20 split, chunks
never cross episode boundaries, and padded future actions are excluded from loss.
AdamW, cosine learning-rate decay, gradient clipping and EMA are retained.
The checkpoint uses the **lowest EMA offline-validation loss**, not the last
epoch. Offline prior-action agreement is not full-controller gameplay accuracy;
losses from different teachers/features/datasets are not a controlled comparison.

The epoch-98 candidate improved on old v2 in development gameplay and was copied
to `artifacts/nomad_v3/best.pt` **before** fresh test evaluation. The committed
[selection record](artifacts/nomad_v3/selection.json) records the criterion and
fingerprint; SHA-256:

```text
5bfadee6db627880ae44e48f4038b48bf6d5620fdb3a0cc6954b46ccaeed9e70
```

All 100 epochs are in [the training log](artifacts/nomad_v3/policy.training.json).
All per-episode scores, actions and timings are in the linked result JSON files.
See [the v3 report](reports/nomad_v3_results.md) and
[improvement notes](IMPROVEMENTS_V3.md) for interpretation and design details.

### Archived v2 benchmark (seeds 30000–30029)

The remaining tables in this section describe the **previous experiment**, not
the new default policy. They are retained for the matched WAM/v1 comparison.

### Archived v2 protocol

- **Environment:** original Berkeley Pacman, `originalClassic`, four directional
  ghosts, 229 initial food pellets, 500-action cap.
- **Test:** seeds **30000–30029**, 30 episodes per controller; not used for training
  or selecting checkpoints.
- **Development gameplay:** seeds **5000–5019**; used to choose between initial
  v2 and recovery-fine-tuned v2.
- **Inference:** CPU, two PyTorch threads. Same eight-trajectory sampling count
  for diffusion variants. WAM uses 40 rollout particles and an eight-step horizon.
- **Hardware/software:** Intel Core i7-8550U, Linux, Python 3.10.12,
  NumPy 1.26.4, PyTorch 2.9.1+cu128 running on CPU.
- Same seeds do not imply identical ghost trajectories once controllers take
  different paths. Controller RNG does not consume Berkeley's private ghost RNG.

### Score distribution

Higher scores are better. Standard deviation is the sample standard deviation
across the 30 episode returns; it is **not** a confidence interval.

| Controller | Mean score | Median score | Score std. dev. |
|---|---:|---:|---:|
| **V2 diffusion, goal visible** | **1020.10** | 840.00 | 716.96 |
| V2 learned head only, no diffusion | 966.33 | 905.00 | 675.88 |
| V2 diffusion, goal masked | 1071.80 | 1001.00 | 729.67 |
| V1 diffusion | −416.33 | −418.00 | 45.48 |
| WAM + specified planner | 164.37 | 111.50 | 516.49 |
| Heuristic demonstration teacher | 1082.97 | 904.50 | 791.87 |

### Outcomes and behavior

Food eaten, episode length, and Stop fraction are **means across episodes**.
The Stop percentage is the mean of each episode's Stop fraction, not the fraction
of all pooled actions. A cap means truncation at the step limit, not a win.

| Controller | Wins | Deaths | Caps | Food eaten | Mean actions | Mean Stop |
|---|---:|---:|---:|---:|---:|---:|
| **V2 diffusion, goal visible** | **1** | 29 | 0 | **59.69%** | 206.90 | **1.14%** |
| V2 learned head only | 1 | 29 | 0 | 59.61% | 198.67 | 1.08% |
| V2 diffusion, goal masked | 1 | 29 | 0 | 61.28% | 211.53 | 1.29% |
| V1 diffusion | 0 | 30 | 0 | 5.52% | 42.67 | 67.40% |
| WAM + specified planner | 0 | 30 | 0 | 23.73% | 125.63 | 26.26% |
| Heuristic demonstration teacher | 2 | 28 | 0 | 61.85% | 213.37 | 1.43% |

### Action-selection latency

Lower is better. Mean/p95 are computed over pooled per-action timings. They
include preprocessing, feature/goal computation and action selection, but exclude
the real simulator's step and controller construction. The rerun protocol
includes cold first-action timing. These are shared-workstation measurements,
not isolated microbenchmarks or the original WAM's batched GPU transition speed.

| Controller | Mean action time | p95 action time |
|---|---:|---:|
| V2 diffusion, goal visible | 13.65 ms | 17.30 ms |
| V2 learned head only | 2.19 ms | 3.34 ms |
| V2 diffusion, goal masked | 13.37 ms | 17.00 ms |
| V1 diffusion | 32.06 ms | 38.37 ms |
| WAM + specified planner | 71.12 ms | 104.42 ms |
| Heuristic demonstration teacher | 0.75 ms | 1.30 ms |

### Paired score differences

Difference means **v2 goal-visible score minus the reference score**, matched by
seed. Intervals use 10,000 paired bootstrap resamples, fixed resampling seed 2026,
and percentile 95% bounds. Positive values favor v2.

| Reference | Mean difference | 95% bootstrap interval | Higher / tied / lower seeds |
|---|---:|---:|---:|
| V1 diffusion | +1436.43 | [+1194.13, +1692.12] | 30 / 0 / 0 |
| WAM + specified planner | +855.73 | [+503.10, +1214.31] | 23 / 0 / 7 |
| Learned head only | +53.77 | [−222.77, +351.94] | 11 / 9 / 10 |
| Heuristic teacher | −62.87 | [−151.94, +0.80] | 1 / 22 / 7 |

**Interpretation:** v2 improves over v1 and this WAM planner in the tested
configuration. The experiment does **not** establish a benefit of diffusion over
the learned head, superiority over the teacher, or a reliable ability to clear
the maze. The slightly higher masked-policy point estimate was not used to
switch the selected test policy after seeing the test results.

### Training and selection metrics

| Metric | Initial v2 | Recovery fine-tuning candidate |
|---|---:|---:|
| Expert episodes / additional recovery episodes | 400 / 0 | 400 / 120 |
| Training windows | 66,805 | 87,231 |
| Validation windows | 18,152 | 22,492 |
| Network parameters | 256,521 | 256,521 |
| Epochs run | 60 | 40 additional |
| Best offline-validation epoch | 56 | 34 of fine-tuning |
| Batch size | 256 | 256 |
| Initial learning rate | 0.001 | 0.0003 |
| Best validation objective | 0.179457 | 0.148171 |
| Learned-head validation accuracy at selected epoch | 99.14% | 99.28% |
| Learned-head validation Stop fraction | 0.83% | 0.91% |
| Training wall time | 237.24 s | 238.47 s |
| Development gameplay mean score | 1089.15 | 1089.15 |

The datasets and validation examples differ between candidates, so their loss
values are **not** a controlled comparison. The offline accuracy above measures
the auxiliary learned head, not the full diffusion controller's gameplay.

Both candidates tied on development mean score. The deterministic tie-break kept
the first candidate, **initial v2, epoch 56**. Therefore `best.pt` does **not**
include recovery fine-tuning. Its SHA-256 is:

```text
9eeea8a2ad6173516f3e20f980e99f7505a66a7428996cf1c5dbb70ae2baff8a
```

The original v1 model has 210,035 parameters; the supplied WAM reports 2,164.
They serve different roles: action selection versus learned simulation.

For **every epoch, every episode, executed action, per-action timing, and
additional archived v1 metrics**, see the [artifact index](#8-artifacts-and-repository-layout).
The [original v1 experiment](reports/nomad_results.md) used 20 different seeds;
its means should not be mixed with the matched 30-seed tables above.

## 6. Train and improve a policy

### Current v3: reproduce collection and training safely

The published checkpoints, logs and datasets have separate paths. To avoid
replacing committed candidates or their logs, reproduce in a **new directory**:

```bash
PYTHONPATH=src python3 scripts/improve_nomad.py collect \
  --teacher routed --episodes 800 --max-steps 500 --seed 100000 \
  --data artifacts/nomad_v3_reproduction/expert.pt
PYTHONPATH=src python3 scripts/improve_nomad.py train \
  --data artifacts/nomad_v3_reproduction/expert.pt \
  --checkpoint artifacts/nomad_v3_reproduction/policy.pt \
  --epochs 100 --seed 2026 --batch-size 256 --learning-rate 0.001 --threads 2
PYTHONPATH=src python3 scripts/improve_nomad.py evaluate \
  --checkpoint artifacts/nomad_v3_reproduction/policy.pt \
  --episodes 20 --eval-seed 5000 --max-steps 500 --samples 8 --threads 2 \
  --controllers v2 v2_prior \
  --results artifacts/nomad_v3_reproduction/development.json
```

Recorded collection took **35.78 minutes** and training **13.29 minutes**;
allow approximately 50 minutes plus evaluation on comparable hardware, not just
a few minutes. Runtime depends on workload and hardware. Regenerated datasets and
full resume snapshots are local artifacts; do not add them to Git.

The collection option `--teacher routed` selects both the new teacher and its
36-feature encoder. The trainer infers input dimensions from data, and play
selects the encoder from checkpoint configuration. Do **not** initialize this
36-feature model from an old 32-feature v2 checkpoint or concatenate datasets
with different feature dimensions. Use consistent routed features for any future
DAgger run; the published v3 has no recovery-data round.

To resume an interrupted reproduction run, repeat its original training arguments
and add `--resume artifacts/nomad_v3_reproduction/policy.last.pt`. Preserve the
exact dataset, seed, thread count, batch size, learning rate, PyTorch version,
and 100-epoch budget. For a changed budget, start a new fine-tuning experiment
with a compatible 36-feature checkpoint rather than using `--resume`.

Freeze a future candidate and record its hash after development selection,
**before** fresh testing. Do not overwrite the committed selection or use its
already-observed final-test range as unseen data. The historical selector defaults
to v2 paths and its old test-range label; it is not the provenance record for v3.
For this run, use [the actual v3 selection record](artifacts/nomad_v3/selection.json).
The original exact-path commands are also in [IMPROVEMENTS_V3.md](IMPROVEMENTS_V3.md).

### Archived v2 training stages

The following reproduces the original training stages. **It writes the standard
training paths and can replace candidate checkpoints**, so preserve them first
if you want to keep the published artifacts. The selected `best.pt` is separate
and is not overwritten by these training commands. Collection and training can
take several minutes each on a CPU laptop.

### A. Collect expert demonstrations and train

```bash
PYTHONPATH=src python3 scripts/improve_nomad.py collect \
  --episodes 400 --max-steps 500 --seed 1000
PYTHONPATH=src python3 scripts/improve_nomad.py train \
  --epochs 60 --seed 1000
```

This collects **84,957 states** from seeds 1000–1399. Splitting is by complete
episodes: 320 training episodes and 80 validation episodes. No trajectory window
crosses an episode boundary. Pure teacher rollouts supervise up to eight future
actions; padded timesteps are excluded from the loss.

### B. Collect recovery states and fine-tune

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

The recorded run added **24,766 expert-labelled learner-visited states**.
This is supervised imitation/DAgger, **not reward-trained reinforcement learning**.
Recovery rollouts receive the expert's next-action label; the learner's future
mistakes are not treated as expert action chunks. Each source has its own
80/20 episode split, and overlapping collection-seed ranges are rejected.

### C. Validate, freeze, and test

Use seeds 5000–5019 for development; select by development mean gameplay score,
not final-test returns. The full commands are in
[IMPROVEMENTS.md](IMPROVEMENTS.md#freeze-the-selected-checkpoint-and-run-a-fresh-test).

`select_nomad_v2.py` refuses to overwrite the committed selection. For a new
experiment, use separate `--checkpoint` and `--selection` output paths, and fresh
held-out test seeds if previous test results have influenced further changes.
The included selection is in
[`selection.json`](artifacts/nomad_v2/selection.json).

### D. Resume or train for more epochs

After a locally started 60-epoch run is interrupted, resume with the **same data,
batch size, seed, learning rate, thread count, PyTorch version and epoch budget**:

```bash
PYTHONPATH=src python3 scripts/improve_nomad.py train \
  --epochs 60 --seed 1000 --resume artifacts/nomad_v2/policy.last.pt
```

Full `*.last.pt` snapshots contain the optimizer, scheduler, raw/EMA weights,
RNG state, logs, and data fingerprints. They are local artifacts and **not included
in Git**. Regenerate the data to train from scratch; retain the exact data files
when resuming an interrupted run.

To add epochs to an already completed/published model, use **fine-tuning**, not
resume, and write a new checkpoint:

```bash
# Requires the expert data generated in step A
PYTHONPATH=src python3 scripts/improve_nomad.py train \
  --data artifacts/nomad_v2/expert.pt \
  --initialize artifacts/nomad_v2/best.pt \
  --checkpoint artifacts/nomad_v2/extended_policy.pt \
  --epochs 100 --learning-rate 0.0003 --seed 1002
```

More epochs do not guarantee higher game scores. Keep model-selection seeds
separate from the final test, compare actual gameplay, and retain negative results.

## 7. Model and baseline definitions

### What changed from v2 to risk-aware v3?

| Component | Preserved v2 | Current v3 |
|---|---|---|
| Demonstrations | 400 local-teacher episodes | 800 risk-routing-teacher episodes |
| Training budget | 60 epochs | 100 epochs, trained from scratch |
| Features per action | 32 | 36 (original 32 plus four risk-aware descriptors) |
| Teacher | Local ghost avoidance and nearest-food navigation | Risk-weighted routing to food/capsules and timed edible-ghost pursuit |
| Additional features | None | Weighted route costs to food, capsules and edible ghosts, plus immediate threat cost |
| Network | Action/context MLPs and categorical x0 DDPM | Same architecture, expanded input layer |
| Inference | Static maze distances and learned action choice | Also computes risk-weighted static graph distances before learned action choice |
| Checkpoint / player default | `artifacts/nomad_v2/best.pt` | `artifacts/nomad_v3/best.pt` |

Risk features use only the current map, ghost positions/scared timers and visit
memory. They do not sample future ghost decisions, access future simulator RNG,
or return the teacher's action. Static graph search **does run during inference**;
this is not a search-free or end-to-end visual policy. More data, a stronger
teacher and features changed together, so their individual causal contributions
are not isolated. Both generations keep Stop legal and trainable.

The table below documents the original v1-to-v2 architecture change; v3 inherits
v2 except for its feature dimension and preprocessing.

| Component | V1 | V2 |
|---|---|---|
| Input | Eight symbolic image channels, two frames | Two frames of 32 observable descriptors for each of five candidate actions |
| Encoder | Compact CNN and Transformer | Learned action/context MLPs |
| Action representation | 2D displacement projected onto legal moves | Five distinct, equidistant ±1 action codes |
| Diffusion | Ten-step cosine DDPM, epsilon prediction | Twenty-step cosine Gaussian DDPM, categorical x0 prediction |
| Training | Noise MSE plus auxiliary distance loss | Denoising cross-entropy plus auxiliary next-action supervision |
| Horizon / inference samples | Eight actions / eight trajectories | Eight actions / eight trajectories |
| Goal masking | 50% during training | 50%, removes explicit goal distance/progress features |

V2's features include current legal moves, food/capsule occupancy, static-maze
shortest-path distances, ghost proximity, scared timers, and visit memory.
Static shortest-path computation and high-level goal selection are hand-written.
There is no teacher override, WAM rollout, or forward game simulation in v2
inference. Stop remains a valid learned action. Goal-masked mode still sees
food/capsule features; it is not blind exploration.

**WAM is a learned simulator, not a complete gameplay policy.** This branch adds
a particular planner: allocate 40 particles equally over legal first actions,
roll the supplied WAM forward eight steps, follow noisy shortest paths on later
steps, and rank first actions by mean simulated return minus terminal goal
distance. Remainder particles are excluded from scoring to keep allocations
equal. This is not a comparison against every possible WAM planner.

The teacher is a shortest-food heuristic with local ghost avoidance and a revisit
penalty. The learned-head ablation uses v2's same state encoder and marginal-action
head but skips diffusion. Goal-visible v2 and WAM share the current-observation
goal selector. Exact representations and compute budgets differ.

The original WAM code, weights, simulator API, and upstream documentation are
preserved; see [docs/WAM_BASELINE.md](docs/WAM_BASELINE.md).

## 8. Artifacts and repository layout

| Path | Contents |
|---|---|
| `src/pacman_wam/nomad_v2.py` | Shared v2/v3 diffusion model, dimension-aware controller and checkpoint loading |
| `src/pacman_wam/route_features.py` | Four additional risk-weighted route descriptors used in v3 collection and inference |
| `src/pacman_wam/routed_teacher.py` | Risk-weighted demonstration teacher, not an inference override |
| `src/pacman_wam/strong_teacher.py` | Earlier local-chase teacher candidate, retained for development provenance |
| `artifacts/nomad_v3/best.pt` | Frozen selected v3 inference checkpoint and current player default |
| `artifacts/nomad_v3/policy.pt` | Epoch-98 candidate, identical to selected weights |
| `artifacts/nomad_v3/policy.training.json` | All 100 epochs, split sizes, parameters, timing and training settings |
| `artifacts/nomad_v3/development.json` | All 40 diffusion/prior development episodes and aggregate metrics |
| `artifacts/nomad_v3/teacher_development*.json` | Three teacher-development comparisons, 20 episodes each |
| `artifacts/nomad_v3/selection.json` | Pre-test selection criterion, development score and frozen checkpoint hash |
| `artifacts/nomad_v3/results.json` | All 60 fresh-test v3 diffusion/prior episodes, actions, timings and summaries |
| `artifacts/nomad_v3/baseline_fresh.json` | All 30 old-v2 episodes on the same fresh test seeds |
| `reports/nomad_v3_results.md`, `IMPROVEMENTS_V3.md` | New results, limitations, representation and reproduction notes |
| `src/pacman_wam/nomad.py` | V1 model, controller, maze helpers and teacher |
| `scripts/play_nomad.py` | Headless/graphical play and optional episode trace |
| `scripts/improve_nomad.py` | V2 collection, training, resumption and evaluation |
| `scripts/select_nomad_v2.py` | Development-only model selection and freeze |
| `scripts/report_nomad_v2.py` | Generate the v2 Markdown report |
| `tests/` | Unit and small integration tests |
| `artifacts/nomad_v2/best.pt` | Selected v2 inference checkpoint, included in Git |
| `artifacts/nomad_v2/policy.pt` | Initial v2 candidate; identical to selected weights |
| `artifacts/nomad_v2/dagger_policy.pt` | Recovery-fine-tuned candidate |
| `artifacts/nomad_v2/*.training.json` | All epochs' training/validation metrics |
| `artifacts/nomad_v2/validation_*.json` | Development gameplay for both candidates |
| `artifacts/nomad_v2/selection.json` | Development scores, choice and checkpoint fingerprint |
| `artifacts/nomad_v2/results.json` | All 180 final episodes, actions, timings and aggregate metrics |
| `artifacts/nomad_v2/example_selected.json` | Recorded selected-policy episode for seed 20000 |
| `reports/nomad_v2_results.md` | Detailed v2 findings and interpretation |
| `reports/nomad_v2_provenance.json` | Hardware, model configuration and artifact/source hashes |
| `artifacts/nomad/`, `reports/nomad_results.md` | Archived v1 experiment, weights and metrics |
| `NOMAD.md`, `IMPROVEMENTS.md` | Detailed original adaptation and improvement notes |

**Excluded from Git:** generated demonstration datasets and full optimizer/resume
snapshots. They are not needed for play or benchmark evaluation; collect them
locally before training. Published checkpoints are small enough for ordinary Git.
Only load checkpoints from trusted sources; the scripts use
`torch.load(..., weights_only=True)`.

Experiment reports and provenance were recorded before branch publication;
any historical statements about no push refer to the experiment stage.

## 9. Troubleshooting

| Problem | What to do |
|---|---|
| `ModuleNotFoundError: pacman_wam` | Run from the repository root with `PYTHONPATH=src` as shown. |
| Missing NumPy/PyTorch | Activate the intended environment and install `requirements-nomad.txt`. |
| Dependency resolution tries newer upstream versions | Follow the source-run setup above instead of installing the preserved upstream `pyproject.toml`. |
| `No module named tkinter` | Install Tkinter for the selected Python interpreter, or omit `--render`. |
| No display / `$DISPLAY` error | Omit `--render` on servers, or run from a graphical desktop. |
| Window closes after Pacman dies | Expected behavior; slow playback with `--delay 0.3`. |
| Player loads an older model | Require `--checkpoint artifacts/nomad_v3/best.pt`; check the printed checkpoint path, not just `policy_format`. V3 intentionally retains the v2 format label. |
| Shape mismatch loading old weights or extra data | V3 uses 36 features versus old v2's 32. Use matching data/checkpoints; do not initialize a v3 run from old v2 weights. |
| Missing `expert.pt` or `dagger1.pt` | Datasets are intentionally not committed; collect them before training. |
| Missing `policy.last.pt` | Full resume snapshots are local; use `--initialize` to fine-tune a published inference checkpoint. |
| Resume configuration mismatch | Repeat the original training settings and exact data files; use `--initialize` for a changed run. |
| Overlapping collection seeds | Use distinct seed ranges for original and recovery datasets. |
| Selector refuses to overwrite | Preserve the frozen experiment; supply new `--checkpoint` and `--selection` paths. |

## 10. Limitations and references

- One layout, one training pipeline, and a heuristic teacher. These results do
  not establish generalization to unseen layouts or robustness across training
  seeds. Bootstrap intervals reflect evaluation-seed variation only.
- V3 still died in **25/30** fresh-test games (old v2: 30/30 on the same seeds;
  archived v2: 29/30 on its earlier seeds). The new prior-only ablation exceeded
  2000 too and is faster; neither experiment establishes a reliable gameplay
  advantage from iterative diffusion. A sample mean above 2000 is not a
  confidence claim that future performance must stay above that target.
- V3 changes teacher strategy, data volume, training duration and route features
  together. Its gains must not be attributed solely to extra epochs or diffusion.
- Representation, objectives, data volume, and memory all changed from v1. The
  comparison does not isolate the causal contribution of diffusion or reproduce
  the full original NoMaD architecture.
- Full-map symbolic features and hand-written shortest paths differ substantially
  from physical visual navigation. No real-robot performance claims are made.
- The WAM planning budget and rollout policy are explicit, not tuned to optimality.
  The original batched GPU simulation-throughput claims are a separate benchmark.

References:

- [NoMaD project](https://general-navigation-models.github.io/nomad/)
- [NoMaD paper](https://arxiv.org/abs/2310.07896)
- [Official navigation-model implementation](https://github.com/robodhruv/visualnav-transformer)
- [WAM upstream repository](https://github.com/FlexxofIvan/WAMs-for-games)
- [Original WAM README preserved in this branch](docs/WAM_BASELINE.md)
