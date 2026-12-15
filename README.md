# Pacman Navigation: Diffusion Policies vs WAM Planning

Train, play, and evaluate a **NoMaD-inspired diffusion policy** in the original
Berkeley Pacman simulator, alongside the repository's pretrained World Action
Model (WAM).

**Branch:** [`nomad-pacman`](https://github.com/FlexxofIvan/WAMs-for-games/tree/nomad-pacman)

The selected v2 policy is included. **No training or dataset download is needed
to play.** On 30 held-out seeds, v2 achieved mean score **+1,020.10**, compared
with **−416.33** for the first diffusion adaptation and **+164.37** for the
specified WAM planner. It won **1 of 30 games**, so it is substantially improved,
not a solved Pacman agent.

> **Scope:** this is a Pacman-specific adaptation of NoMaD's goal-masked diffusion
> idea, not the original robot architecture or pretrained robot checkpoint. V2
> uses engineered observable state features and learned MLP conditioning. Its
> improvement cannot be attributed to diffusion alone: the learned-head-only
> ablation was statistically comparable.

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

### Watch the selected v2 model

```bash
PYTHONPATH=src python3 scripts/play_nomad.py \
  --seed 20000 --render --delay 0.15
```

The player defaults to `artifacts/nomad_v2/best.pt` when that file exists; if it
is absent, it falls back to v1. **Check `checkpoint` and `policy_format` in the
printed JSON to see which model ran.** To require v2 explicitly:

```bash
PYTHONPATH=src python3 scripts/play_nomad.py \
  --checkpoint artifacts/nomad_v2/best.pt --seed 20000 --render
```

The window closes when the game ends. Increase `--delay` to slow the animation.

### Run headlessly and save a trace

```bash
PYTHONPATH=src python3 scripts/play_nomad.py \
  --checkpoint artifacts/nomad_v2/best.pt --seed 20000 \
  --trace artifacts/nomad_v2/my_episode.json
```

For the included checkpoint, seed `20000` produces:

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
# Same v2 weights, explicit goal features masked
PYTHONPATH=src python3 scripts/play_nomad.py \
  --checkpoint artifacts/nomad_v2/best.pt --seed 20000 --masked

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

**Recorded result: 21 tests passed.** Tests cover:

- Maze distances, observation features, and legal-action masks.
- Goal masking, finite losses/gradients, DDPM coefficients and reproducible sampling.
- Distinct action codes, including Stop, without banning it.
- WAM planning leaving the real simulator state and its private RNG unchanged.
- V2 inference not calling the demonstration teacher.
- Bit-exact interrupted/resumed training under identical settings.
- Rejection of changed training data/batch sizes and overlapping collection seeds.
- Development-only model selection, fingerprint checks, and protection against
  overwriting a frozen selection.

Tests do not retrain the full model or run the 180-episode benchmark; they include
small synthetic training checks. Passing tests does not imply that Pacman always
wins.

## 4. Reproduce the gameplay benchmark

The included results are in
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

### Protocol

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
| `src/pacman_wam/nomad_v2.py` | V2 features, diffusion model, controller, checkpoint loading |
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
| Player prints `policy_format: v1` | Require `--checkpoint artifacts/nomad_v2/best.pt` and check that it exists. |
| Missing `expert.pt` or `dagger1.pt` | Datasets are intentionally not committed; collect them before training. |
| Missing `policy.last.pt` | Full resume snapshots are local; use `--initialize` to fine-tune a published inference checkpoint. |
| Resume configuration mismatch | Repeat the original training settings and exact data files; use `--initialize` for a changed run. |
| Overlapping collection seeds | Use distinct seed ranges for original and recovery datasets. |
| Selector refuses to overwrite | Preserve the frozen experiment; supply new `--checkpoint` and `--selection` paths. |

## 10. Limitations and references

- One layout, one training pipeline, and a heuristic teacher. These results do
  not establish generalization to unseen layouts or robustness across training
  seeds. Bootstrap intervals reflect evaluation-seed variation only.
- V2 still died in 29/30 final games. The teacher and learned head remain useful,
  much faster controls; diffusion's extra cost was not shown to improve their
  gameplay reliably.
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
