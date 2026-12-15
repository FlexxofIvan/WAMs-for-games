# NoMaD-inspired diffusion policy for Pacman

This addition adapts the **method**, not the pretrained robot weights, from
[NoMaD: Goal Masked Diffusion Policies for Navigation and Exploration](https://general-navigation-models.github.io/nomad/)
([paper](https://arxiv.org/abs/2310.07896),
[official implementation](https://github.com/robodhruv/visualnav-transformer)).
The existing WAM and its bundled weights are unchanged.

This work lives in the separate sibling directory `NoMaD-Pacman`, on branch
`nomad-pacman`. The original `WAMs-for-games` directory is untouched and has a
clean Git working tree. The copied Git history and original remote are retained. The demonstration file
is ignored by Git, while the compact policy checkpoint and metrics are included
as ordinary pushable files. See the branch README for current setup and usage.

## What is implemented

`src/pacman_wam/nomad.py` implements:

- Eight symbolic image channels: walls, food, capsules, Pacman, dangerous ghosts,
  scared ghosts, and ghost heading x/y. Ghost positions are rounded to a grid
  cell; exact scared-timer magnitudes are not encoded. These are observations
  of the current game, not future simulator state.
- Two observation frames, a compact CNN, and a two-layer, four-head Transformer
  with 64-wide embeddings. A goal-cell image supplies an additional token.
- Random goal masking with probability 0.5 during training. Masked goals are
  excluded by the Transformer's key-padding mask. Inference supports both modes.
- A FiLM-conditioned temporal 1D U-Net (32/64 channels), predicting epsilon for
  eight future 2D unit displacements. Ten DDPM steps use the cosine beta schedule
  (`squaredcos_cap_v2` formulation), clipped reconstructed actions, and the
  DDPM posterior. No `diffusers` dependency is needed.
- A distance head, with visible-goal distance MSE weighted by 0.0001; noise MSE
  receives weight 0.9999. Padded future steps are excluded from the noise loss.
- EMA weights (decay 0.99). Checkpoint selection uses episode-disjoint validation
  noise/distance loss, not evaluation game scores.
- Receding-horizon execution: sample eight trajectories, project each first
  displacement to the nearest legal action, and choose the plurality action.
  There is **no WAM rollout or teacher safety override** inside this controller.

Changes from the robot model are substantial: symbolic images instead of RGB,
small CNN instead of EfficientNet-B0, reduced Transformer/U-Net widths, two
frames rather than the official context setting, and discrete movement
projection. The game supplies a complete map; this is not a claim about visual
navigation or exploration in unseen physical environments. Goal-masked play
still observes food and capsules in the map.

## Baselines and comparison meaning

The supplied package implements a **world model**, not an action-selection
algorithm. To measure gameplay, `scripts/nomad_experiment.py` supplies a defined
WAM planner:

1. Allocate particles equally over the legal first actions (including Stop).
2. Roll the supplied learned WAM forward for eight steps.
3. After the first step, follow a noisy shortest-path policy toward the selected
   goal, respecting each simulated state's legal actions.
4. Rank first actions by mean simulated game reward minus terminal goal distance.

The default budget is 40 particles. Remainder particles are simulated but
excluded from the mean, so each candidate has the same sample count. Terminal
rows are frozen using the existing environment implementation. No access to
Berkeley's future ghost draws is used.

Both goal-conditioned diffusion and WAM select a nearest-food goal, or a nearby
capsule goal when a dangerous ghost is close, from the current observation.
This is a shared hand-written high-level navigation rule. WAM retains exact
positions and timers, whereas diffusion receives the rasterized representation.
This is an engineering controller comparison, not a controlled ablation of only
the diffusion objective.

Other controls:

- **random:** uniform over legal actions, including Stop;
- **teacher:** shortest-food navigation with local ghost avoidance and a revisit
  penalty (the demonstration policy, not an optimal Pacman expert);
- **nomad_masked:** identical learned weights, with the goal token hidden.

## Training and reproducibility

From the repository root, with an existing Python environment containing NumPy
and PyTorch:

```bash
PYTHONPATH=src python3 scripts/nomad_experiment.py collect \
  --episodes 80 --max-steps 200 --seed 42 --threads 2
PYTHONPATH=src python3 scripts/nomad_experiment.py train \
  --epochs 40 --batch-size 128 --learning-rate 0.0003 --seed 42 --threads 2
PYTHONPATH=src python3 scripts/nomad_experiment.py evaluate \
  --episodes 20 --max-steps 500 --eval-seed 20000 --threads 2
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

The model code does not need Lightning, Hydra, GPUs, or an external model
checkpoint. The existing project metadata asks for newer Python/package
versions; the local experiment uses the installed environment, whose actual
versions are recorded in the result JSON. This does not establish compatibility
with all versions accepted by that metadata.

Demonstrations use seeds 42–121, originalClassic, the original Berkeley simulator,
and 5% random legal exploration. Windows never cross episode boundaries. The
first 64 episodes train the policy; the remaining 16 validate it. Validation
contains no training-episode windows. The 200-step collection cap limits training
coverage of late-game states. Evaluation's 500-step cap allows a win in principle
(the map starts with 229 food pellets).

Evaluation uses the original Berkeley simulator, not the learned WAM. Controller
RNG is separate from Berkeley ghost RNG. The same 20 held-out seeds are used for
all controllers, but controllers taking different paths naturally produce
different ghost trajectories. Each policy is evaluated once per seed. Timings
exclude environment stepping, initialization, and one action warmup per episode;
they include observation encoding, goal selection, action sampling/planning, and
projection. CPU only, two PyTorch threads, eager WAM backend. Compute budgets
are not matched; actual action latency is reported.

Primary outcome: mean game return. Also report median/std return, wins, deaths,
truncations, episode length, fraction of food eaten, mean and p95 action latency.
The paired NoMaD-minus-WAM return difference has a 10,000-resample percentile
bootstrap 95% interval. Twenty seeds and a single training run are a small
experiment, not evidence of general superiority across maps or training seeds.

## Play with the trained checkpoint

This document describes **v1**. The improved v2 training pipeline is documented
in [IMPROVEMENTS.md](IMPROVEMENTS.md). If `artifacts/nomad_v2/best.pt` exists,
the player uses that selected v2 model by default; its output identifies the
checkpoint and version. To reproduce v1 explicitly, run:

```bash
PYTHONPATH=src python3 scripts/play_nomad.py \
  --checkpoint artifacts/nomad/policy.pt --seed 20000 --render
```

For the best available model, from `NoMaD-Pacman`:

```bash
# Headless, prints the final score and outcome
PYTHONPATH=src python3 scripts/play_nomad.py --seed 20000

# Optional graphical game window (requires Tkinter and a graphical desktop)
PYTHONPATH=src python3 scripts/play_nomad.py --seed 20000 --render

# Goal-masked play, with a replayable action/position trace
PYTHONPATH=src python3 scripts/play_nomad.py --seed 20000 --masked \
  --trace artifacts/nomad/play_trace.json
```

The graphical path is provided but not verified on the headless benchmark
machine. The evaluation uses the same controller and original simulator.

## Prepare your push

Confirm that `origin` is the repository you intend to push to; use your own fork
if you do not have write permission to the upstream repository. The following
commands publish only the named branch, not the default branch.

```bash
git branch --show-current  # nomad-pacman
git remote -v
git status --short
git add .gitignore README.md NOMAD.md IMPROVEMENTS.md requirements-nomad.txt docs \
  src/pacman_wam/nomad.py src/pacman_wam/nomad_v2.py scripts tests reports \
  artifacts/nomad artifacts/nomad_v2
git commit -m "Add trained Pacman diffusion policies and WAM comparisons"
git push -u origin nomad-pacman
```

The large demonstration dataset and temporary review worktrees are ignored and
must not be force-added. These commands are provided for you to run after review.

## Artifacts

- `artifacts/nomad/demonstrations.pt`: generated training/validation windows.
- `artifacts/nomad/policy.pt`: selected EMA policy and configuration.
- `artifacts/nomad/policy.training.json`: per-epoch losses and training details.
- `artifacts/nomad/results.json`: per-episode metrics, per-action timings, metadata,
  and summary, saved after every episode.
- `reports/nomad_results.md`: measured findings and conclusion.

Only load checkpoints from trusted sources. Loading here uses
`torch.load(..., weights_only=True)`.
