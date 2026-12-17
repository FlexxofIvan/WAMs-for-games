# Pacman: NoMaD-inspired diffusion versus WAM planning

## Answer

No. The compact NoMaD-inspired policy did not outperform the supplied WAM with the planner defined here: its mean game return was lower, and the paired 95% interval was entirely below zero.

NoMaD minus WAM mean return: **-652.10 points**; paired bootstrap 95% interval **[-867.50, -448.55]**.
NoMaD scored higher on 1 paired seeds, tied on 0, and scored lower on 19.

## Measured gameplay

Higher return and food consumption are better. Wins/deaths/truncations are episode counts. Latency is per action, not per batched world-model transition.

| Controller | Mean return | Return std | Median return | Wins / deaths / cap | Food eaten | Mean action ms | p95 action ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random legal | -454.40 | 31.51 | -455.00 | 0 / 20 / 0 | 4.8% | 0.08 | 0.14 |
| Demonstration teacher | 786.80 | 614.04 | 688.50 | 0 / 20 / 0 | 54.5% | 0.67 | 1.22 |
| NoMaD, goal visible | -411.40 | 36.81 | -413.00 | 0 / 20 / 0 | 5.8% | 32.98 | 44.28 |
| NoMaD, goal masked | -421.65 | 22.75 | -416.50 | 0 / 20 / 0 | 5.2% | 36.35 | 47.67 |
| Supplied WAM + planner | 240.70 | 500.90 | 310.50 | 0 / 20 / 0 | 27.1% | 71.05 | 87.63 |

WAM/NoMaD mean action-latency ratio: **2.15x**. A ratio above one means diffusion was faster at choosing an action. This is not a comparison against the WAM's GPU throughput figures in the original README.

## What was implemented

A Pacman-trained adaptation of NoMaD's goal-masked diffusion policy: symbolic game images, two observation frames, compact CNN/Transformer conditioning, a temporal FiLM U-Net, ten-step cosine DDPM, eight-step 2D action sequences, goal-masked training, auxiliary goal distance prediction, EMA weights, and legal-action projection. Eight sampled next moves are combined by plurality vote. There is no teacher or WAM safety override in diffusion inference.

**This is not the original robot checkpoint or an exact reproduction of the full NoMaD architecture.** The original robot weights were not loaded. See [NOMAD.md](../NOMAD.md) for architecture differences and exact controller definitions.

The diffusion network has **210,035 parameters**, versus 2,164 reported by the supplied WAM. They perform different tasks: direct action selection versus predicting game transitions.

## Experiment protocol

- Evaluation: original Berkeley simulator, originalClassic, **20 held-out seeds 20000–20019 per controller**, cap **500 actions**. The map starts with 229 food pellets.
- WAM planning: bundled pretrained model, CPU eager backend, **40 particles, 8 rollout steps**, equal first-action allocations. Later actions take noisy shortest paths. Rank by mean predicted return minus terminal goal distance.
- Shared high-level goal: nearest food, or nearest capsule when a dangerous ghost is close. WAM uses exact state tensors; diffusion uses rasterized ghost positions and binary scared flags.
- Baseline qualification: no gameplay planner or gameplay score benchmark was provided in the original folder. The comparison is to the explicitly implemented WAM planner, not every possible planner using WAM.
- Training data: 80 Berkeley episodes, seeds 42–121, at most 200 actions each, heuristic demonstrations with 5% random legal exploration. Train/validation split is by episode (64/16), never by overlapping trajectory windows.
- Training windows: **9,954**; validation windows: **2,212**. Forty AdamW epochs, batch 128, initial learning rate 0.0003, cosine LR decay, gradient norm cap 1, EMA decay 0.99.
- Selected checkpoint: epoch **38**, selected solely by held-out noise/distance loss. Training wall time **260.4 s**. Validation loss went from 0.4518 to 0.1539 (best); lower denoising loss is not itself a gameplay result.
- Hardware: **Intel(R) Core(TM) i7-8550U CPU @ 1.80GHz**, no CUDA device, 2 PyTorch threads. Python 3.10.12, PyTorch 2.9.1+cu128, NumPy 1.26.4.
- Benchmark elapsed time: **297.1 s**. Start: 2026-12-15T07:15:04.987920+00:00.
- Latency includes observation preprocessing, goal selection, diffusion/planning, and legal projection; excludes real simulator stepping, controller initialization, and one action warmup per episode. Shared workstation measurements, not isolated hardware microbenchmarks. Compute budgets are not matched.
- The same seeds are used across controllers, but different action paths induce different ghost trajectories. Controller RNG does not consume Berkeley's private ghost RNG.
- Uncertainty: 10,000 paired-seed bootstrap resamples, fixed resampling seed 2026, percentile 95% interval. This quantifies evaluation-seed variation for this one trained checkpoint, not training-seed variation.

## Interpretation and limitations

Keep WAM-based planning for gameplay quality under this tested configuration. Treat this diffusion policy as an experimental navigation-policy baseline, not a drop-in world-model replacement.

The heuristic demonstration teacher achieved mean return **786.80**, versus WAM's **240.70** and diffusion's **-411.40**. Its point estimate is higher than both learned-controller configurations; beating this weak diffusion result is not evidence that the WAM planner is optimal.

The standalone replay for seed 20000 exactly reproduces the benchmark's diffusion score (-432) and episode length (32). It selects Stop on 22 of 32 actions and visits only 10 distinct pre-action Pacman positions. This is one concrete example, not a claim that every episode has the same behavior. See `artifacts/nomad/example_episode.json`.

The experiment uses one map, one training seed and a modest demonstration dataset. No hyperparameter search or WAM-budget sweep was performed. Collection ends at 200 steps, so evaluation can enter late-game states absent from training. The teacher has a revisit counter and exact state information that the two-frame diffusion policy does not; imitation and closed-loop control therefore need not match the teacher. The symbolic full-map observation and hand-written goal selector are privileged relative to robot visual navigation.

Noise-loss reduction confirms optimization, not an ability to recover from novel states. Behavioral cloning can suffer distribution shift, legal projection can create repeated actions, and short-context rasterization can lose timing information; these are plausible mechanisms, not established causal explanations. A larger diverse dataset, longer context, stronger supervision, richer state encoding and multiple training seeds are follow-up experiments, not measured improvements here.

## Verification and files

- Ten automated tests pass: maze distances and legal masks, raster content, exact masked-goal independence, finite loss/backward, DDPM posterior, deterministic sampling, action bounds, checkpoint compatibility, stop-only legality, paired statistics, and WAM/real-simulator RNG/state isolation (some tests cover multiple assertions).
- The headless simulator is exercised in the benchmark. Optional Tk game rendering is provided but not tested in this headless session.
- Original sibling `WAMs-for-games` has a clean Git working tree. All additions live in `NoMaD-Pacman`, branch `nomad-pacman`; no commit or remote push was performed.
- Full per-episode outcomes, action timings and metadata: [results.json](../artifacts/nomad/results.json).
- Selected learned policy: [policy.pt](../artifacts/nomad/policy.pt); [training log](../artifacts/nomad/policy.training.json).
- CPU/upstream/weight fingerprints: [provenance.json](provenance.json). The 300 MB regenerable demonstration archive is excluded from Git.
- Reproduction and play commands: [NOMAD.md](../NOMAD.md).

## Sources

- [NoMaD project](https://general-navigation-models.github.io/nomad/)
- [NoMaD paper](https://arxiv.org/abs/2310.07896)
- [Official NoMaD configuration](https://github.com/robodhruv/visualnav-transformer/blob/main/train/config/nomad.yaml)
- [Official training and sampling implementation](https://github.com/robodhruv/visualnav-transformer/blob/main/train/vint_train/training/train_utils.py)
- [WAM upstream](https://github.com/FlexxofIvan/WAMs-for-games)
