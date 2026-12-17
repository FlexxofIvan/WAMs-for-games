# Risk-aware diffusion-policy improvement experiment

## Goal and status

The previous frozen v2 model scored **1020.10** on seeds 30000–30029. The goal
of this new experiment is to approach 2000 without changing the simulator,
reward, action cap, or substituting the teacher for the learned controller.
Training and development evaluation are complete: the learned diffusion policy
scored **1598.50** on development seeds 5000–5019, versus **1089.15** for the
old model on the same development seeds (+46.8%). It won 2/20 episodes, died in
18/20, and used no Stop actions. The prior-only ablation scored **1587.10**;
the diffusion-minus-prior paired 95% bootstrap interval includes zero
([-337.97, +347.55]), so this does not establish a benefit from diffusion.

All **26 regression tests passed**. Collection produced **208,700 states** in
2146.5 seconds. Training completed all 100 epochs; the lowest validation-loss
checkpoint was epoch 98 (99.3% validation prior-action agreement).

The candidate is frozen as `artifacts/nomad_v3/best.pt`, with its hash and
selection criterion in `selection.json`. Fresh paired evaluation on seeds
40000–40029 is complete: **2170.20** mean return for the new diffusion policy
versus **1064.47** for the old v2 on those same seeds. Paired improvement:
**+1105.73**, bootstrap 95% interval **[+611.48, +1598.34]**. The new model won
5/30 episodes and died in 25/30. The 2000 sample-mean target was reached, not a
guarantee of future performance. Full results and limitations are documented in
`reports/nomad_v3_results.md`.

The player now defaults to the frozen new checkpoint, with v2/v1 fallbacks.
Original checkpoints are preserved. A teacher score is **not** a trained-policy
result.

## Changes

- Double demonstration collection from 400 to **800 episodes**, using new seeds
  **100000–100799**, capped at the same **500 actions**.
- Train for **100 epochs** instead of 60, from scratch; retain EMA,
  episode-disjoint 80/20 splits, and validation-loss checkpoint selection.
- Improve the demonstration teacher: risk-weighted graph routing to food and
  capsules, plus pursuit of edible ghosts only when their scared timers leave
  enough interception time. It uses current observations, not future ghost RNG.
- Add four action descriptors to the original 32: risk-weighted route costs to
  food, capsules, edible ghosts, and immediate threat cost. Two-frame history
  remains. The diffusion network is unchanged except for its input dimension.
- The new controller automatically selects the 36-feature encoder from checkpoint
  configuration. Original 32-feature checkpoints keep their original encoder.

**Important attribution:** these are substantial hand-engineered navigation
features. Risk-weighted static graph search runs during preprocessing, including
inference. No teacher action is queried, no simulator rollout is performed, and
no WAM or expert action override is used during learned-policy play. This is
not evidence that diffusion alone causes improvement, nor an exact robot NoMaD
implementation. The prior-only ablation is evaluated separately.

## Development teacher benchmarks

All use seeds **5000–5019**, 20 episodes, 500-action cap:

| Demonstration teacher | Mean return | Wins / deaths |
| --- | ---: | ---: |
| Local risk + scared-ghost chase, first version | 1519.05 | 0 / 20 |
| More aggressive scared-ghost chase | 1549.85 | 0 / 20 |
| Risk-weighted routing | 1758.30 | 0 / 20 |

These variants were selected using development outcomes only. The first local
variant used chase weight 5 and interception margin 2; the retained `StrongMaze`
code is the second variant (weight 10, margin 1.5). The routed teacher is used
for the larger training run. None of these scores is a learned-model score;
all still have a serious survival limitation.

## Run commands

From `NoMaD-Pacman`:

```bash
PYTHONPATH=src python3 scripts/improve_nomad.py collect \
  --teacher routed --episodes 800 --seed 100000 --max-steps 500 \
  --data artifacts/nomad_v3/expert.pt
PYTHONPATH=src python3 scripts/improve_nomad.py train \
  --data artifacts/nomad_v3/expert.pt \
  --checkpoint artifacts/nomad_v3/policy.pt --epochs 100 --seed 2026
PYTHONPATH=src python3 scripts/improve_nomad.py evaluate \
  --checkpoint artifacts/nomad_v3/policy.pt --controllers v2 v2_prior \
  --episodes 20 --eval-seed 5000 \
  --results artifacts/nomad_v3/development.json
```

The current invocation writes progress to `/tmp/pacman-v3-collect.log`,
`/tmp/pacman-v3-train.log`, and `/tmp/pacman-v3-eval.log`. Persistent epoch logs
and resumable snapshots are saved in `artifacts/nomad_v3/`.

Resume interrupted training with the same arguments plus
`--resume artifacts/nomad_v3/policy.last.pt`. Do not use `--initialize` with an
old 32-feature checkpoint: the new input layer has a different shape.

To play the new candidate explicitly once training has saved a checkpoint:

```bash
PYTHONPATH=src python3 scripts/play_nomad.py \
  --checkpoint artifacts/nomad_v3/policy.pt --seed 20000
```

## Evaluation discipline

Select candidates using development seeds 5000–5019 only. Compare the final
candidate with the old frozen checkpoint on a **new** paired held-out range,
for example **40000–40029**, only after freezing the candidate. Do not tune on
old test seeds 30000–30029. Report actual returns, win/death rates, food eaten,
and prior-only results even if the 2000 target is missed. Increasing the action
cap is not used to inflate scores.

## Verification

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

New tests cover teacher legality and observation immutability, feature history,
finite 36-feature loss/gradients, and inference without any teacher calls.
