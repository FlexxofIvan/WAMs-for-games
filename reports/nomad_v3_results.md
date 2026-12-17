# Risk-aware diffusion policy: final results

## Result

The frozen new policy achieved **2170.20 mean game return** on 30 fresh test
episodes (seeds **40000–40029**), exceeding the requested 2000 sample-mean target.
The original selected v2 checkpoint scored **1064.47 on the same seeds**.
The paired improvement is **+1105.73**, with a 10,000-resample paired bootstrap
95% interval **[+611.48, +1598.34]** (bootstrap RNG seed 2026).

The previous published **1020.10** used seeds 30000–30029, so it is not the
paired baseline for this experiment. No tuning was done on either test range.
The new checkpoint was frozen after its development evaluation, before fresh
test outcomes were examined; see `artifacts/nomad_v3/selection.json`.

## Fresh test

All controllers use the same original Berkeley simulator, originalClassic map,
500-action cap, and seeds 40000–40029.

| Controller | Mean return | Return std | Wins / deaths | Food eaten | Stop fraction | Mean action ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| New diffusion policy | **2170.20** | 1362.11 | **5 / 25** | 70.5% | 0.0% | 13.24 |
| New learned prior, no diffusion | 2022.47 | 1244.36 | 2 / 28 | 67.5% | 0.0% | 4.39 |
| Original frozen v2 | 1064.47 | 614.22 | 0 / 30 | 63.6% | 1.4% | 10.74 |

There were no action-cap truncations. Returns include ghost-capture rewards,
not just food consumption. The new policy's higher score does not mean reliable
survival: it still died in 25/30 test episodes. Returns have substantial variance;
2170.20 is an observed sample mean, not a guaranteed future mean above 2000.

Diffusion minus the prior-only ablation is +147.73, paired 95% bootstrap interval
[-157.43, +502.55]. This experiment does **not** establish that diffusion itself
outperforms the learned prior.

## Training and representation

- 800 demonstration episodes, seeds 100000–100799, 208,700 labelled states.
- Risk-aware routing teacher with scared-ghost pursuit, replacing the limited
  original teacher rather than merely duplicating its demonstrations.
- Four added risk-aware graph-distance descriptors; 36 features per candidate
  action, with two-frame history. This is substantial engineered preprocessing,
  including static graph search at inference, not a diffusion-only improvement.
- Same 20-step action-code DDPM, eight-action horizon, eight inference samples.
- 100 training epochs, training seed 2026, episode-disjoint 80/20 validation,
  EMA checkpoint selected by validation loss (epoch 98).
- Development mean 1598.50 versus old policy 1089.15 on seeds 5000–5019.
- No teacher action query, WAM rollout, simulator rollout, or expert override
  occurs during learned-policy inference. The simulator and reward are unchanged.
- One training run and one map; the bootstrap interval measures test-seed
  variation, not training-seed variation or generalization to other maps.

## Artifacts and use

- New default checkpoint: `artifacts/nomad_v3/best.pt`.
- SHA256: `5bfadee6db627880ae44e48f4038b48bf6d5620fdb3a0cc6954b46ccaeed9e70`.
- Selection record: `artifacts/nomad_v3/selection.json`.
- Fresh new-policy results: `artifacts/nomad_v3/results.json`.
- Paired old-policy results: `artifacts/nomad_v3/baseline_fresh.json`.
- Development results: `artifacts/nomad_v3/development.json`.
- Training log: `artifacts/nomad_v3/policy.training.json`.
- Reproduction commands and design explanation: `IMPROVEMENTS_V3.md`.

The player now prefers the new checkpoint, falling back to v2/v1 if absent:

```bash
cd NoMaD-Pacman
PYTHONPATH=src python3 scripts/play_nomad.py --render
# Replay the preserved original explicitly:
PYTHONPATH=src python3 scripts/play_nomad.py --checkpoint artifacts/nomad_v2/best.pt
```

All 26 regression tests passed after the route-feature changes. A separate
headless player smoke test verifies the final default checkpoint loads and acts;
GUI rendering has not been tested. Original v1/v2 checkpoints are preserved.
