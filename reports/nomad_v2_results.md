# Improved Pacman diffusion policy: v2

## Result

**V2 improves over the original trained policy in this held-out experiment.**
Mean return: **1020.10**, versus **-416.33** for v1 on the same seeds. Paired difference: **+1436.43**, bootstrap 95% interval **[+1194.13, +1692.12]**.

## Fresh held-out gameplay

All controllers use the original Berkeley simulator, originalClassic, seeds **30000–30029**, **30 episodes each**, cap **500 actions**. These test seeds were not used to select checkpoints.

| Controller | Mean return | Return std | Food eaten | Wins / deaths / cap | Mean Stop fraction | Mean action ms |
|---|---:|---:|---:|---:|---:|---:|
| V2 diffusion | 1020.10 | 716.96 | 59.7% | 1 / 29 / 0 | 1.1% | 13.65 |
| V2 learned prior only (no diffusion) | 966.33 | 675.88 | 59.6% | 1 / 29 / 0 | 1.1% | 2.19 |
| V2 goal masked | 1071.80 | 729.67 | 61.3% | 1 / 29 / 0 | 1.3% | 13.37 |
| V1 diffusion | -416.33 | 45.48 | 5.5% | 0 / 30 / 0 | 67.4% | 32.06 |
| Supplied WAM + 40-particle planner | 164.37 | 516.49 | 23.7% | 0 / 30 / 0 | 26.3% | 71.12 |
| Demonstration teacher | 1082.97 | 791.87 | 61.8% | 2 / 28 / 0 | 1.4% | 0.75 |

## Does it outperform WAM?

Yes, in this tested configuration: the paired interval is above zero.
V2 minus WAM: **+855.73**; 95% interval **[+503.10, +1214.31]**. V2 scored higher on 23 seeds, tied on 0, and lower on 7.

## Does diffusion itself add value?

The interval includes zero; this experiment does not establish a benefit from iterative diffusion.
V2 diffusion minus its learned prior: **+53.77**, 95% interval **[-222.77, +351.94]**. The prior ablation uses the same learned state encoder and marginal-action head but skips denoising. Improvement over v1 must not automatically be credited to diffusion.

## Changes and training

1. Preserve v1 artifacts; create a separate v2 implementation.
2. Replace 2D displacement projection with five equidistant action codes. Stop is still legal, not banned.
3. Use observable structured state, exact timers, candidate shortest-path features, two-frame context, and visit memory.
4. Train a 20-step cosine Gaussian DDPM over eight-action sequences, with x0/categorical supervision and an auxiliary learned next-action prior. EMA weights, AdamW, gradient clipping, and cosine LR decay.
5. Collect 400 teacher episodes (seeds 1000–1399), capped at 500 actions, versus 80 episodes capped at 200 in v1. Split each data source 80/20 by entire episodes.
6. DAgger, when used: query teacher labels on learner-visited states, add those to the original dataset, and fine-tune. Those counterfactual examples supervise the first action only, not the learner's future actions.
7. Compare candidates on development seeds 5000–5019, then freeze the selected checkpoint before evaluating fresh test seeds. No selection from test returns.

This is a **Pacman-specific NoMaD-inspired diffusion policy, not the original robot NoMaD architecture**. The CNN/Transformer visual encoder has been replaced by engineered observable features and learned MLP conditioning. Both the representation and training objectives changed. No pretrained robot weights were used. There is no teacher, WAM, forward simulation, or expert safety override during v2 inference. The shared goal selector and shortest-path feature computation remain hand-written.

## Development selection record

All candidates scored +1089.15 on the development seeds. The first supplied candidate was retained on the tie: `artifacts/nomad_v2/policy.pt`. Recovery fine-tuning did not improve the development selection score in this run.

```json
{
  "criterion": "highest v2 mean game return on development seeds 5000-5019",
  "candidates": [
    {
      "checkpoint": "artifacts/nomad_v2/policy.pt",
      "sha256": "9eeea8a2ad6173516f3e20f980e99f7505a66a7428996cf1c5dbb70ae2baff8a",
      "results": "artifacts/nomad_v2/validation_initial.json",
      "mean_return": 1089.15,
      "summary": {
        "episodes": 20,
        "mean_return": 1089.15,
        "median_return": 1144.5,
        "std_return": 643.61579541312,
        "wins": 1,
        "deaths": 19,
        "truncations": 0,
        "mean_length": 227.85,
        "mean_food_fraction": 0.6689956331877729,
        "mean_action_ms": 16.145994796117023,
        "p95_action_ms": 27.049775398336333,
        "mean_stop_fraction": 0.012348057158444233
      }
    },
    {
      "checkpoint": "artifacts/nomad_v2/dagger_policy.pt",
      "sha256": "35be2a7ac40488838b30c1373d462bd6230c10dbf88a3844b13a798e86ef5e3c",
      "results": "artifacts/nomad_v2/validation_dagger.json",
      "mean_return": 1089.15,
      "summary": {
        "episodes": 20,
        "mean_return": 1089.15,
        "median_return": 1144.5,
        "std_return": 643.61579541312,
        "wins": 1,
        "deaths": 19,
        "truncations": 0,
        "mean_length": 227.85,
        "mean_food_fraction": 0.6689956331877729,
        "mean_action_ms": 12.898470296665277,
        "p95_action_ms": 16.36842361185699,
        "mean_stop_fraction": 0.012348057158444233
      }
    }
  ],
  "selected_source": "artifacts/nomad_v2/policy.pt",
  "selected_checkpoint": "artifacts/nomad_v2/best.pt",
  "sha256": "9eeea8a2ad6173516f3e20f980e99f7505a66a7428996cf1c5dbb70ae2baff8a",
  "final_test_seeds": "30000-30029",
  "test_outcomes_used_for_selection": false
}
```

## Verification

All 21 unit tests pass, including finite gradients, categorical action-code separation, goal masking, legal-action sampling, private RNG/state isolation, rejection of test-seed model selection, immutable checkpoint selection, and bit-exact interrupted/resumed training. Additional assertions reject changed batch sizes, replaced dataset contents, and overlapping collection-seed ranges. The final datasets use disjoint ranges (1000-1399 and 6000-6119), and actual runs did not resume with changed settings; these post-benchmark safeguards do not change the measured results. Local completed-run full snapshots were annotated with verified data/configuration fingerprints; selected inference checkpoint weights and recorded test outcomes were not modified.

The default player loads `artifacts/nomad_v2/best.pt`. Its seed-20000 replay scores +1457 in 303 actions, with 2 Stop actions and 23 food pellets remaining. Win: False; death: True. See `artifacts/nomad_v2/example_selected.json`. GUI rendering was not tested here.

## Limitations

One map, one training pipeline, one set of engineered features, and a heuristic teacher. The teacher itself is not optimal. Different representations and compute budgets prevent attributing gains to one architectural component. Goal-masked mode still sees food and capsules in structured features. Uncertainty intervals use 10,000 paired-seed bootstrap resamples (seed 2026), quantifying test-seed variation, not training-seed variation. Wins, deaths, caps and Stop fraction must be considered alongside game score. Workstation CPU timings include preprocessing and inference, and are not isolated hardware microbenchmarks. Unlike the v1 benchmark, v2 evaluation records every action and includes cold first-action timing; its v1 comparison is rerun with the same protocol.

## Artifacts and reproduction

- [Improvement instructions](../IMPROVEMENTS.md): collection, training, DAgger, resumption and play.
- [Final per-episode results](../artifacts/nomad_v2/results.json), including actions, Stop fractions and timings.
- [Selected checkpoint](../artifacts/nomad_v2/best.pt) and [selection record](../artifacts/nomad_v2/selection.json).
- [Initial training log](../artifacts/nomad_v2/policy.training.json), [recovery fine-tuning log](../artifacts/nomad_v2/dagger_policy.training.json), and [diagnosis](nomad_v2_diagnosis.json).
- [Original v1 report](nomad_results.md) and original `artifacts/nomad/policy.pt` remain available.
- Original sibling `WAMs-for-games` is unchanged. No dependencies in that checkout were modified; no remote push was performed.

## References

- [NoMaD project](https://general-navigation-models.github.io/nomad/)
- [NoMaD paper](https://arxiv.org/abs/2310.07896)
- [Original WAM project](https://github.com/FlexxofIvan/WAMs-for-games)
