# Completed hypothesis-job figures

These are exploratory development analyses. Raw job results were retained unchanged.
Pointwise percentile bootstrap intervals use 5,000 resamples with analysis seed 4141.
There is no multiple-comparison adjustment or final configuration selection.

## Completed and audited

### risk_horizon

- [action_horizon_heatmap](risk_horizon/action_horizon_heatmap.png)
- [risk_calibration](risk_horizon/risk_calibration.png)
- [risk_horizon](risk_horizon/risk_horizon.png)

Raw numeric figure sources and audit summary are in risk_horizon/.

### native_caution

- [food_score_length](native_caution/food_score_length.png)
- [outcomes](native_caution/outcomes.png)
- [paired_effects](native_caution/paired_effects.png)

Raw numeric figure sources and audit summary are in native_caution/.

### reward_components

- [food_score_length](reward_components/food_score_length.png)
- [outcomes](reward_components/outcomes.png)
- [paired_effects](reward_components/paired_effects.png)

Raw numeric figure sources and audit summary are in reward_components/.

### food_attraction

- [food_score_length](food_attraction/food_score_length.png)
- [outcomes](food_attraction/outcomes.png)
- [paired_effects](food_attraction/paired_effects.png)

Raw numeric figure sources and audit summary are in food_attraction/.

### position_depth

- [food_score_length](position_depth/food_score_length.png)
- [outcomes](position_depth/outcomes.png)
- [paired_effects](position_depth/paired_effects.png)

Raw numeric figure sources and audit summary are in position_depth/.

### candidate_repeats

- [Performance](candidate_repeats/food_score_length.png)
- [Paired repeat effects](candidate_repeats/paired_effects.png)
- [Outcome counts](candidate_repeats/outcomes.png)

The 70 episode records passed numeric checks. Total trajectory budget is B=16.
Shooting R=1/2/4/8 therefore compares K=16/8/4/2 candidates. This does not isolate
replica count while holding candidate count fixed. Selection optimism is unmeasured.

### actor_critic

- [Actor/critic summary](actor_critic/actor_critic_summary.png)
- [Actor and critic effects](actor_critic/factorial_effects.png)
- [Paired comparisons with greedy PPO](actor_critic/paired_vs_ppo.png)
- [Performance versus latency](actor_critic/performance_cost.png)
- [Source statistics](actor_critic/factorial_and_ppo_statistics.csv)

This job finished in 3.9 minutes. There are 32 MC episodes and eight matched
greedy PPO source references, using seeds 10 through 17. All 40 ended in loss.
The saved trace, action, score and seed checks passed.

The planner discount was gamma=1, while the critic checkpoint was trained at
gamma=0.99 with reward scale 0.01. The PPO value adapter removes reward scaling,
but the discount mismatch remains. Critic comparisons therefore require a
matched-discount confirmation. This caveat is printed on the four new figures.
The data were retained unchanged, and no new episodes were launched.

## Interpretation limits

Risk curves use eight source episodes per controller and 32 continuations per action.
Their bands describe between-episode bootstrap variation. Individual WAM and Berkeley
Monte Carlo uncertainty is displayed separately as Wilson intervals in risk_calibration.
The two root-source groups have different food-stage support.
Heatmap roots were chosen by ID independently of estimated risk.

Planner comparisons use previously inspected development seeds, mostly ten seeds.
Native-caution comparisons fix MC, uniform continuation, zero tail and B=16 while
changing reward and H=5/20. They keep trajectory count fixed and do not match H*B.
All 40 native-caution episodes ended in loss, so their lengths measure time to death.
Food-strategy figures measure episode performance; spatial balance and target switching
are still unmeasured. Positional-depth figures do not identify a statistically validated
best depth. Natural earlier-death preference and ghost-hunting intent are unverified.

Reward-component plots import the matched native baseline from native_caution only
for the native turn-cost control. It is not compared against the exploration baseline.
The provenance of imported records is retained in episodes.csv.

Review generated 2026-12-15T20:28:14.482667+00:00.
