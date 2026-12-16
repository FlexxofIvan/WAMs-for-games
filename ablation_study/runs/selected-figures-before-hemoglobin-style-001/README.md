Selected research figures

The collection contains seven figures, each in PNG, PDF and SVG. Original selections are preserved in runs/selected-figures-before-style-001. Original experiment data and earlier figures are unchanged.

- actor_critic/actor_critic_summary combines absolute outcomes and paired changes relative to uniform-continuation MC with zero terminal value. All five groups use the same 28 seeds (10–37). Direct greedy PPO performs no rollout planning.
- food_attraction/performance_and_paired_effects replaces the separate food_score_length and paired_effects figures. Absolute outcomes and paired changes use 100 matched seeds/model (10–109), with position only as the reference.
- food_attraction/distribution_kde combines Gaussian densities and empirical cumulative distributions over the same 100 seeds/model. Food is shown in percent. Density is per percentage point. Grey regions indicate physically impossible values introduced by Gaussian smoothing. KDE bandwidths and sample means are saved in distribution_metadata.csv.
- reward_components/performance_and_paired_effects combines absolute outcomes and paired changes over 40 seeds/model (10–49). Component removals use exploration reward as their reference. Native turn-cost removal uses native reward as its reference. All plotted scores are native environment scores.
- risk_horizon/ppo_risk_horizon shows uniform random and stochastic PPO continuations from 30 PPO-source roots. The second panel conditions on observing at least one sampled death separately at each horizon. Its changing support is tabulated. Blank curve segments have no retained roots. Conditional means are not unconditional risk estimates.
- model_comparison/score_step_time contains all 1,042 unique episodes across 24 configurations, with sample counts shown.
- model_comparison/score_step_time_matched restricts every configuration to seeds 10–19.

Mean markers, numeric estimates and pointwise 95% bootstrap intervals are shown explicitly. Food changes are measured in percentage points. Episode length alone does not measure success. Colour distinguishes models within individual studies and controller families within the broad overviews.

Existing food-attraction and reward-component estimates and intervals were reused and checked against the originals. Existing actor-summary means and intervals were reproduced with the original bootstrap traversal, 5,000 replicates and seed 4141. The actor summary now also includes paired changes against its uniform/zero baseline, computed from the same 28 seeds. Risk statistics and both model-comparison statistics tables are unchanged. Empirical cumulative distributions were added without smoothing. No simulations were run for this presentation update.

The KDE uses a common normal-reference bandwidth per metric, 1.06 times pooled sample standard deviation times 100^(-1/5). Gaussian tails can extend beyond physical bounds. Bootstrap intervals are pointwise and do not adjust for multiple comparisons. Risk intervals omit separate within-root sampling uncertainty. Historical CPU decision latencies exclude environment stepping and file writes and reflect varying system load. Planner gamma=1 versus critic training gamma=0.99 limits interpretation of critic comparisons.

Source paths and hashes are in sources.json and provenance.json. Data tables accompany the figures. Reproduce the figures with scripts/style_selected_figures.py and a new --output directory. Full derived outputs are under runs/selected-style-002. Position-depth variants remain excluded from this selection.
