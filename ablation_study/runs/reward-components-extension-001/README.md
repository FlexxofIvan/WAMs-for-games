# Combined reward-component results

Completed 90 new episodes on development seeds 20–29 and combined them with
the original seeds 10–19. Each of nine settings has 20 paired seeds, for
180 records. Ninety original input-record hashes were verified unchanged.
Trace, score, food, action, event and work-count audits passed.

## Figures

- [Paired reward-component effects](combined/reward_components/figures/paired_effects.png)
- [Food, score and episode length](combined/reward_components/figures/food_score_length.png)

PDF/SVG versions and source CSV tables are alongside the PNGs. No outcomes
plot was generated. Outcome counts remain in outcomes.csv.

The six exploration-component removals use exploration_H5 as their control.
The native turn-cost removal uses mc_base as its separate matched native control.
Methods are MC, H=5, B=16, uniform continuation, zero tail, gamma=1,
WAM sampling and Berkeley execution, with a 1,000-turn episode limit.

Intervals are pointwise paired-seed percentile bootstrap intervals from 5,000
resamples, analysis seed 4141. They are exploratory and unadjusted for multiple
comparisons. Food-effect values are absolute percentage-point differences.
These are previously inspected development seeds. All 180 records ended in loss.
