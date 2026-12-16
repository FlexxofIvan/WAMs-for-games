# Remaining-food RMS dispersion

Calculated offline from 120 completed episodes, with 40 paired development
seeds (10–49) for each strategy.

- [Against real turn](versus_turn.png)
- [Against food fraction collected](versus_food_collected.png)

PDF/SVG versions, per_turn.csv, curve_statistics.csv and provenance.json are
alongside the PNGs. Existing simulations and figures were left unchanged.

Each state uses R = sqrt(mean(||food_position - mean_food_position||^2)).
This is radial RMS distance in Euclidean grid-cell units, using ordinary
pellets and excluding capsules. It measures dispersion, not prediction error.
A coordinate-wise RMSE would equal R / sqrt(2). Empty food sets are undefined,
and a single pellet has zero dispersion.

“None” removes only the food-attraction term and retains the shared legacy
positional value. Both food heuristics use coefficient 1.

Curves average per-episode RMS values. Time curves use saved pre-action states
and include only episodes still observed at that turn. Food-fraction curves
use each episode's first saved state attaining each 5% collection threshold.
Neither curve extends beyond observed support. Episode counts are shown below.
Pointwise 95% bootstrap bands use 2,000 resamples (analysis seed 4141) where
at least five episodes contribute. They are exploratory and unadjusted for
multiple comparisons. Small-support tails should not be used to rank methods.

Validation covered an analytical two-point case, translation invariance,
single-point and empty sets, complete trace lengths, unique paired seeds,
and identical initial RMS (11.524852 cells) across all 120 episodes.
