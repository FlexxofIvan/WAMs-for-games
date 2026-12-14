# Scientific observations

## Provisional — short-horizon losses and seed sensitivity

CPU, one thread, originalClassic, horizon 10, budget 24, gamma 1, repeats 1.
Scores (episode lengths) from scripts/evaluate.py via run_episode, seeds 42–44
in order. Seed 42 reproduced results/{mc,shooting}_seed42.csv. Other runs
were in-memory diagnostics.

| Method | 42 | 43 | 44 |
|---|---|---|---|
| Random | −392 (42) | −424 (44) | −476 (86) |
| MC | −177 (57) | 440 (140) | 190 (120) |
| Shooting | 880 (160) | −308 (48) | 858 (232) |

Seed 42, Shooting decision 160. Inspecting rollout returns grouped by first
action gave maxima STOP −501, NORTH −501, SOUTH −502. All 24 trajectories
ended within five steps. The selected NORTH collided immediately. Replaying
the first 159 actions in Berkeley with seed 42 and changing only the last
action gave SOUTH −1 (alive), NORTH and STOP −501 (dead). The time penalty
can favor earlier death when all sampled continuations lose with equal food.
This does not establish a longer escape path. MC decision 57 selected STOP
with one return of 0 and seven of −501, then lost. Small samples and uniform
continuations may misrepresent escape opportunities. Three seeds cannot
establish a ranking or isolate WAM prediction error.

## Provisional — matched nominal work, seeds 0–99

Source: scripts/run_planned_comparisons.py, results/planned_comparisons_0_99/episodes.csv
at 1,738 rows. The comparison uses 17 complete groups. No wins or truncations
were recorded. At 960 nominal transitions per decision with one realization
and two CEM iterations, median scores for H=5/10/15 were 641/252/−203.5
(MC), 428.5/183/−101.5 (CEM), 236.5/82/−184 (Shooting). The horizon and
number of trajectories change together. MC H=5 exceeded random on all 100
seeds. Paired mean differences for MC H=5 versus MC H=10 and CEM H=5 were
+313 and +120, with exploratory 95% percentile bootstrap intervals [187,441]
and [−40,275] respectively (10,000 paired seed resamples, NumPy default_rng
seed 42, CEM comparison first, no multiple-comparison adjustment). The MC
advantage over CEM is uncertain. At H=10, increasing repeats reduced observed
median scores for Shooting and CEM, with fewer candidates per decision.

## Provisional — completed native reward sweep

The same CSV now covers all 33 configurations, each with seeds 0–99 exactly
once. All 3,300 episodes ended in losses. Extending the 960-transition
comparison above to H=20/30 gave medians −326.5/−388.5 (MC), −107/−332.5
(CEM), −235.5/−336 (Shooting). MC H=5 B=192 led by median (641) and mean
(629). At fixed B=192 its mean advantage over H=10 was 148 points, exploratory
95% paired bootstrap interval [−10,306]. Against H=5 Shooting and two-iteration
CEM the differences were 290 [152,427] and 120 [−40,275]. Same bootstrap
method as above, one shared resampling matrix. Selection on these seeds
limits generalization. Neither alternative rewards nor risk filters were tested.

## Provisional — MC real visitation, 20 seeds

Source: results/mc_visitation_20261214_020538 (episodes.csv, settings.json,
rewards_snapshot.py). H=5, B=192, seeds 0–19. Both rewards had decay=1,
so this experiment compares cumulative penalties 1 and 0.5, not decay.
Mean/median native scores were 795/615.5 and 881.85/881, versus 522.6/595
for native MC on the same seeds from the completed sweep. Mean lengths were
189, 202.65 and 164.4. No wins. Paired mean improvements versus native were
272.4 (95% bootstrap interval −52 to 606) and 359.25 (91 to 673).
Penalty 0.5 minus penalty 1 gave 86.85 (−205 to 384). Bootstrap uses 10,000
paired seed resamples, NumPy default_rng(42), no multiplicity correction.
Small exploratory sample. The base exploration_reward2 also changes food,
ghost, death and inactivity scoring relative to native, so improvements
cannot be attributed specifically to visitation without a base-reward control.

## Provisional — exploration reward, seeds 0–19, budget 192

results/exploration_h5_20261214_021447 and exploration_h10_20261214_021424
contain 100 episodes with zero wins. CEM H5 led with mean 1134.8 and median
1261, versus 609.1 and 573.5 at H10. Shooting means were 725.85 and 425.6.
MC H10 averaged 724.25. MC H5 was absent. The native sweep used CEM elite
fraction 0.25 versus 1/3 here, confounding reward comparisons. Small sample.

## Provisional — matched MC and CEM reward comparison

results/mc_cem_h5_20261214_023057/episodes.csv, H5 B192 seeds 0–19,
CEM two iterations and elite fraction 1/3 throughout. Native, exploration
and visitation mean scores were 522.6, 902.2, 795 for MC and 428.9, 1134.8,
1080.2 for CEM. No wins in 120 episodes. CEM exploration exceeded CEM native
by 706 points on average (95% paired bootstrap interval 325 to 1027), MC
exploration by 233 (−245 to 734), and CEM visitation by 55 (−494 to 586).
10,000 paired resamples, NumPy default_rng(42), no multiplicity correction.
Same seeds as earlier pilots. Visitation also omits the turn cost, so memory
is not isolated.

## Provisional — turn cost comparison

results/mc_cem_h5_20261214_024307 versus 023057 exploration, H5 B192,
seeds 0–19. Halving the cost and charging only reversals changed mean scores
by −59 and −205 for MC, −343 and −135 for CEM. Only CEM half cost had a
paired 95% bootstrap interval excluding zero [−659, −13] (10,000 resamples,
NumPy default_rng(42), no multiplicity correction). MC half cost increased
median from 869.5 to 1000. No wins. Small sample, reused seeds.

## Provisional — MC turn-penalty sweep, horizons 5 and 10

Source: results/mc_turn_sweep_20261214_172126/episodes.csv, settings.json
and rewards_snapshot.py. All 160 episodes completed, B192, gamma=1,
seeds 0–19 per configuration. Only turn cost and horizon changed.

| Horizon | Turn cost | Mean score | Median score | Mean turns |
|---|---|---|---|---|
| 5 | 0 | 576.15 | 542.5 | 169.35 |
| 5 | 0.5 | 842.9 | 1000 | 213.6 |
| 5 | 1 | 902.2 | 869.5 | 196.3 |
| 5 | 2 | 873.85 | 793 | 199.65 |
| 10 | 0 | 755.6 | 549.5 | 181.4 |
| 10 | 0.5 | 929.75 | 609.5 | 208.75 |
| 10 | 1 | 724.25 | 685.5 | 177.25 |
| 10 | 2 | 1007.75 | 813.5 | 223.25 |

Zero wins. H10 turn2 had highest mean and survival, H5 turn0.5 highest median.
Against turn1 within each horizon, H5 turn0 mean difference was −326
(exploratory 95% paired bootstrap −646 to −37), H10 turn2 was +284
(2 to 608). Other within-horizon differences and all matched-cost horizon
differences included zero. Bootstrap used 10,000 paired seed resamples,
NumPy default_rng(42), no multiplicity correction. Reused pilot seeds,
small samples and selection among eight settings limit conclusions.
The previous blanket preference for shorter horizons is not supported
uniformly across these exploration reward settings.

## Provisional — survival and minimum clearance time

In results/mc_cem_h5_20261214_023057/episodes.csv, exploration H5 B192,
12/20 MC and 13/20 CEM episodes ended before 229 turns. Berkeley originalClassic
starts with 229 food pellets (reset seed 0), so even one pellet per turn
would be insufficient in these episodes. Pearson score–length correlations
were 0.81 and 0.78 respectively. The small sample and aggregate records
cannot identify which decisions caused losses or measure route efficiency.

## Provisional — initial MC death diagnostics

Source: results/death_diagnostics_20261214_174924/h{5,10}/mc_seed{0,1,2}.json.
Exploration reward, B192, seeds 0–2 at both horizons. All six final decisions
had deaths in every sampled rollout for every legal initial action.
Scores exactly reproduced previous runs. This supports investigating earlier
decisions where escape options were lost, but does not establish unavoidable
death or explain most losses. Diagnostics retain only the last 15 decisions.

Across the same six traces, MC selected a minimum observed death fraction
(including ties) in 81/90 decisions. Every sampled action had 100% observed
mortality for the final 3–5 decisions per trace. H10 seed 1 stopped six
consecutive times at (26,13), a dead end in originalClassic. H5 seed 1 turn
100 selected STOP (100% mortality, mean return −347) over an alternative
(91%, −366). These are rollout-policy estimates. H10 seed 0 survived beyond
its entire horizon despite all samples predicting death at turn 116.

## Provisional — MC death and ghost reward sweep

Source: results/mc_reward_sweep_20261214_174132/episodes.csv, settings.json
and rewards_snapshot.py. All 280 episodes completed, B192, horizons 5/10,
seeds 0–19 per setting, turn=1 and zero terminal value. One coefficient at
a time varied from baseline early_death=1000, constant_death=50, ghost=400.
Mean/median scores at H5 and H10 respectively:
baseline 902/870 and 724/686;
early_death=500 875/651 and 866/789;
early_death=2000 670/595 and 954/934;
constant_death=0 990/870 and 1053/1032;
constant_death=500 688/545 and 495/441;
ghost=200 886/870 and 731/618;
ghost=800 856/749 and 806/706.
Zero wins. Best mean and median in this sweep occurred at H10 constant=0,
mean improvement +329 versus H10 baseline (paired 95% bootstrap −24 to 679).
All other individual mean-difference intervals included zero or touched zero.
10,000 paired seed resamples, NumPy default_rng(42), no multiplicity adjustment.
H5 ghost=200 beat baseline on no seeds, with unchanged median.
Stronger death penalties did not consistently improve survival. Horizons
interact with coefficient effects. Small reused samples, selection among
settings and absent interaction tests limit inference. PositionValue was
not enabled in this sweep.

## Provisional — positional terminal value comparison

Source: `results/position_value_comparison_20261214_191312/` and
`results/zero_value_comparison_20261214_191525/` (`episodes.csv`,
`settings.json`). Matched CEM and MC runs used exploration reward, H5, B192,
two CEM iterations, position penalty 1 when enabled, and seeds 0–9. The
wall-based `PositionValue` did not produce a consistent improvement over
zero terminal value. CEM mean/median scores were 786/598 with the value and
864/605 without; the paired median score change was −153. MC scores were
identical for all ten seeds in both conditions (mean/median 404/172). Both
conditions had zero wins. The sample is small and variable; the comparison
does not establish that the value is generally ineffective. Food-targeting
value variants were not tested in this comparison.
