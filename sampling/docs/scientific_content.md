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
