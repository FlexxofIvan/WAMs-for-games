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

## Provisional — hybrid development baseline

In Berkeley originalClassic (1,000 turns), uniform MC with zero value, native
rewards, H=5, B=32 and provisional gamma=0.99 lost all ten episodes on
development seeds 0–9 (planning seeds 100000–100009). Mean score 378.4,
median 159, range −384 to 1879. Episode-averaged decision latency was
10.99 ms on one CPU thread with 147.22 active and 157.66 allocated WAM
transitions per decision. Source `hybrid_planning/uniform.jsonl`, produced
by evaluate.py and summarized by summarize.py. Two high scores strongly
influence the mean. This small reused sample cannot establish a PPO effect.
No trained weights were used. Historical exploration coefficients may differ
from current defaults (inactivity 300, fixed death penalty 0).

## Provisional — matched H=2 PPO pilot in Berkeley

Source files in hybrid_planning/ are trained-pilot.jsonl, pilot-summary.jsonl,
docs/checkpoint.json and the final decisions in decisions/ and pilot-decisions/.
All 60 originalClassic games ended in losses. Development seeds 0–9,
planning offset 100000, native rewards, gamma .99, H5 B32, one CPU thread.
Greedy PPO averaged 1883.7 at 1.11 ms/decision. Best observed MC mean was
1532.2 (greedy continuation and critic, 87.87 ms), paired difference −351.5
[−607, −121]. Stochastic PPO continuation improved zero-value MC over uniform
by 972.7 [331, 1533]. Adding the critic to stochastic MC changed the mean
by +165.4 [−344, 609]. Intervals are exploratory paired percentile bootstraps
(10000 draws, NumPy default_rng(42), no multiplicity correction).
On the final turn all sampled trajectories for every action died within H
in 6/10 greedy and 8/10 stochastic actor-plus-critic episodes. Earlier
decisions warrant inspection. Finite simulated samples cannot establish
unavoidable loss. One checkpoint and ten reused seeds limit generalization.

## Provisional — PPO Shooting and critic-guided CEM pilot

Source hybrid_planning/search-pilot/ (status.json, comparison.jsonl,
summary.jsonl, run.log). All 20 new Berkeley originalClassic episodes
completed as losses on development seeds 0–9, planning seeds 100000–100009,
H5 B32 repeats=2, native rewards, gamma .99, one CPU thread and the same
H=2 checkpoint as the MC pilot. Shooting used stochastic PPO actions and
critic, averaging 1744.2 (median 1685.5) at 61.95 ms/decision. Reused direct
PPO averaged 1883.7 at 1.11 ms/decision. Shooting beat PPO on 2/10 seeds,
paired mean difference −139.5, exploratory 95% bootstrap interval [−343,92].
Against stochastic actor-plus-critic MC, Shooting gained 227.7 [−27,530].
CEM used its existing categorical proposal and PPO critic, two iterations,
eight candidates per iteration and two realizations each. Mean −102.9,
median −132.5, 28.39 ms/decision, no seed exceeded PPO. Mean paired gap
was −1986.6 [−2231,−1739]. Episode-averaged active/allocated transitions
per decision were 158.75/159.37 for Shooting and 141.44/151.95 for CEM.
Bootstrap used 10000 paired draws, default_rng(42), no multiplicity correction.
Shooting is closer to PPO but substantially slower. Differences from MC
include action selection and allocation to repeated candidate sequences.
CEM does not use PPO actor initialization. The pilot cannot attribute its
poor performance specifically to the critic without a matched zero-value
CEM comparison. Ten reused development seeds and one checkpoint limit
inference. No held-out validation or critic calibration was performed.

## Provisional — MC budget/horizon/reward sensitivity and disagreements

Source hybrid_planning/mc-study/ (status.json, summary.jsonl, analysis.json,
diagnostic.jsonl and episode JSONLs), scripts run_mc_study.py and diagnose.py.
Forty new Berkeley originalClassic episodes completed as losses, ten per
setting. Seeds 0–9 reused for development, planning offset 100000, native
reported scores, stochastic H=2 PPO continuation, gamma .99, one CPU thread.
Native-reward critic MC mean scores / ms per decision were H5 B64 1866.0 /
137.68, H10 B32 1680.5 / 153.13, H10 B64 1872.3 / 281.69. Direct greedy PPO
from prior runs scored 1883.7 / 1.11. The H10 B64 median was 1950.5 and it
beat direct PPO on 7/10 seeds, with mean paired gap −11.4 [−418,347].
H5 B64 improved H5 B32 by 349.5 [8,704], but H10 B64 exceeded H5 B64 by
only 6.3 [−324,318]. H10 B32 versus H5 B32 gained 164 [−110,452].
Exploration reward, zero value, H5 B32 scored 1618.9 / 66.63 ms, compared
with matched native/zero mean 1351.1. Difference +267.8 [−105,626].
Exploration used current defaults, including inactivity=300. No alternative
coefficient fitting was performed. Intervals use 10000 paired percentile
bootstrap draws, default_rng(42), with no correction for multiple comparisons.
Nominal work H5B64 and H10B32 is matched, but neural calls and measured costs
differ. These ten reused seeds and one checkpoint cannot establish superiority.

The diagnostic sampled turns 0/50/200 along direct PPO on each seed (30
states, including repeated initial states). H5 B32 native/critic MC disagreed
with PPO 14 times, including 11 with PPO action probability above .9. Median
short-search predicted advantage of overrides was 5.05 points. Independent
H50 B64 zero-bootstrap PPO WAM continuations favored the override in 6/14
cases and PPO in 8/14. Their mean/median override advantage was +8.73/−4.28.
This provides mixed evidence on overrides. Long rollouts have model and
sampling errors and omit the post-H50 tail. Critic-to-finite-return differences
are not a calibration error estimate. The diagnostic evaluates PPO-visited
roots only, not uniform-rollout leaves, and has no Berkeley counterfactual
continuations. It does not establish that overrides or critic errors cause
the episode-score gaps. Longer horizon did not yield an economical gain at
B64 on this pilot. Larger budget reduced the observed gap, at substantial cost.

## Provisional — food-based configuration comparison

Per user instruction, selection now uses mean fraction of ordinary food
pellets collected, excluding capsules, with score/wins/cost secondary. Source
hybrid_planning/food-sweep/ (settings.json, episodes.jsonl, summary.json,
comparisons.json, status.json), script food_sweep.py. All 100 episodes across
ten configurations completed as losses. Each starts with 229 pellets in
Berkeley originalClassic, 1000-turn limit, seeds 0–9, planning offset100000,
gamma .99, one CPU thread. PPO/hybrids use the same H=2 checkpoint. These
are reused development seeds and results remain conditional on this checkpoint.

Mean pellets / fraction percent / ms per decision, in descending food rank:
direct PPO 191.1 / 83.45 / .92; hybrid Shooting H5B32 repeats2 185.0 / 80.79 /
62.66; hybrid MC H10B32 native/critic 167.0 / 72.93 / 154.13; hybrid MC H5B32
exploration/zero 167.0 / 72.93 / 68.52; hybrid MC H5B32 native/critic 161.5 /
70.52 / 74.08; hybrid MC H5B64 native/critic 155.7 / 67.99 / 135.78; uniform
CEM H5B192 exploration/zero (two iterations, repeats1) 143.9 / 62.84 / 23.34;
uniform MC H5B192 native/zero 92.9 / 40.57 / 15.06; uniform MC H5B32
native/zero 72.8 / 31.79 / 8.88; uniform MC H5B192 exploration/zero 71.0 /
31.00 / 16.82. All hybrid rollouts use stochastic PPO. CEM uses its proposal.
The two 167.0 means tie despite floating-point differences in fraction means.

Shooting versus PPO mean food gap −6.1 pellets, exploratory 95% paired
percentile bootstrap interval [−17.2,6.2], 4/10 better and one tie. H5B64 MC
versus H5B32 food difference −5.8 [−31.3,19.9]. Earlier score gains from
larger B therefore do not establish greater food collection. Score decomposition
for these all-loss episodes is 10*food + ghost_reward − turns −500. Larger-B
MC's mean ghost reward rose from 760 to1120 while food fell by5.8. Exploration
uniform MC versus native H5B192 changed food by −21.9 [−44.3,−.2]. Bootstrap
uses 10000 paired draws, default_rng(42), no multiplicity correction. This
small selected comparison does not establish a general reward ranking or
held-out superiority. Food logging was verified against Berkeley getNumFood().

## Provisional — Shooting horizon and repeats sensitivity

Source hybrid_planning/shooting-study/ (settings, episodes, summary,
comparisons and status JSON files), script run_shooting_study.py. All30 new
Berkeley originalClassic episodes completed as losses, ten development seeds
0–9 per configuration. Native reward, stochastic H=2 PPO actor and native
critic, gamma.99, planning offset100000, one CPU thread, 1000-turn limit.
Sixteen candidate sequences per decision throughout. H10B32R2 collected
187.6/229 pellets (81.92%) at104.47ms/decision; H5B64R4 collected183.8
(80.26%) at72.93ms; H10B64R4 collected185.1 (80.83%) at117.09ms. Reused
H5B32R2 baseline collected185.0 (80.79%) at62.66ms, versus direct PPO191.1
(83.45%) at.92ms. Paired pellet changes versus baseline were +2.6 [−3.4,9.8],
−1.2 [−15.6,14.1], and +.1 [−11.4,12.2] respectively. H10B32R2 versus PPO
was −3.5 pellets [−14.2,7.7]. Each new configuration exceeded PPO food on4/10
seeds. Intervals use10000 paired percentile bootstrap draws, default_rng(42),
without multiplicity correction. Neither increased horizon nor repeated
realizations established a food improvement on this small reused sample.
H10B32R2 has the best observed Shooting mean, with additional cost. Single
checkpoint and development-seed selection limit inference. No held-out run.

## Provisional — Shooting larger candidate budgets at H10 repeats4

Source hybrid_planning/shooting-budget-study/ (settings, episodes, summary,
comparisons and status JSON files), run_shooting_study.py --larger-budget.
All20 new Berkeley originalClassic episodes completed as losses, ten seeds
0–9 per budget, native reward, stochastic H=2 PPO actor and critic, gamma.99,
planning offset100000, one CPU thread and 1000-turn limit. B128 evaluates32
candidates with4 realizations each, collecting192.5/229 food (84.06%) at
220.89ms/decision, mean score1843.5. B256 evaluates64 candidates, collecting
185.4 (80.96%) at440.99ms, mean score1824.8. Prior B64 collected185.1
(80.83%) at117.09ms; direct PPO191.1 (83.45%) at.92ms. B128 exceeded PPO
food on7/10 seeds, mean paired difference +1.4 pellets [−8.1,10.1]. Relative
to B64, B128 gained7.4 [.5,15.4], better on8 seeds and tied on1. B256 versus
B128 changed food by−7.1 [−20.8,8.1]. Intervals are exploratory10000-draw
paired percentile bootstraps, default_rng(42), no multiplicity correction.
No monotonic budget improvement or advantage over PPO is established.
B128 has the highest observed hybrid mean so far but about239 times PPO's
measured decision cost. Selection across repeated studies on these same ten
seeds limits generalization. A frozen comparison on fresh seeds is needed
before claiming improvement. No held-out run or fitted critic calibration.
