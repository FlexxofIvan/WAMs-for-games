# Scientific observations

All entries below are provisional agent-generated observations awaiting user review.

## First CPU preview, development seeds 10 and 11

The real ppo-h2.pt checkpoint and originalClassic Berkeley execution were used.
Source episodes had a 1,000-turn cap. PPO food fractions were 0.8646 and 0.7031
with losses at turns 365 and 274. Random food fractions were 0.0524 and 0.0349
with losses at turns 95 and 71. These are two inspected development seeds,
with no uncertainty claim. They are separate from the 120-turn planner previews.

The risk diagnostic evaluated four early-stage roots with eight continuations
per legal action, three policies and both backends. It retained 624 individual
simulated trajectories and 17,977 transitions. At H=30, 11/39 WAM root/action/policy
estimates and 10/39 Berkeley estimates had at least one sampled loss. These
counts measure observed samples, not calibration accuracy or unavoidable loss.
All prefix death counts were monotone with constant supported denominators.
Eight replicas have low precision. Source-controller chosen-action curves and
per-estimate Wilson intervals are available in the figures.

The baseline planner previews used H=5, B=16 and two seeds. Observed planning
latency was roughly 9–16 ms per real decision for WAM sampling and 69–72 ms
for Berkeley sampling on this CPU. Measured wall rates extrapolate to about
8–14 minutes per baseline WAM configuration, or 59–61 minutes per Berkeley
configuration, for 50 episodes each lasting 1,000 turns. A 40-root, 128-replica
diagnostic with the same continuation/backend mix projects to about 1.72 hours.
These linear projections depend on decision-state difficulty, early termination,
root legal-action support and implementation overhead. They do not predict
optimized batched GPU performance or costs at larger H/B without remeasurement.

There were 58 planner previews, with 25 losses and 33 time-limit truncations,
and no wins. Their reward/value differences are exploratory. Two seeds and
120-turn censoring do not support ranking configurations or causal claims.
No final configuration was selected.

Provenance is runs/first-checks-20261215-001. Raw records, exact profiles, code
snapshots, checkpoint SHA256, hardware and audits are retained there. Figure
sources and runtime tables are in its figures directory. requirements_checks.csv
records the analyses and scientific acceptance points still unsupported.

## Short hypothesis jobs, provisional review

At the first completed-job review, risk_horizon, native_caution,
reward_components, food_attraction and position_depth had completed successfully.
The source is runs/short-hypotheses-20261215-001. Figures, source tables and
numeric audits are in review-001/. The analyses use development seeds and
5,000 pointwise bootstrap resamples with analysis seed 4141. Intervals are
exploratory and are not adjusted for the many comparisons.

The risk job retained 9,600 continuations in 300 action-conditioned tasks across
16 roots, with 32 continuations per action/backend/policy. PPO roots span four
food stages, while random roots only support the earliest stage. Risk-prefix,
denominator, sample-seed and saved-prefix consistency checks passed. Chosen-action
risk bands describe episode variation, with finite-sample Wilson intervals shown
separately for paired WAM/Berkeley estimates. Do not equate observed zero losses
with zero risk or compare source groups as though their state distributions match.

For native caution, 40 episodes used ten paired development seeds per configuration,
MC, B=16, uniform continuation, zero terminal value and gamma=1. All ended in loss.
Native mean food fraction fell from 30.87% at H=5 to 9.83% at H=20, a paired change
of -21.05 percentage points (pointwise bootstrap interval -29.00 to -12.93).
Mean episode length fell from 109.9 to 61.3 turns. Exploration mean food fraction
fell from 26.03% to 17.07%, and mean length fell from 172.4 to 97.8 turns.
These runs show poorer food collection and earlier death at H=20. They do not
establish excessive caution or identify its proposed causes. H*B work is unmatched,
the budget is small, and larger horizons/budgets could behave differently.

At fixed legacy positional value and equal food coefficient 1, nearest-food mean
collection was 38.73%, median-food 33.49%, and position-only 31.35%, over ten
development seeds each. These episode outcomes do not test regional food balance
or target switching. No winning food heuristic or positional depth was selected.

Candidate-repeat evaluation subsequently completed with 70 episode records.
At B=16, Shooting mean food fractions for R=1/2/4/8 were respectively
21.18%, 15.94%, 12.40% and 8.17%. Candidate counts were 16/8/4/2, so this
is a fixed-budget allocation comparison. These outcomes do not show that
additional realizations are intrinsically harmful. Independent selection
reevaluation is still missing. Numeric trace audits passed.

Across the six completed jobs, all 270 planner episode records ended in loss.
Baselines are repeated across jobs with the same development seeds, so these
are not 270 independent seed trials. No final configuration was selected.

## Actor/critic job, provisional

The final job completed in 231.6 seconds with eight development seeds (10–17).
It evaluated four native MC variants at H=5, B=16, with WAM sampling and Berkeley
execution, and reused eight matched direct greedy PPO source episodes. All
32 MC episodes and eight PPO references ended in loss. Trace, score, legal-action
and matched-seed audits passed.

Mean ordinary food percentages were uniform/zero 32.81%, PPO/zero 68.67%,
uniform/critic 16.10%, PPO/critic 53.71%, and direct greedy PPO 80.84%.
Mean inference/planning latencies were respectively 8.69, 40.78, 15.43, 44.88
and 1.14 ms per decision. These descriptive results do not establish a final
ranking or general actor/critic benefit.

An important limitation is that planner gamma was 1 while the checkpoint critic
was trained at gamma=0.99. The reward-scale correction (0.01) is implemented,
but discount mismatch remains. A matched-discount rerun is needed before
interpreting the critic comparisons as a clean test of its contribution.

Supplemental summary, factorial effects, paired PPO contrasts and performance
versus latency figures are in review-001/actor_critic under the queue directory.
Pointwise 95% bootstrap intervals use 5,000 resamples with analysis seed 4141.
Raw source tables and exact plotting scripts are retained. The final review
contains 25 PNG figures and their PDF/SVG versions across all seven jobs.

## Reward-component extension, provisional

The extension in runs/reward-components-extension-001 completed 90 new episodes
on seeds 20–29, then pooled them with seeds 10–19. There are now 20 paired
development seeds per setting and 180 records across nine settings. Ninety
original input hashes were verified unchanged. Numeric trace audits passed.
All records ended in loss.

At MC H=5, B=16, uniform continuation, zero tail and gamma=1, removing the
exploration objective's early-death penalty changed mean food by -19.72
percentage points (pointwise paired-bootstrap interval -26.05 to -14.21).
Removing its food reward changed food by -8.60 points (-15.63 to -2.75).
The inactivity removal estimate was +5.39 points (-4.30 to +14.48), and native
turn-cost removal was -0.55 points (-3.14 to +1.31). These latter comparisons
remain inconclusive. Win-reward removal produced no observed food difference.

Intervals use 5,000 bootstrap resamples with analysis seed 4141. They are
exploratory, unadjusted for multiple comparisons, and specific to the small
budget and short rollout horizon. These results do not establish natural
earlier-death preference or identify intent. Combined figures and source
tables are in combined/reward_components/figures under the extension directory.

## Remaining-food centroid dispersion, provisional

At the user's request, scripts/plot_food_dispersion.py calculated radial RMS
distance of ordinary pellets from their remaining-food centroid. This uses
Euclidean grid-cell coordinates and excludes capsules. It is not maze-distance
dispersion. “None” retains the same legacy positional value and omits food
attraction. The completed food extension supplies 40 paired development seeds
(10–49), with 120 episodes total.

The initial RMS is 11.524852 cells for every episode. Time and food-progress
curves, their source tables, exact settings and the plotting script are saved
in runs/food-dispersion-001. Episode support is displayed explicitly and falls
quickly at late turns/high food fractions. For example, 50% collection is supported
by only two position-only, four median and eight nearest episodes. Apparent
late-time increases can reflect changing survivor composition. No superiority
claim follows from these curves. Bootstrap bands are pointwise, exploratory,
and shown only with at least five contributing episodes.

## PPO-source WAM risk and zero-estimate filtering, provisional

The risk sample was extended to 30 unique PPO-source roots with 50 WAM
continuations per PPO-selected action and policy. A two-panel sensitivity
figure compares the original root-averaged estimates with means after dropping
root estimates whose sampled death probability is zero at that horizon. At
H=30, uniform continuation changes from 0.413 (95% episode-bootstrap interval
0.263–0.567; 30 roots) to 0.653 (0.476–0.811; 19 retained roots). Stochastic
continuation changes from 0.095 (0.028–0.189; 30 roots) to 0.286
(0.114–0.490; 10 roots), and greedy continuation from 0.093 (0.028–0.174;
30 roots) to 0.348 (0.173–0.540; 8 roots).

The filtered panel is conditional on observing at least one death among 50
rollouts and changes its root set by policy and horizon. It therefore is not
an unconditional risk estimate; filtering zeros predictably increases the
mean. Its purpose is to show sensitivity to finite-sample zero estimates.
Intervals bootstrap retained root estimates and do not include separate
within-root sampling uncertainty. Figure, support counts and source data are
under runs/ppo-wam-risk-extension-20-002/figures; the plot is
runs/ppo-wam-risk-extension-20-002/figures/risk_horizon_zero_exclusion_comparison.png.

### Provisional agent finding — completed-controller performance and cost overview (2026-12-16)

In the completed originalClassic development data (Berkeley execution, 1,000-turn cap), direct greedy PPO has mean native score 1828.96 and recorded mean decision time 1.10 ms over 28 seeds. MC with stochastic PPO continuation and zero terminal value has mean native score 1399.43 and 42.22 ms over the same 28 seeds. MC with stochastic PPO continuation plus the critic has mean score 1089.71 and 47.90 ms over those seeds. Planners use WAM, H=5, B=16; CPU execution uses one thread. Timing is averaged per episode after dividing total decision latency by episode turns.

These are descriptive point estimates, not evidence that added planning always reduces performance. The controller overview covers 24 configurations and 1,042 deduplicated episodes, with unequal support across groups; a companion plot uses common seeds 10–19 for every group. Timing was recorded across historical runs with varying load, excludes environment stepping and file writes, and is not a controlled benchmark. Planner gamma=1 versus critic checkpoint gamma=0.99 limits interpretation of critic comparisons. Pointwise bootstrap intervals quantify episode sampling variation, not all timing uncertainty. Provenance and uncertainty bounds: runs/model-cost-comparison-001/{all_available_statistics.csv,matched_seed_statistics.csv,audit.json,episodes.csv}; figures are in that parent directory. Generated by scripts/plot_model_cost_comparison.py. User review pending.

### Provisional agent finding — paired actor/critic food differences (2026-12-16)

For the 28 matched development seeds 10–37, relative to uniform-continuation MC with zero terminal value, mean food collection changes are +41.47 percentage points for PPO continuation with zero terminal value (pointwise 95% bootstrap interval 33.22–48.94), −6.13 for uniform continuation with the critic (−13.27–0.84), +25.05 for PPO continuation with the critic (14.11–36.10), and +53.57 for direct greedy PPO (48.14–59.23). Conditions are originalClassic, Berkeley execution, 1,000-turn cap, WAM planning H=5/B=16 where applicable. These are exploratory paired estimates from existing episodes, with 5,000 bootstrap replicates and seed 4141. Intervals are pointwise without multiplicity adjustment. Previously inspected development seeds and planner gamma=1 versus critic training gamma=0.99 limit generalization and critic interpretation. Source episodes are runs/selected-extensions-001/actor_critic/episodes.csv; statistics and figure are under runs/selected-style-002/actor_critic, generated by scripts/style_selected_figures.py. No new simulations. User review pending.

### Provisional agent finding — CEM nearest-food and waiting-cost comparison

In runs/cem-food-wait-001, CEM on originalClassic with WAM H5 B192, two iterations, elite fraction 1/3, smoothing 0.7, R1, gamma 1 reproduced all 20 archived development seeds 0–19 from ../sampling/results/mc_cem_h5_20261214_023057. Mean score and food were 1134.8 and 54.85%. Removing the historical inactivity cost of 2 changed score by −534.25 [−999.66, −47.75] and food by −15.35 percentage points [−28.12, −1.48]. Adding the existing nearest-food value alone gave 826.7 and 49.39%, both changes 669.15 and 40.37%. Both corresponding score and food intervals include zero for these two contrasts. All 80 episodes ended in loss. See statistics.csv and scripts/compare_cem_food.py for paired percentile intervals (10,000 resamples, seed 42, pointwise 95%, no multiple-testing correction).

The earlier MC finding concerns removing a 300-point cost with different death cost and budget. The nearest-food heuristic here includes position weight 10 plus food weight 1 against zero terminal value. The earlier food comparison used position alone as reference. These data cannot isolate a planner-specific mechanism or the pure distance term. User review pending.
