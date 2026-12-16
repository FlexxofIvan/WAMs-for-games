# Ablation study handoff

## Current state · 2026-12-16

This section supersedes older job status notes below. The user stopped the
continuation job. **Do not restart without a new request.** Preserve all
results, use fresh output directories and omit outcomes plots. Use
`../.venv/bin/python` from `ablation_study/`. Read goals.md and AGENTS.md.

- `runs/listed-long-studies-20261216-001` has 536/720 risk tasks saved,
  184 missing and 0/60 backend comparison episodes. Queue status is stale.
  The partial review predates the last six tasks. If requested, use
  `scripts/resume_listed_jobs.py` with that original source and a fresh output.
  It adds missing tasks through a symlink to the original data directory.
- Completed development studies under `runs/` include seven initial jobs
  (`short-hypotheses-20261215-001/review-001`), reward components and food
  attraction (40 seeds each), food dispersion, position weight 100 vs 10
  (10 seeds), and actor/critic (28 seeds, direct PPO only 8). Planner γ=1
  differs from critic training γ=0.99.
- Latest complete risk figures are in `runs/ppo-wam-risk-extension-20-002/figures`.
  Thirty PPO trajectories, one chosen action each, 50 WAM rollouts per policy.
  The added 20 use the first state in a selected food stage, whereas the first
  10 used hash ordering within stage. The zero-exclusion panel conditions on
  observed deaths separately by horizon and policy.
- See docs/scientific_content.md for provisional findings. Remaining work
  includes natural earlier-death cases, waiting and loop metrics, food target
  switching, ghost hunting, matched-work comparisons and GPU validation.

Work on feature/ablation-study, based on feature/hybrid-planning commit
c4f6b8442219611a4feeffe437ce5558131a9847. Scope and scientific acceptance are
defined in goals.md. Existing results have been preserved. No final campaign,
training, commit or push has been performed.

## Implemented interfaces

- scripts/study.py exposes inspect, collect, bank, risk, evaluate, summarize,
  mine, replay, campaign, merge and benchmark. --config accepts explicit JSON
  profiles, and --checkpoint selects PPO. CPU/CUDA selection is explicit.
- environment.py records Berkeley food, capsule and capture events at each
  agent transition and provides exact game/RNG/time snapshots.
- backends.py provides grouped independent Berkeley replicas. agents.py binds
  existing MC/Shooting/CEM algorithms to WAM or Berkeley without duplicating them.
  Planning isolates the global Torch RNG and respects remaining episode time.
- collection.py saves PPO/random episodes, observations, trusted pickle snapshots
  and decision JSONL, then selects bounded ordinary roots.
- experiments.py saves risk prefixes, native score/food, first loss times and
  planning work. Evaluation streams full decisions for both sampling backends.
- objectives.py exposes diagnostic native turn-cost removal, existing exploration
  component overrides, matched-weight nearest/median food values, legacy position
  value and normalized log walk counts at depth 3/4/5.
- storage.py publishes JSON through fsync and atomic exclusive linking.
  Scientific identity excludes execution hardware. Concurrent writers to one
  output directory are unsupported.
- artifacts.py exports basic summaries, native-turn-cost streak candidates and
  bounded schematic GIFs. preview.py exports preliminary comparisons and costs.

## Executed first checks

scripts/first_checks.py ran the user-approved CPU preview in
runs/first-checks-20261215-001. It used the real ppo-h2.pt checkpoint,
development seeds 10 and 11, four source episodes with a 1,000-turn limit,
four roots, eight replicas per legal action, three continuations and both
sampling backends. Planner previews were capped at 120 turns.

The run completed in about 166 seconds. It produced 58 planner episodes,
78 risk tasks, 624 simulated continuations and 17,977 simulated transitions.
Ten unit tests passed and four full scientific completion tests were skipped.
Numeric audits verified all source traces and planner traces, legal actions,
native scores, event/work totals, outcome/time limits, risk-prefix monotonicity,
denominators and distinct replica seeds. Preview outcomes were 25 losses and
33 time-limit truncations, with no wins. Truncation is separate from loss.

The run directory contains exact profiles, code snapshots/hashes, checkpoint
provenance, hardware, logs, status, stage timings, numeric audits, clips,
requirements_checks.csv and artifact_index.json. Its figures directory contains
PDF/SVG/PNG plus source tables and runtime projections. Projections assume the
current serial CPU implementation and similar per-turn work, not optimized
parallel or GPU execution. See scientific_content.md for provisional observations.

## Remaining limitations and priorities

- Root selection currently favors early food stages. This run's four roots
  cannot support late-stage risk or representative maze-wide conclusions.
- Two episode seeds and eight diagnostic replicas provide very limited precision.
  Calibration shows per-estimate Wilson intervals, not a population guarantee.
- Risk is serial per replica. CPU process parallelism, diagnostic batching,
  effective chunk controls and CUDA validation remain unfinished.
- Final manifest schemas and the four broad completion checks remain incomplete.
  Resume/shard integration needs stronger tests and task locking.
- Selection optimism, independent candidate reevaluation, matched-work studies,
  maze-distance spatial analyses and episode-bootstrap effects are unfinished.
- Ghost-hunting detection, reviewed galleries and MP4 event overlays are missing.
  Capture recording itself is implemented and tested.
- The 120-turn planner results cannot be compared directly with uncapped source
  PPO episode outcomes. Native-critic transfer remains an approximation.
- Existing native turn-cost streak mining does not establish waiting intent.
  No natural early-death preference or purposeful ghost hunting has been established.
- The full scientific campaign remains unrun. Freeze profiles and finish these
  gaps before final evaluation. Preserve the current preview and use a new
  output directory for changed scientific settings.

## Completed short hypothesis jobs

The user authorized jobs below 20 minutes individually, with sequential execution.
scripts/run_short_jobs.py completed all seven jobs successfully. Queue
directory is runs/short-hypotheses-20261215-001. Read queue_status.json and the
parent short-hypotheses-20261215-001.log for progress. Each job has profile.json,
job.log, data, figures and completion/failure status. The supervisor enforces a
19-minute per-job limit, retaining completed task files and interrupted traces.
Do not start a duplicate queue or overwrite these outputs.

All seven jobs completed below the per-job limit. Initial measured-rate estimates were risk_horizon 10.3 minutes,
native_caution 13.9, reward_components 14.0, food_attraction 5.0,
position_depth 8.1, candidate_repeats 13.9 and actor_critic 15.2.
These estimates total about 80 minutes sequentially. Evaluation jobs use a
1,000-turn limit and development seeds 10 onward. Most have 10 seeds, with
8 for actor/critic. Risk uses 16 roots and 32 replicas per legal action under
three continuation policies and both backends. Other comparisons use WAM
planning and Berkeley execution. Actor/critic plots reuse matched greedy PPO
source episodes from the risk job when available.

New root selection rotates food-stage priority across episodes to avoid the
previous early-stage-only preference. Within each stage, root hash order is
fixed independently of outcomes. A synthetic test checks rotation and absence
of unsupported random late stages. Eleven unit tests passed, with four broad
scientific completion checks still skipped. A three-turn independent worker
and its figure export also passed before launching the queue.

On completion, inspect queue and individual statuses, audit records, compare
actual timings with projections and review plots. Time-limited or failed jobs
must be reported as incomplete. None of these jobs resolves the missing spatial,
selection-optimism or reviewed behavior analyses automatically.

## Completed-job figure review

scripts/review_completed_jobs.py audits completed job records and writes
review-001/ under the active queue directory, preserving original results.
Current reviewed jobs are risk_horizon (300 tasks, 9,600 trajectories),
native_caution (40 episodes), reward_components (80 own episodes plus ten
imported native references), food_attraction (30 episodes) and position_depth
(50 episodes). Numeric audits passed. PNG/PDF/SVG figures and source CSV tables
include paired-seed effects, outcome counts, risk curves, Wilson calibration
plots and illustrative action/horizon heatmaps.

See review-001/README.md and docs/scientific_content.md for interpretation limits.
Risk bands currently reflect between-episode variation, with within-root Monte
Carlo uncertainty shown separately. No final configuration was selected.

Candidate_repeats also completed and was reviewed, adding 70 audited episode
records. There are now six reviewed jobs and 270 own planner records across
them, with repeated baselines sharing development seeds. All these planner
records ended in loss. The actor/critic job subsequently completed in 231.6 seconds.
The root review README links all six figure sets and describes limitations.


## Final figure handoff

All seven jobs are reviewed. The review now includes 25 PNG figures with PDF/SVG
versions and underlying CSV tables. See review-001/README.md and
final_artifact_index.json. The actor/critic supplement uses 32 MC episodes and
eight matched PPO source references. Its supplemental trace/score/seed audit
passed. scripts/plot_actor_critic.py reproduces the four additional figures.

A discount mismatch was found during review: the planner used gamma=1 but the
critic checkpoint used gamma=0.99. The new actor/critic figures visibly flag this
limitation. Matched-discount validation remains pending. No new experiments were
launched during figure generation and no original results were overwritten.

## Reward-component extension

The user requested additional reward-component seeds with existing results
preserved, and disabled future outcome plots. The review generator now retains
outcome counts in CSV without producing outcome figures.

scripts/extend_reward_components.py completed seeds 20–29 in
runs/reward-components-extension-001. It evaluates eight existing reward settings
plus the matched native baseline (90 new episodes). After collection it will pool
the original seeds 10–19 with the additions, audit and plot 180 records across
20 paired development seeds per setting. Original records are read only and their
hashes are checked after plotting. The log is the sibling
reward-components-extension-001.log. Inspect result.json or failure.json when done.
No new results have been claimed yet.

The extension completed successfully with 90 new episodes and 180 pooled records.
Every setting has exactly seeds 10–29. All 90 original record hashes remain
unchanged. Combined numeric audits passed, and the two combined figures
(PNG/PDF/SVG) are in combined/reward_components/figures. No outcomes plot was
generated. See the extension README for control definitions and interval limits.

A second reward-component extension is running seeds 30–49 in
runs/reward-components-extension-002. It adds 180 episodes across nine settings,
then combines them with the existing seeds 10–29 for 360 records and 40 paired
seeds per setting. The generalized extension script accepts --count and either
an original queue or a prior combined dataset. Original inputs remain read only.
Inspect reward-components-extension-002.log and result.json/failure.json before
claiming completion. Outcomes plots remain disabled.

## Active longer development pilots

The user authorized longer additional tests. scripts/start_longer_pilots.py
started a sequential CPU queue in runs/longer-pilots-20261216-001.
The risk job is running; actor/critic and backend-reference jobs follow.
Each job has a two-hour limit, with partial outputs preserved on timeout.
No final campaign or training is launched. The earlier reward extension
completed successfully with 40 paired seeds per setting and 360 pooled records.

The new profiles are fixed before execution and use previously inspected
development-range seeds 50 onward. Risk collects 20 PPO plus 20 random
episodes, selects 32 roots and samples 128 replicas/action for all three
continuations and both backends. Its measured-rate estimate is about 71 minutes.
The actor/critic pilot uses ten paired seeds, H=10, B=128 and gamma=0.99
for all four native MC variants, matching the checkpoint discount.
The backend pilot uses eight paired seeds, native MC H=10, B=64, gamma=0.99,
uniform continuation and zero tail with WAM or Berkeley sampling.

Actor/critic and backend job estimates are rough, respectively about 60 and
80 minutes, with strong dependence on episode lengths and batching costs.
Comparing the new actor job directly with old jobs also changes H and B,
so it does not isolate a discount correction. Source greedy PPO references
can be reused from the preceding risk collection for matching seeds.

The queue writes exact profiles, both PPO and WAM checkpoint hashes, code
snapshots, progress, per-job logs, numeric outputs and automatic basic plots.
Outcomes plots remain disabled. Queue completion and timeout status handling
were tested, and larger WAM/Berkeley batches with the matched critic passed
bounded one-turn planning checks before launch. Check queue_status.json and
the parent longer-pilots-20261216-001.log before reporting completion.

The user stopped the longer pilot queue because its selection and expanded
settings did not match the intended studies from the earlier hypothesis table.
Execution session 27890 was interrupted successfully. Queue metadata is marked
stopped_by_user, with the original progress snapshot preserved separately.
Forty source episodes, the saved root bank and completed risk tasks are retained.
Actor/critic and backend-reference jobs did not start. No replacement queue
has been launched. Clarify the intended listed studies/settings before restarting.

The user clarified and authorized starting the two remaining longer studies
from the original hypothesis table. scripts/start_listed_jobs.py is running
runs/listed-long-studies-20261216-001 sequentially on CPU. Risk uses 40 roots,
128 continuations per action, all three continuations and both backends. It
reuses the 40 saved source episodes from the stopped pilot through a source
link, after validating source settings and seed completeness. Old root banks
and partial risk tasks are preserved separately. The second job compares
MC/Shooting/CEM with WAM/Berkeley sampling at H=5, B=16, gamma=1, uniform
continuation, zero tail and ten paired development seeds 50–59. Risk source
seeds are 50–69. No larger-budget or corrected-critic job is restarted.
The approximate runtimes are 1.7 hours and 42 minutes, respectively. Each job
has a three-hour ceiling retaining partial data. Check queue_status.json and
the parent listed-long-studies-20261216-001.log for actual completion.

A food-attraction extension is running concurrently in
runs/food-attraction-extension-001, adding seeds 20–49 for the original three
settings (position baseline, nearest and median). It adds 90 episodes and will
pool 120 records, with 40 paired development seeds per setting. The existing
food-attraction results are read only and hash checked. Combined figures will
be in combined/food_attraction/figures. Outcomes plots stay disabled.
The user requested higher priority if possible. The scheduler boost was
attempted and its actual outcome is recorded in scheduling.json. The extension
starts immediately rather than waiting behind risk; it uses one Torch thread.
The risk queue remains active and its results are preserved.

The food-attraction extension completed (90 new episodes, 120 pooled records,
40 paired seeds per setting). User-approved RMS distance from remaining-food
centroid was calculated offline by scripts/plot_food_dispersion.py.
Figures and source tables are in runs/food-dispersion-001. The metric is
Euclidean radial RMS over ordinary pellets, not per-coordinate RMSE or maze
distance. “None” retains the shared positional baseline. Curves show changing
episode counts, with pointwise bootstrap bands only at n>=5; no dead-episode
tails are filled. All initial RMS values match the common initial food map.

The user requested stronger position_depth weighting. A separate sensitivity
run is active in runs/position-depth-weight100-001 via
scripts/rerun_position_weight.py. It scales the coefficient from 10 to 100 for
the legacy positional value and normalized log-walk values at L=3/4/5, using
the same seeds 10–19 and unchanged MC H=5, B=16, native reward and zero food term.
The legacy coefficient scales both its restriction penalty and openness bonus;
the normalized function remains a positive positional value. Its default and
all old results are preserved. The legacy value factory now honors an explicit
position_weight, with default 10 unchanged. An all-free-cell float32 check
verifies tenfold scaling for all four variants before simulation.
The run adds 40 episodes, then combines them with the old 50 records for
side-by-side and paired weight-100-minus-10 figures. No outcomes plot is generated.
Read the sibling log and result.json/failure.json before claiming completion.

Actor/critic was extended separately in runs/actor-critic-extension-001 with
20 new seeds (18–37) across its four MC configurations. The 80 new episodes
combine with the original 32 to give 112 records over 28 paired seeds; old
input hashes verified unchanged. Combined performance and paired figures are
under combined/actor_critic/figures. The direct greedy PPO reference remains
the original eight seeds, so the pooled four-configuration figures should be
used for the expanded actor/critic comparison.

The WAM-only PPO-source risk plot was extended to 30 unique source trajectories.
The original ten use 50 continuations per PPO-selected action and continuation
policy. Twenty additional PPO trajectories (seeds 70–89) use the same setting;
the pooled figure and CSV sources are under
runs/ppo-wam-risk-extension-20-002/figures. Zero-death estimates are included.
Intervals bootstrap over trajectories, so the 30-root evidence remains
exploratory. Superseded all-action partial runs remain preserved in their
separate directories with cancellation metadata.

scripts/plot_zero_risk_comparison.py adds a two-panel sensitivity figure to
that directory. The right panel conditions on root estimates with nonzero
sampled death probability separately for every horizon and continuation
policy. It is a selected-root conditional mean, not an unconditional risk
curve; support counts are shown below the panels and stored in the CSV.

Position-depth weak-coefficient sensitivity runs are queued sequentially at 1 and 0.1 in runs/position-depth-weight1-001 and runs/position-depth-weight0.1-001. Each reuses seeds 10–19 and the original profile, adding 40 episodes over legacy and normalized L=3/4/5 variants. The coefficient scales the complete positional value. scripts/rerun_position_weight.py now accepts any finite positive coefficient and emits weak_minus_original comparisons below 10. Its all-free-cell scaling validation runs before each simulation. Check sibling logs and result.json/failure.json for completion before using outputs.

A focused L4 coefficient-1 versus off extension is running in runs/position-L4-weight1-vs-off-extension60-001, adding seeds 20–79 for position_L4_W1 and mc_base (120 new episodes). The existing paired seeds 10–19 are preserved in runs/position-L4-weight1-vs-off-source-001 with source hashes. The standard extension runner pools to 70 seeds per configuration and audits traces before producing performance and paired-effect figures. Read the sibling log and result.json/failure.json before claiming completion.

The focused L4 coefficient-1 versus off extension60 completed with 140 audited records over 70 paired seeds and unchanged prior inputs. A further 40 paired seeds (80–119, 80 new episodes) are running in runs/position-L4-weight1-vs-off-extension40-001, using the completed extension60 combined/position_depth as source. Expected pooled total is 110 paired seeds (220 records). Check its sibling log and result.json/failure.json before claiming completion.

Selected figure refresh is running via scripts/refresh_selected_extensions.py in runs/selected-extensions-001 (sibling log). Existing actor/critic planner results already cover seeds 10–37; the script adds only 20 missing direct greedy PPO references (18–37), audits and regenerates the five-group actor_critic_summary at 28 matched seeds, then installs it into runs/selected-figures-001. collection.collect now accepts optional profile source_controllers, defaulting to the previous PPO and random sources. plot_actor_critic.py now derives and validates its common seed set instead of requiring eight seeds. The planner gamma=1 versus critic training gamma=0.99 limitation remains explicit.

The same queue extends food attraction by 60 seeds (50–109) in runs/food-attraction-extension60-001, pooling to 100 paired seeds/model. After the standard trace audit it regenerates both selected performance/paired figures and the three-model Gaussian KDE, using a common normal-reference bandwidth per metric with n=100. Check result.json/failure.json and the log before claiming completion.

Position depth was removed from the selected folder at user request following the user assessment that its effect is absent or negative. This is a presentation choice, not a new quantitative finding. The prior selection is backed up in runs/selected-figures-before-update-001. Selected risk now uses uniform random and stochastic PPO, named ppo_risk_horizon, retaining full and positive-only panels. The new source is runs/ppo-stochastic-selected-risk-001; all 14 filtered statistics rows exactly match the original three-policy analysis. Selection follows user preference and does not establish superiority over greedy PPO. Both risk panels were visually inspected. Source paths and sampling details are in the selected folder README and sources.json.

The actor/critic refresh completed: all 140 records across five groups passed trace/score/legal-action checks, and the selected summary now shows 28 matched seeds. The regenerated summary and selected manifest were verified and the figure visually inspected. The queue has advanced to food-attraction seeds 50–109; that extension is still running.

The selected-extensions queue completed successfully: actor/critic summary uses 28 matched seeds across five groups, and food attraction now uses 100 seeds/model including the regenerated KDE. Selected-folder README and source manifest were consolidated and verified.

scripts/plot_model_cost_comparison.py generated runs/model-cost-comparison-001 and selected-figures-001/model_comparison. The all-available figure covers 24 configurations and 1,042 unique episodes; 118 overlapping copies were discarded only after verifying equal outcome/score/food/turns. The off baseline uses 110 seeds, direct PPO and actor/critic groups 28, search groups 30, food groups 100, reward groups 40, and long-horizon checks 10. Companion figure restricts all groups to identical seeds 10–19. The script audits every retained trace for action legality, score/latency sums, decision count, and food accounting. All checks passed, as did selected-source byte comparisons and environment/checkpoint profile agreement. Bootstrap: 5,000 replicates, seed 4141. Latency is an equal-weight episode mean of total action-selection time/turns in milliseconds, excluding environment stepping and file writes. Historical CPU loads vary; these are descriptive timing comparisons. Original figures were visually inspected. Source hashes, exact episode support, summary CSVs, and limitations are in that directory. Position-depth variants and tiny Berkeley-backend checks are excluded; their off baseline is reused.

Selected figure presentation was revised with scripts/style_selected_figures.py. Final derived outputs are runs/selected-style-002, installed into runs/selected-figures-001. Previous selection is archived in runs/selected-figures-before-style-001. Seven PNG/PDF/SVG figures replace nine: food-attraction and reward-component food_score_length/paired_effects pairs are combined as performance_and_paired_effects; actor_critic_summary now combines absolute outcomes and four paired changes against uniform/zero; KDE includes empirical cumulative distributions; risk includes endpoint percentages and retained-root counts; both model-cost overviews include numerical means and clearer labels/group dividers. No simulations or scientific parameter changes.

Validation passed for byte-identical copied source statistics, exact reuse of food/reward absolute and paired estimates and intervals, exact reproduction of all 15 actor-summary means and original bootstrap intervals, and independent actor paired-mean and 28-seed checks. KDE density unit conversion to percentage points was numerically validated. Original provenance and selected-source hashes were verified. All seven final figures were visually reviewed and layout issues corrected. New actor contrasts use 5,000 bootstrap replicates, seed 4141. Methodological limitations remain in figure notes and README. Figure source paths and input hashes are in selected sources.json/provenance.json, and tidy statistics accompany each combined figure.

Current selected-figure style follows the user’s hemoglobin project reference, replacing the prior design the user rejected. Reference scripts are under /home/roman/Projects/research/hemoglobin/07_long_trajectory (species Gaussian integrals and long/four-temperature comparisons), with representative cavity-wall scatter plots also inspected. Prefer conventional Matplotlib styling, centered regular-weight titles, black rectangular axes, light grids, restrained blue/orange colours, and capped error bars. Avoid oversized left-aligned headers, shaded rows, or numeric-value columns. The three combined study figures now use vertical episode scatter above horizontal paired effects; model overviews retain horizontal rows for 24 labels. Longer methodological notes stay in README.

Final outputs are runs/selected-style-hemoglobin-004, installed into runs/selected-figures-001. Previous selection is archived in runs/selected-figures-before-hemoglobin-style-001. All seven statistic tables are byte-identical to the previous style, copied-source hashes passed, and all seven revised layouts were visually inspected with final reward-label/footer corrections. No new simulations or scientific changes. Reproduction script remains scripts/style_selected_figures.py. The selected provenance records reference script paths and hashes.

CEM reproduction and ablation — runs/cem-food-wait-001. scripts/compare_cem_food.py uses sampling.run_episode with equal environment and planner seeds 0–19. The matched historical job is ../sampling/results/mc_cem_h5_20261214_023057. Its archived exploration costs were inactivity 2, turn 1 and loss 50 + 1000/dt. Current exploration defaults differ. All 20 baseline score, length and transition count checks passed. All 80 records passed the variant and food checks in scripts/plot_cem_food.py. Figures are under the run's figures/ directory. Eight concurrent CPU workers make latency unsuitable for comparison with prior single-job timings.

Exploration-only short rerun is running in runs/exploration-corrected-short-001 via scripts/rerun_exploration_short.py, with sibling log. Eight unique MC configurations over seeds 10–19 give 80 new episodes: exploration H5/H20 and six H5 reward removals, all B16. Base inactivity penalty is 2, fixed death penalty 50 and early-death coefficient 1000/dt. Removal overrides apply last, so removing early-death penalty retains fixed death 50. H5 is simulated once and shared across the horizon and component views. Native reward configurations and all other studies are excluded. Existing results are preserved. The runner automatically audits every trace and writes reward-component and horizon plots before result.json. Check result.json/failure.json before claiming completion.

The corrected exploration short run completed with 80 audited episodes over ten seeds/configuration. A 30-seed extension (20–49) is running through scripts/extend_corrected_exploration.py in runs/exploration-corrected-extension30-001, with sibling log. Expected addition is 240 episodes and pooled support is 40 seeds/configuration (320 unique episodes). Parameters remain waiting 2, death 50+1000/dt with designated removal overrides, B16. The extension runner validates all traces and hashes old inputs, then regenerates both study reviews through plot_studies in scripts/rerun_exploration_short.py. Check study_reviews_complete.json as well as result.json before claiming the entire extension and both plots completed.

The 30-seed corrected exploration extension completed with 320 audited episodes across 40 seeds/configuration and unchanged old input hashes. scripts/select_corrected_exploration.py installed the corrected reward-component combined figure and added exploration_horizon under runs/selected-figures-001. Previous selection is backed up in runs/selected-figures-before-corrected-exploration-001. Derived source figures and provenance are under runs/selected-corrected-exploration-001. The overall model-cost figures still describe the earlier settings, explicitly flagged in the selected README.
