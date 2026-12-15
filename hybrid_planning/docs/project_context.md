# Hybrid handoff

Codex owns the integration on feature/hybrid-planning. Sampling c12eea5 and
PPO c229954 share the sampling environment. The evaluator accepts an optional
planner factory and Berkeley seed. Existing CLI defaults are preserved.
See README for commands.

The user supplied all four PPO assets. H=2 checkpoint provenance and its
SHA-256 are in checkpoint.json. It restores gamma .99, reward_scale .01,
11 input planes, upscale 3, and two future-action offsets. All 21 targeted
tests pass including batched release inference and the published Berkeley
seed-1000 outcome (2804 points, 296 turns). Source archive copies within
hybrid_planning were removed at the user's request.

Uniform MC development measurements are in uniform.jsonl. Trained smoke
measurements use seed 0, with diagnostics in decisions/. run_pilot.py runs
seeds 1–9 independently, records pilot.log and pilot-status.json, combines
all episodes into trained-pilot.jsonl and writes pilot-summary.jsonl.
The script refuses to overwrite results. Do not select settings before
reviewing the completed pilot and death diagnostics. Horizon selection,
strong sampling baseline comparisons and held-out evaluation remain pending.

The pilot completed with 60 matched losses. See pilot-summary.jsonl and
sampling/docs/scientific_content.md in the repository. Direct PPO led all
MC variants. Inspect earlier action rankings before increasing search cost.

The next requested experiment interprets “ecs with pro” as CEM with PPO.
run_search_pilot.py tests Shooting with stochastic PPO and critic, and CEM
with its categorical proposal and PPO critic. Both use H5 B32 repeats=2,
native rewards, seeds 0–9 and planning offset 100000 on one CPU thread.
Repeats=2 reduces selection on single lucky trajectories. CEM uses two
iterations with eight candidate sequences per iteration and two realizations.
Outputs and completion/failure status are in search-pilot/. The comparison
reuses direct PPO episodes from trained-pilot.jsonl. Calibration is deferred.

search-pilot/status.json reports success. All 20 new episodes were losses.
Shooting/PPO/critic mean 1744.2, 61.95 ms/decision. CEM/critic mean −102.9,
28.39 ms/decision. Direct PPO mean 1883.7, 1.11 ms/decision. Shooting's paired
PPO gap was −139.5 [−343,92]. These ten development seeds give no established
improvement. Scientific notes contain the full conditions and limitations.

User requested disagreement diagnostics, larger MC horizons/budgets, and
exploration rewards. run_mc_study.py runs H5/B64, H10/B32 and H10/B64 with
stochastic PPO and native critic, plus H5/B32 exploration with stochastic PPO
and zero value. Existing native/zero episodes provide the reward control.
Both larger H and B are tested independently before their combination.
Exploration uses the existing coefficients, including inactivity=300.

The diagnostic follows direct PPO in Berkeley on seeds 0–9, samples turns
0/50/200 if reached, logs PPO probabilities and short MC action values,
and independently reevaluates action rankings with H50 B64 stochastic PPO
and zero bootstrap in WAM. It also compares root critic predictions with
finite H50 stochastic-policy returns. This reference has sampling error,
model error and omitted tail return. It is not ground truth or a complete
critic calibration. Counterfactual Berkeley continuations are not implemented.
The diagnostic does not change executed PPO actions or share evaluation RNG.
Study outputs, logs and failure/completion status go to mc-study/.

mc-study/status.json reports success. All 40 new episodes were losses.
H5B64 and H10B64 native/critic means 1866.0 and 1872.3 approached direct
PPO 1883.7 at 138 and 282 ms/decision. Exploration/zero H5B32 mean 1618.9
versus native/zero 1351.1, with uncertain paired gain. See analysis.json for
paired intervals and diagnostic counts. MC overrode PPO on 14/30 sampled
PPO-visited roots, 11 at actor confidence above .9. Independent finite H50
WAM estimates favored 6 overrides and opposed 8. This does not establish
critic calibration or counterfactual Berkeley improvement. Scientific notes
record limitations. No held-out run or fitted calibration has been performed.
