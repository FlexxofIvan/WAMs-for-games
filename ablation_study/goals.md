# Goal: Pac-Man planning ablation and behavior study

Implement a reproducible testing pipeline for the existing sampling and hybrid planners. Produce interpretable plots, selected histograms, and annotated GIF/MP4 clips explaining performance, risk, food-collection strategy, and characteristic behavior. Make the same study runnable efficiently on CPU-only and CUDA machines.

This document records the user's selected scope. Implement the pipeline and run bounded validation; do not launch the full scientific campaign by default. Provide commands and estimated costs for the user to run it on the chosen machine. Scientific success does not require the hypotheses to hold or the hybrid to outperform PPO.

## 1. Branch, scope, and existing work

- Create `feature/ablation-study` from the current `feature/hybrid-planning` branch. The inspected baseline was `c4f6b8442219611a4feeffe437ce5558131a9847`; record the actual base commit. Inspect current changes before branching, preserve others' work, and use an isolated worktree if needed. Do not merge unrelated work, rewrite history, or push without instruction.
- Put the new study in `ablation_study/`, with this document at `ablation_study/goals.md`. Use a small package such as `src/pacman_ablation/`, thin scripts, explicit experiment configurations, targeted tests, and `docs/project_context.md`. Follow existing task-ownership conventions if present.
- Read applicable `AGENTS.md` instructions. Old instructions under `sampling/` and `hybrid_planning/` contain stale branch/folder restrictions. The user's explicit instruction to implement this study on a separate branch takes precedence for this task; do not stop to ask about those stale restrictions.
- Reuse `pacman_sampling` planners and rollout semantics, the PPO adapter, existing environment adapters, and headless rendering. Keep one implementation of each planning algorithm. Add only the shared hooks needed for backend selection, diagnostics, or batching; preserve existing defaults and entry points.
- Relevant starting points: `sampling/src/pacman_sampling/{planners,rollout,evaluation,rewards,position_value,simulator}.py`, `hybrid_planning/src/pacman_hybrid/{ppo,evaluation,demo,diagnostics}.py`, `src/pacman_wam/envs/{pacman,berkeley}.py`, `scripts/watch_ppo.py`, and `sampling/docs/scientific_content.md`.
- Inspect the checked-out implementations rather than trusting historical notes. In particular, current `PositionValue` includes an openness bonus beyond its older documented penalty formula; median and nearest-food values have different default scales; `visitation_decay` currently has decay 1; CEM uses its own proposal rather than the PPO actor; MC diagnostics retain only 15 real decisions; and `RolloutEnv` currently forces eager execution.
- Keep code minimal and readable, with blank lines between meaningful blocks. Avoid a general experiment framework, duplicated environments, excessive wrappers, or a full Cartesian sweep. Use one agent by default. Keep expensive experiments separate from fast automated checks.

## 2. Scientific conventions and priorities

An **execution environment** generates the actual episode. The **controller** chooses real actions. A **rollout backend** samples hypothetical futures from saved states. A **continuation policy** chooses actions after the first hypothetical move. Record these four roles separately.

Primary execution environment: original Berkeley Pac-Man, `originalClassic`, 1,000-turn limit. Primary outcome: fraction of ordinary food pellets collected, excluding capsules. Always retain native score, collected food count, and survival/episode length. Use win/loss/truncation flags to interpret length: a quick win differs from early death, and truncation is not death. Verify initial pellet count rather than hardcoding it as the only supported value.

| Priority | Study | Main deliverables |
|---|---|---|
| P0 | Shared pipeline and saved PPO/random trajectories | Reusable state bank, complete records, CPU/CUDA execution, resume |
| P0 | Death probability versus horizon | Risk curves for PPO/random state sources, calibration against real sampling |
| P0 | Learned versus real rollout sampling | Matched backend comparisons, prediction errors, performance/cost curves |
| P1 | Native-reward hiding and early-death preference | Controlled reward tests, trajectory measurements, explanatory clips |
| P1 | Median/nearest food and positional-value variants | Spatial strategy plots, food efficiency, annotated comparisons |
| P1 | Horizon, candidate budget, and repeated realizations | Small budget-allocation study, latency plots, selection optimism |
| P1 | Ghost-hunting examples | Detected and reviewed capsule-wait/capture clips with event overlays |
| P2 | Actor/critic contribution | Compact factorial comparison; histogram optional and lower priority |

Exclude the separate PPO-override/counterfactual-benefit study proposed earlier. Do not implement an analytic/oracle rollout backend in this task. Compare sampling from the trained WAM with sampling from the actual Berkeley environment. Do not retrain PPO or the world model.

## 3. Shared data and execution pipeline

Provide commands for the following operations; exact CLI spelling can follow the repository's style. Document executable commands after implementation, not just pseudocode:

1. Inspect/dry-run a study, list tasks and expected work, and report missing dependencies/checkpoints.
2. Collect actual Berkeley trajectories under direct greedy PPO and uniformly random legal actions. Save the original episodes and a bounded state-bank selection.
3. Estimate action-conditioned risks/returns from that state bank using WAM or Berkeley sampling.
4. Evaluate complete planner configurations in Berkeley, changing only specified ablation factors.
5. Summarize records and create figures without rerunning simulations.
6. Detect behavioral events and render selected clips from saved trajectories.
7. Resume or shard a study and combine results without duplicates or overwriting prior data.

Use a small number of explicit configuration files for smoke, pilot, and final profiles. Define development and fresh evaluation seeds in advance. Treat prior seeds 0–99 and published PPO seeds 1000–1099 as previously inspected rather than fresh. A configurable range such as 2000 onward is only fresh after checking available provenance. Tune on development data, freeze configurations before final evaluation, and never select the winning configuration from final results.

Suggested starting sizes, adjustable by explicit configuration: smoke 1–2 episodes and a few roots; pilot 10 episodes per selected configuration and 30–60 ordinary roots total, split across PPO/random sources; final 50 fresh episodes per frozen configuration, expandable to 100. For risk pilots start with about 128 independent continuations per evaluated action, then inspect uncertainty/cost. These are engineering defaults, not statistical guarantees. Root/replica experiments should be cheaper than repeatedly playing every expensive real-rollout planner to episode end.

Select ordinary roots reproducibly with an episode cap; sample across available food/episode stages. Random episodes are often short: report their actual support rather than inventing late-stage roots. Keep targeted event roots in a separately labeled diagnostic set. Avoid repeatedly counting identical reset states. Keep PPO and random sources separate in primary plots.

### Records and provenance

- Run manifest: configuration and schema version, source/base commits and dirty status, checkpoint checksums and inference settings, reward/value formulas and coefficients, environment/ghost settings, seed sets, backend, device, machine, package versions, thread/worker settings, precision, and task status.
- Episode record: execution environment, controller, rollout backend, all planner settings, initial/remaining/collected food and fraction, native score, episode turns, outcome, capsules consumed, ghosts captured, planning latency, active/allocated transitions, and run/task identifiers.
- Per-real-decision trace: turn, full observation or a lossless reference to it, legal mask, position/heading, action, score increment and cumulative score, food/capsule/capture events, ghost states/timers, target and positional values where applicable, actual planning work and latency. Stream full traces to disk, not a last-15-decision buffer.
- Diagnostic record: root/source episode, first action, continuation policy, backend, horizon, sample/death/win/truncation counts, death times, return samples or sufficient data for requested analyses, selected-candidate identifiers, and reward/terminal-value components. Preserve individual simulated death times so horizon curves can use prefixes.
- Native score, food, and survival/length must be present in every complete real or simulated trajectory record. Aggregate risk rows can reference the underlying trajectory records. Expose reward decomposition when testing reward hypotheses.
- Preserve raw numeric data behind every figure, seeds behind every clip, and a concise artifact index. Use compact binary arrays for observations and numeric traces plus JSON/JSONL/CSV metadata where appropriate. Avoid per-frame screenshots during collection.
- Flush completed episodes/root tasks incrementally. Resume based on stable task IDs including effective scientific configuration, checkpoint hash, root, and seeds. Reject incompatible resumes. Separate scientific task identity from recorded hardware so unfinished work can move machines. Preserve partial records and never silently append duplicates or overwrite completed results.

## 4. Death probability versus horizon

Estimate `p_H(s,a; pi, backend) = P(death within H turns | root s, first action a, then policy pi)` for every legal first action. Use continuations: uniform legal, stochastic PPO, and greedy PPO. Distinguish the controller that generated a root from the continuation policy used to evaluate it.

- Required root sources: actual Berkeley episodes controlled by PPO and by random legal actions. Optional planner-visited roots may be added after these work.
- Start with horizons `{1, 3, 5, 10, 15, 20, 30}`. Simulate once to the largest horizon and reuse prefixes for shorter ones, with a fixed per-action sample count. Do not let the continuation budget shrink as horizon grows in this diagnostic.
- Record cumulative death incidence, conditional death-time distributions, and uncertainty. Death is loss, not win or time-limit truncation. Cap by the available remaining episode horizon; omit unsupported longer-horizon estimates or handle censoring explicitly. Do not count unobserved future turns as survival.
- Primary curves use common roots within each root-source group. Plot risk for the source controller's chosen action and, optionally, all legal actions or the minimum estimated risk. If selecting a minimum-risk action from noisy samples, use independent evaluation before reporting its risk advantage.
- Average within each episode then across episodes; bootstrap source episodes rather than treating correlated roots as independent. Also show collection-stage strata where supported. Keep targeted failure-root plots descriptive and separate from representative averages.
- For a bounded subset, estimate the same probabilities through repeated real Berkeley continuations, with independent ghost RNG seeds and identical continuation-policy definitions. Produce WAM-predicted versus Berkeley-estimated risk plots, calibration bins with sample counts, and error versus horizon. Account for Monte Carlo uncertainty in both estimates.
- A zero observed count is not proof of zero risk. A 100% sample death fraction is not proof of unavoidable death. Include finite-sample intervals where relevant. PPO softmax confidence is not a death probability.

Required figures: risk-versus-horizon panels for PPO/random roots; continuation-policy comparison; one action-by-horizon heatmap; learned-versus-real risk comparison. Death-aligned plots are useful secondary figures and must be labeled as conditioned on eventual loss.

## 5. Sampling from learned versus actual environment

Implement a small common rollout-backend contract providing the operations the existing rollout engine requires: initialize from saved roots, obtain legal actions, step batched or grouped actions, return state/native reward/termination/truncation/event information, and close. Keep planner selection and objective formulas shared.

- WAM backend: existing trained simulator, batched on CPU or CUDA.
- Berkeley backend: actual game transitions and ghost policy, with independent RNG per replica. CPU dynamics are expected; batch PPO inference on the selected inference device when profitable. Do not promise CUDA acceleration of the Python game itself.
- Use `BerkeleyEnv.set_state` carefully: it reconstructs a nonterminal observation but resets elapsed time and score. Explicitly restore/track remaining episode steps and compute continuation score as reward increments. For exact episode replay/resume, preserve full game snapshot and RNG state when necessary rather than assuming an observation-only reset reproduces the past.
- Verify position/direction, food, capsules, scared timers, collision, capture, win, and truncation semantics. Track capture events from actual transitions, including immediate respawn; do not infer them only from net ghost position changes. Retain all events within a turn.
- Respect the same first action, continuation policy, objective, discount, terminal value, candidate/repeat semantics, and stochastic budget when comparing backends. Shared repeated candidates must remain well-defined when representative states diverge. Document limitations rather than silently changing the algorithm.
- Different simulators need not produce identical paths from equal integer seeds. Compare distributions under controlled conditions. Keep environment randomness independent of planning and diagnostics.
- First compare both backends on common roots. Then evaluate a small frozen subset of MC/Shooting/CEM configurations using each backend for planning and Berkeley for execution. Real-rollout sampling is a reference for this simulator, not an optimal policy.

Required outputs: death-risk bias/error versus horizon; estimated-return/food disagreement versus horizon; first-action agreement; actual food collection, score, and episode length for complete evaluations; food-versus-latency plots under matched simulation work and measured time. Report real-sampling cost and uncertainty explicitly. Prefer a bounded real-sampling subset over making the entire study infeasibly slow.

## 6. Native-reward hiding and preference for earlier death

Treat the user's observations as hypotheses to test, including negative or inconclusive results. Keep behavioral names such as 'paranoid' or 'suicidal' as informal descriptions, not claims about intent.

### A. Excessive caution at long horizons

Hypothesis: native-score planning with long horizons sometimes sacrifices food progress for low predicted death risk, including prolonged waiting or local loops. Poor continuation policies, model error, sampling noise, terminal-value omissions, and reward weights are competing explanations.

- Compare native versus the existing exploration objective at short and long horizons using the same planner, continuation policy, and zero terminal value. Match all settings except the named factor. Include fixed-trajectory-budget and selected matched-work comparisons to separate horizon from reduced sampling.
- Native planning reward always means actual native score increments. Real evaluation always records native score even under shaped planning rewards. Do not attach the native PPO critic to a shaped objective.
- Measure food fraction, survival/length/outcome, food per turn, no-food streak lengths, STOP fraction, reversal/local-loop frequency, and dangerous-ghost clearance using maze distances. Record whether a waiting episode is near a capsule.
- Save representative clips of prolonged nonprogress and, separately, purposeful capsule waiting. Waiting alone does not establish excessive caution. Require quantitative contrasts in risk/food/action values or a controlled comparison before attributing the behavior to native reward.
- Repeat a diagnostic subset with real rather than learned sampling. If an effect disappears, report that model/continuation error may explain it rather than attributing it solely to reward.

Outputs: food and survival versus horizon; native/shaped comparisons; no-food streak distribution; annotated waiting/loop clips. Do not equate longer survival automatically with better behavior.

### B. Preference for earlier death when sampled futures lose

At `gamma=1`, with equal food/ghost gains and a loss in both candidates, native return contains `-T - 500`. A loss at an earlier time can therefore have the higher return because it avoids additional per-turn penalties. This conditional reward-ordering fact does not prove a real agent is doomed or that it chooses earlier death in general. Discounting, food, wins, and a value tail can alter the ranking.

- Add one small deterministic fixture with two losing paths, equal gains, and different death times. Check the exact native returns and planner preference at `gamma=1`; separately record results at the configured hybrid discount, normally 0.99. Test genuine termination and bootstrap handling.
- Mine saved roots where all currently sampled candidates lose within the horizon. Record sample counts, per-action death fractions/times, return components, chosen action, and whether a later-death option was estimated.
- Independently re-evaluate these actions with more samples and a bounded real-sampling reference. Describe such states as 'all sampled continuations lost', never as inevitable death. Treat mean death time conditional on death cautiously when survival probabilities differ.
- Use a targeted reward control that removes only the per-turn cost from the native objective while preserving other terms; optionally compare the existing early-death penalty or a separately labeled survival-aware tie-break. Keep these diagnostic objectives separate from native score and record exact formulas.
- Show actual selected actions and their conditional payoff ordering. Include positive evidence, counterexamples, and cases where the effect cannot be resolved.

Outputs: exact fixture payoff table; action return versus predicted death-time scatter on qualifying roots; frequency of choosing a shorter predicted survival among comparable losing options, with denominator and uncertainty; one annotated early-versus-late-loss example if observed. Do not manufacture a natural-trajectory example when none is found.

### C. Individual reward components

Provide explicit ablations of food, ghost-capture, win, inactivity, turn/reversal, constant-death, and early-death terms where present. Start from the exact selected base reward and change one term at a time; terms already zero are not meaningful removals. Store effective coefficients, formulas, and snapshots. In particular, isolate the ghost bonus for ghost-hunting analysis and per-turn cost for early-death analysis. Do not execute every component across every planner/horizon by default.

## 7. Food strategy and positional terminal values

Keep the planning reward fixed while changing terminal values. A terminal heuristic is distinct from an additional per-step reward. True terminal states receive no continuation value.

### Food strategy

Compare zero/base position value, nearest-food attraction, and current median-food attraction. Add maze-distance nearest food and maze-distance food medoid as optional explicit variants. Keep the same positional component and match food-term scales using fixed documented coefficients or development-only calibration. Current defaults are not comparable scales. Record Manhattan versus maze distance and tie-breaking rules.

Hypothesis: median attraction balances food consumption across regions but may induce repeated travel between distant regions or abrupt target switching.

Outputs: remaining-food pairwise maze-distance dispersion versus fraction collected; fixed-region remaining-food balance; turns between food pickups, stratified by collection stage; region-switch counts; median-target jump distances; spatial visit heatmaps; side-by-side nearest/median clips with targets and trails. Compare dispersion at matched food fractions and optionally against random subsets with the same remaining pellet count. Report which episodes reach each stage and changing sample sizes. Use sampled pellet pairs/cached maze distances if exact pairwise computation is unnecessarily expensive.

### Positional value

Separate the wall-based walk-count depth `L_pos` from planning horizon `H`. Compare positional value off/on with `L_pos in {3, 4, 5}`. Current depth-three counts allow reversal and revisits and exclude STOP. Preserve these semantics unless a separately named variant changes them.

Raw walk counts grow strongly with depth. Normalize against depth-appropriate reference geometry or another explicit scale, using a fixed value coefficient and documented ranges. Do not keep a depth-three threshold of eight unchanged at depths four and five. Capture the effective current penalty and bonus as a named baseline before adding alternatives.

Implement a small configurable choice of positional functions: current count-based value, normalized log-walk count or reachable-distinct-cell count, and optionally a dead-end-depth/junction-distance value. Keep variants few, static wall maps cached, signs/units documented, and food attraction independently selectable.

Outputs: static value-map panels; food/survival versus `L_pos` at fixed `H`; a compact `H` by `L_pos` comparison for one selected planner; dead-end/escape clips where informative. Do not label walk counts as independent escape routes: many walks revisit the same cells and ignore ghosts.

## 8. Horizon, candidate budget, and stochastic repeats

- Cover standalone MC, Shooting, and CEM, plus supported hybrid variants, with a small explicit subset. MC averages independent continuations per legal first action. Shooting/CEM optimize candidates; these are different estimators and should be labeled accurately.
- Suggested horizon set `{5, 10, 20}`. For Shooting at total trajectory budget `B=128`, compare `(K,R) = (128,1), (64,2), (32,4), (16,8)`. For CEM account for iterations as well: `B = iterations * candidates_per_iteration * repeats`. MC repeats remain one.
- Preserve the current repeated-realization semantics: candidate actions are shared across repeats using a surviving representative; this is not the same as independently replanning a PPO policy in every replica. Distinguish shared candidates from independent policy continuations in results.
- Provide fixed-B and selected approximately matched `H*B` comparisons. Always report measured time, neural-inference cost, and active/allocated transitions; nominal work is not equal latency.
- At common roots, independently re-evaluate selected candidates/actions to measure selection optimism. Reconstruct the selected shared sequence or precisely defined candidate continuation; do not accidentally substitute a different policy. Independent diagnostic samples do not participate in action selection.
- Add repeated planning seeds on a small root set to measure action stability. Do not expand this into the excluded PPO-override-benefit study.

Outputs: food-versus-latency plot; horizon/repeats heatmap; independently measured selection optimism; action stability versus budget. Larger budgets need not improve performance.

## 9. Ghost hunting near capsules

Find and present the user's observed sequence: Pac-Man waits near a power capsule, consumes it when ghosts approach, then captures scared ghosts. Capsules are the special food; ordinary pellets remain the primary food metric.

- Detect candidate windows using configurable maze-distance and time thresholds: proximity to an uneaten capsule, slow/no-food movement before consumption, ghost approach, capsule-consumption event, subsequent scared-ghost pursuit/capture, and timer expiry. Save event timestamps and detector settings.
- Detection flags examples, not intent. Distinguish incidental captures, freezing, and purposeful-looking waiting; retain clips for user review. If no qualifying sequence is found in the pilot, provide best candidates and report the absence rather than fabricate an example.
- Mine already saved traces first. Support bounded extra collection for this behavior. An isolated ghost-bonus-off control is useful; do not infer causation from one video.
- Render a pre-event buffer, approach/wait, consumption, chase/capture, and a post-event buffer. Overlay score, ordinary food, capsule/capture counts, scare timers, ghost distances, and planning settings. Add a timeline showing wait duration, capsule time, capture times, and score jumps.

Outputs: at least a candidate gallery and event index; a verified annotated ghost-hunting GIF/MP4 when observed; optionally a ghost-bonus-on/off comparison. Preserve the seed/trajectory so the user can review full context.

## 10. Actor/critic ablation: lower priority

Implement one MC factorial comparison with native reward and common `H`, `B`, and discount: uniform/zero, PPO-stochastic/zero, uniform/critic, PPO-stochastic/critic, plus direct greedy PPO. Optionally add greedy continuation after the core study works.

Plot paired changes in food fraction and performance versus cost. A histogram of hybrid-minus-PPO food is optional and lower priority. No new PPO training. Keep critic native scaling from checkpoint metadata; using a stochastic-policy critic after optimized or greedy continuation remains an approximation. Do not claim CEM uses the actor unless an explicit actor-proposal extension is separately implemented, which is not required here.

## 11. CPU and CUDA efficiency without changing scientific meaning

- Expose at least device (`auto/cpu/cuda`), rollout backend (`wam/berkeley`), inference batch size, replica/root chunking, CPU workers/threads, output, resume, and task sharding. Make auto choices explicit in the manifest. Explicit CUDA requests fail clearly if unavailable; auto can select CPU.
- Batch WAM transitions and PPO actor/critic inference under `eval()` and `torch.inference_mode()`. Keep tensors on the selected device across rollout steps; transfer only necessary summaries/chunks. Avoid one GPU call per replica, repeated checkpoint loads, and per-sample `.item()`/CPU conversion in hot paths.
- Profile the existing eager backend first. Expose existing compiled/CUDA-graph paths only where semantics and event tracking are verified; compilation is optional. Do not force compilation on CPU or make CUDA graphs a completion requirement. Record warmup/compile time separately from steady-state decision time.
- Bound GPU memory with root/replica chunks and documented batch sizes. Preserve candidate-repeat groups and budget allocation across chunks. Changing chunk size must not change the intended estimator; exact bitwise random paths across chunk sizes/devices are not required. Record chunk-dependent RNG behavior and test distributional consistency.
- Berkeley transitions remain CPU work. Use isolated process workers where profiling shows benefit, each with a private environment and RNG; avoid sharing mutable game state or Python global RNG. Batch policy inference where feasible, balancing IPC/device transfer costs. A simple efficient CPU path is required even if GPU inference offers no benefit for small Berkeley batches.
- Avoid CPU oversubscription. Default to one Torch thread per rollout worker, make worker count configurable, and document a GPU-owner process design if using multiple CPU simulation workers with one GPU. Do not launch one competing GPU model copy per CPU worker by default.
- Separate streams for actual game ghosts, planning actions, simulated ghosts, root selection, diagnostics, and statistical resampling. Derive stable seeds from task IDs using a stable mapping. Existing WAM ghost sampling uses global Torch RNG: isolate it per worker/task or use a minimal explicit-generator hook. Diagnostics, rendering, or warmup must not perturb the real episode or planner random streams.
- Reproduce within a fixed software/device/backend configuration where supported; record deterministic settings and do not promise identical CPU/CUDA trajectories. A rollout cache must include root content, backend/checkpoint, policy, objective/value where relevant, discount, horizon/sample definition, and seeds to prevent reuse across incompatible tests.
- Cache static maze distances, positional maps, decoded checkpoints, and reusable state banks. Render after collection; avoid holding entire long movies in RAM. Use bounded chunks/streaming encoders and a configurable frame rate/resolution. MP4 is preferred for long clips; GIF is useful for short loops. Document encoder requirements and provide a clear GIF fallback if needed.
- Benchmark a fixed state batch and a small end-to-end episode on CPU, and CUDA if available. Measure transitions/second, actor throughput, latency, peak memory, and startup cost. Synchronize CUDA at timing boundaries. Exclude diagnostic-only work from planner latency but report total experiment cost too. No fabricated GPU benchmarks when hardware is absent.

## 12. Analysis and presentation artifacts

- Select configurations primarily by mean food fraction; show native score and episode length alongside it. Show food/score/length relationships rather than substituting score for food. Report win/loss/truncation and the number of episodes contributing to each statistic.
- Use paired episode seeds for configuration contrasts; equal seeds do not imply identical ghost paths after actions diverge. Include planning-seed replication on a bounded subset to expose search variability. Bootstrap episodes, not frames; diagnostic risk uncertainty has both within-root sampling and between-episode variation.
- Keep effect sizes and intervals visible. Mark development analyses exploratory and final analyses frozen. No improvement or statistically significant result is required. Do not overinterpret many uncorrected comparisons; identify a small set of primary contrasts.
- Export publication-ready PDF/SVG and PNG previews, plus tidy source tables. Use consistent colors across planners/backends, readable labels/units, exact settings, sample counts, and uncertainty. Use histograms where distribution shape matters (streaks, food intervals, death times); prefer simple paired plots for component effects.
- Render clips from recorded states/actions, preserving the actual ghost trajectory. Do not regenerate stochastic episodes and imply they are the recorded ones. Mark visualizations as saved replay; display actual planning latency separately from playback speed.
- Support synchronized comparisons by real turn or matched food stage, clearly labeled. Include typical behavior and exceptional successes/failures. Event-selection rules and seed IDs belong in the index, avoiding unexplained best-run selection.
- Suggested figure inventory: `risk_horizon`, `risk_calibration`, `backend_error_horizon`, `food_latency`, `reward_food_survival_horizon`, `food_dispersion`, `position_value_maps`, `position_depth`, `budget_repeats`, and optional `actor_critic_effects`. Suggested clips: median target switching, nearest-food comparison, waiting/looping, early-death ordering, dead-end escape, and capsule ghost hunting. Emit 'not observed/not enough data' entries when a requested natural behavior is absent.
- Maintain a concise run/artifact index with configurations, data paths, commands, findings, and limitations. Add substantive findings to the existing user-curated scientific-content location as clearly provisional entries; preserve accepted material. Do not duplicate long scientific reports across folders.

## 13. Validation and completion criteria

Implement in milestones: backend/logging foundation; risk/backend analysis; reward/food/position/budget studies; behavior mining/rendering; optional actor/critic analysis. Run focused checks after consequential changes and final integration, not after every small edit.

- [ ] Work is isolated on `feature/ablation-study`; existing planners, results, defaults, and entry points are preserved. Setup is reproducible with documented local dependencies and checkpoint requirements.
- [ ] CPU-only smoke runs exercise all required command stages. A real PPO checkpoint is used for reported PPO results; test-only fake models are clearly labeled and never enter scientific summaries.
- [ ] Shared planners can use WAM and actual Berkeley sampling. Targeted checks cover root restoration, remaining time, incremental rewards, masks, capture/capsule events, terminal versus truncation, and no mutation of execution roots.
- [ ] A deterministic reward fixture verifies earlier-loss preference under its stated conditions, including discount and bootstrap conventions. Natural-behavior claims remain empirical.
- [ ] Risk-prefix estimates are monotone, denominators/censoring are correct, uncertainty is finite-sample aware, and seeded repeated Berkeley continuations do not all reuse identical RNG futures.
- [ ] PPO/random Berkeley trajectories, complete episode/decision records, and reproducible state-bank selection work. Every complete trajectory retains native score, ordinary food, and episode length/outcome.
- [ ] CPU smoke validation covers all supported planners, named value/reward variants, backend selection, configurable positional depths 3/4/5, and the scoped study configurations without a large campaign.
- [ ] Candidate/repeat/iteration accounting is correct; independent reevaluation uses fresh samples. Recording diagnostics does not change actions or actual game randomness.
- [ ] Resume/sharding preserves data, rejects incompatible tasks, prevents duplicates, and works after moving unfinished tasks between machines. Plot/render commands work offline from saved results.
- [ ] A bounded pilot produces actual risk/backend figures, food/score/length summaries, and an annotated saved-trajectory clip. Event mining returns a gallery or explicit absence for each requested behavior.
- [ ] Profiling evidence supports CPU choices. CUDA smoke checks and benchmark run if hardware is available; otherwise GPU-dependent checks are explicitly unverified and a runnable validation command is supplied. Numerical/semantic tests use justified tolerances rather than demanding identical stochastic paths across devices.
- [ ] README documents setup, smoke/pilot/final commands, CPU and GPU examples, run estimates, backend costs, output schemas, resume/sharding, replay/rendering, priorities, and known limitations.
- [ ] Final handoff distinguishes implemented/tested features, completed pilot data, and unrun full studies. Provide the exact next command for each remaining stage. Stop after the agreed implementation and bounded validation; the full campaign runs separately on the user's chosen hardware.

Do not tune the pipeline to prove hiding, early-death preference in natural episodes, spatial balancing, ghost hunting, or hybrid superiority. The deliverable is a trustworthy way to find out and to show what actually happened.
